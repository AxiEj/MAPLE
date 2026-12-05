"""V5 OPT/FREQ member batches: several geometries of one molecule per job.

Every member is an independent single-structure task with its own outcome
record; a failing member must not change any other member's result.  V4
stays single-structure.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms

from maple.function.dispatcher.dispatcher import Dispatcher
from maple.function.route2_smd_profiles import (
    route2_member_batch_allowed,
    route2_smd_profile_spec,
)

CPU_V4 = "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4"
CPU_V5 = "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v5"
CUDA_V5 = "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cuda-v5"
# Acetamide development geometry (Angstrom), as in test_v5_native_batch.py.
SYMBOLS = ("C", "C", "O", "N", "H", "H", "H", "H", "H")
POSITIONS = np.array(
    [
        [-1.335, -0.191, 0.000], [0.165, 0.035, 0.000], [0.668, 1.155, 0.000],
        [0.907, -1.089, 0.000], [-1.582, -1.256, 0.000], [-1.766, 0.278, 0.884],
        [-1.766, 0.278, -0.884], [1.910, -1.012, 0.000], [0.470, -1.996, 0.000],
    ]
)
# A member translated this far in x is the "tagged" member of a failure test.
TAG_SHIFT = 10.0


class _BondModel:
    """Neutral test model: harmonic pair distances around POSITIONS (not MACE).

    The energy is translation and rotation invariant, so a translated member
    is an ordinary geometry.  ``fail_after`` makes every evaluation that
    contains the tagged member fail once the tagged member has appeared that
    many times (single and batched calls both count).
    """

    device = "cpu"
    dtype = torch.float32

    def __init__(self, fail_after: int | None = None, always_fail: bool = False):
        self.fail_after = fail_after
        self.always_fail = always_fail
        self.tagged_calls = 0
        self.batch_calls = 0
        upper = torch.triu_indices(len(SYMBOLS), len(SYMBOLS), 1)
        self._pairs = upper
        reference = torch.tensor(POSITIONS, dtype=torch.float32)
        self._d0 = (reference[upper[0]] - reference[upper[1]]).norm(dim=-1)

    def configuration_sha256(self):
        return "a" * 64

    def _check(self, positions):
        if self.always_fail:
            raise RuntimeError("model setup failed")
        if self.fail_after is None:
            return
        x = positions.detach().reshape(-1, len(SYMBOLS), 3)[:, 0, 0]
        if bool((x > 0.5 * TAG_SHIFT).any()):
            self.tagged_calls += 1
            if self.tagged_calls > self.fail_after:
                raise RuntimeError("member gate failed")

    def _energy_source(self, positions):
        self._check(positions)
        diff = positions[..., self._pairs[0], :] - positions[..., self._pairs[1], :]
        energy = 0.5 * ((diff.norm(dim=-1) - self._d0) ** 2).sum(dim=-1)
        centred = positions - positions.mean(dim=-2, keepdim=True)
        charges = 0.2 * torch.tanh(centred[..., 0])
        charges = charges - charges.mean(dim=-1, keepdim=True)
        dipoles = 0.02 * torch.tanh(centred)[..., (1, 2, 0)]
        return energy, torch.cat((charges[..., None], dipoles), dim=-1)

    def energy_source_torch(self, atoms, positions):
        return self._energy_source(positions)

    def energy_source_torch_batch(self, atoms_list, positions):
        self.batch_calls += 1
        return self._energy_source(positions)


class _RegisteredView:
    """Show a testing PES under the registered CPU V5 identity."""

    provider_id = "engineering-test-provider"
    device = "cpu"
    native_batch = True

    def __init__(self, pes):
        self._pes = pes
        self.scalar_contract_id = route2_smd_profile_spec(CPU_V5).scalar_contract_id

    def configuration_sha256(self):
        return "d" * 64

    def _view(self, record):
        return replace(
            record,
            scalar_contract_id=self.scalar_contract_id,
            profile_id=CPU_V5,
            provider_id=self.provider_id,
            configuration_sha256=self.configuration_sha256(),
            evaluation_sha256="",
        )

    def evaluate_forces(self, atoms):
        return self._view(self._pes.evaluate_forces(atoms))

    def evaluate_forces_batch(self, atoms_list):
        return [self._view(r) for r in self._pes.evaluate_forces_batch(atoms_list)]

    def evaluate_hessian(self, atoms):
        return self._view(self._pes.evaluate_hessian(atoms))


def _v5_calculator(model):
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.solvation.experimental.mace_polar_torch import (
        MACEPolarTorchPES,
        build_registered_torch_components,
    )

    continuum, cds = build_registered_torch_components(
        SYMBOLS, solvent="water", device="cpu", version="v5"
    )
    pes = MACEPolarTorchPES._for_testing(
        symbols=SYMBOLS, model=model, continuum=continuum, solvent_term=cds,
        device="cpu", requested_profile=CPU_V5,
    )
    return PureMACEPolarTorchCalculator._from_test_pes(
        atoms=Atoms(SYMBOLS, positions=POSITIONS, info={"charge": 0, "mult": 1}),
        solvent="water", device="cpu",
        profile_spec=route2_smd_profile_spec(CPU_V5),
        pes=_RegisteredView(pes),
    )


def _members(calculator, count, *, seed, tag=None):
    rng = np.random.default_rng(seed)
    members = []
    for index in range(count):
        positions = POSITIONS + 0.04 * rng.standard_normal(POSITIONS.shape)
        if index == tag:
            positions = positions + np.array([TAG_SHIFT, 0.0, 0.0])
        atoms = Atoms(SYMBOLS, positions=positions, info={"charge": 0, "mult": 1})
        atoms.calc = calculator
        members.append(atoms)
    return members


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# Admission
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("profile", "task", "allowed"),
    [
        (CPU_V5, "opt", True),
        (CUDA_V5, "freq", True),
        (CPU_V5, "OPT", True),
        (CPU_V4, "opt", False),
        (CPU_V4, "freq", False),
        (CPU_V5, "ts", False),
        (CPU_V5, "irc", False),
        (CPU_V5, "md", False),
        (CPU_V5, "scan", False),
        (CPU_V5, "sp", False),
    ],
)
def test_member_batches_are_v5_opt_and_freq_only(profile, task, allowed):
    assert route2_member_batch_allowed(route2_smd_profile_spec(profile), task) is allowed


def _inline_water(shift):
    return "\n".join(
        (
            "0 1",
            f"O {shift:.6f} 0.000000 0.000000",
            f"H {shift + 0.9572:.6f} 0.000000 0.000000",
            f"H {shift - 0.239:.6f} 0.926600 0.000000",
        )
    )


def _input(tmp_path, task_line, profile=None):
    from maple.function.read.input_reader import InputReader

    solv = "#solv(method=smd,provider=torch,implicit=water,experimental=true"
    solv += f",profile={profile})" if profile else ")"
    path = tmp_path / "member-batch.inp"
    path.write_text(
        "\n".join(
            ("#model=macepolm", "#device=cpu", task_line, solv, "",
             _inline_water(0.0), "&", _inline_water(0.05), "")
        )
    )
    return InputReader()(str(path))


@pytest.mark.parametrize("task_line", ["#opt(method=lbfgs)", "#opt(method=sd)", "#freq"])
def test_input_reader_admits_v5_member_batches(tmp_path, task_line):
    molecules = _input(tmp_path, task_line)
    assert len(molecules.multiatoms) == 2


@pytest.mark.parametrize(
    ("task_line", "profile"),
    [
        ("#opt(method=lbfgs)", CPU_V4),
        ("#freq", CPU_V4),
        ("#md(ensemble=nve,steps=8,timestep=0.1,random_seed=7)", None),
        ("#ts(method=prfo)", None),
    ],
)
def test_input_reader_keeps_other_rows_single_structure(tmp_path, task_line, profile):
    with pytest.raises(ValueError, match="multiple structures only"):
        _input(tmp_path, task_line, profile)


class _V4StubPES:
    provider_id = "test-provider"
    device = "cpu"

    def __init__(self):
        self.scalar_contract_id = route2_smd_profile_spec(CPU_V4).scalar_contract_id

    @staticmethod
    def configuration_sha256():
        return "c" * 64


@pytest.mark.parametrize("jobtype", ["opt", "freq"])
def test_v4_dispatcher_still_requires_one_structure(tmp_path, jobtype):
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )

    calculator = PureMACEPolarTorchCalculator._from_test_pes(
        atoms=Atoms(SYMBOLS, positions=POSITIONS, info={"charge": 0, "mult": 1}),
        solvent="water", device="cpu",
        profile_spec=route2_smd_profile_spec(CPU_V4), pes=_V4StubPES(),
    )
    with pytest.raises(ValueError, match="requires one molecular structure"):
        Dispatcher()({"method": "lbfgs" if jobtype == "opt" else "mw"}, jobtype,
                     _members(calculator, 2, seed=1), str(tmp_path / "v4.out"))


def test_member_paths_are_gated_on_the_v5_profile():
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.dispatcher.frequency.frequency import Frequency
    from maple.function.dispatcher.optimization import Optimization

    v4 = PureMACEPolarTorchCalculator._from_test_pes(
        atoms=Atoms(SYMBOLS, positions=POSITIONS, info={"charge": 0, "mult": 1}),
        solvent="water", device="cpu",
        profile_spec=route2_smd_profile_spec(CPU_V4), pes=_V4StubPES(),
    )
    v5 = _v5_calculator(_BondModel())
    for gate in (Optimization._route2_member_batch, Frequency._route2_member_batch):
        assert gate(_members(v5, 2, seed=1)) is True
        assert gate(_members(v4, 2, seed=1)) is False
        mixed = _members(v5, 2, seed=1)
        mixed[1].calc = _v5_calculator(_BondModel())
        assert gate(mixed) is False


# --------------------------------------------------------------------------
# BatchLBFGS failure isolation (generic, opt-in)
# --------------------------------------------------------------------------
def test_batch_lbfgs_without_isolation_still_aborts_on_a_member_failure(tmp_path):
    from maple.function.dispatcher.optimization.algorithm.blbfgs import BatchLBFGS
    from maple.function.utility import Molecules

    model = _BondModel(fail_after=0)
    members = _members(_v5_calculator(model), 3, seed=2, tag=1)
    for atoms in members:
        atoms.f_max_th, atoms.f_rms_th = 2.85e-3, 1.9e-3
        atoms.dp_max_th, atoms.dp_rms_th = 3.15e-3, 2.1e-3
    job = BatchLBFGS(output=str(tmp_path / "abort.out"), device="cpu")
    with pytest.warns(RuntimeWarning, match="one by one"):
        with pytest.raises(RuntimeError, match="member gate failed"):
            job.run(Molecules(members))


def test_member_by_member_batch_methods_run_for_any_calculator(tmp_path):
    """Regression: nested single jobs used to restart the running timer."""
    from ase.calculators.lj import LennardJones

    from maple.function.dispatcher.optimization import Optimization

    members = []
    for distance in (1.05, 1.20):
        atoms = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
        atoms.info.update(charge=0, mult=1)
        atoms.calc = LennardJones()
        atoms.f_max_th = atoms.f_rms_th = atoms.dp_max_th = atoms.dp_rms_th = 1e-3
        members.append(atoms)
    job = Optimization({"method": "sd", "max_iter": 3}, str(tmp_path / "lj.out"), members)
    job.run()
    assert [int(value) for value in job.results["iterations"]] == [3, 3]
    assert (tmp_path / "lj_0002.out").exists()


# --------------------------------------------------------------------------
# Dispatcher: OPT
# --------------------------------------------------------------------------
def test_v5_lbfgs_member_batch_writes_one_record_per_member(tmp_path):
    model = _BondModel()
    calculator = _v5_calculator(model)
    members = _members(calculator, 3, seed=3)
    starts = [atoms.get_positions() for atoms in members]
    output = tmp_path / "opt.out"

    record = Dispatcher()({}, "opt", members, str(output))

    assert model.batch_calls > 0  # members were evaluated together
    assert record["method"] == "lbfgs"  # the members' method, not "opt"
    assert record["schema"] == "maple-route2-workflow-outcome-v1"
    assert record["task_success"] is True and record["completed"] is True
    assert record["termination_reason"] == "all_members_succeeded"
    assert record["member_batch"] is True
    assert record["profile"] == CPU_V5
    assert record["final_metrics"]["member_count"] == 3
    assert record["final_metrics"]["failed_members"] == []
    assert _read(tmp_path / "opt_status.json") == record
    for index, atoms in enumerate(members, start=1):
        member = _read(tmp_path / f"opt_{index:04d}_status.json")
        assert member["schema"] == "maple-route2-workflow-outcome-v1"
        assert member["workflow"] == "opt" and member["method"] == "lbfgs"
        assert member["task_success"] is True
        assert member["optimizer_converged"] is True
        assert member["termination_reason"] == "convergence_criteria_satisfied"
        assert member["profile"] == CPU_V5
        assert member["final_metrics"]["max_f"] <= atoms.f_max_th
        assert np.allclose(member["geometry"][0]["positions_angstrom"],
                           atoms.get_positions())
        assert record["geometry"][index - 1] == member["geometry"][0]
        assert record["final_metrics"]["members"][index - 1]["status_path"] == str(
            tmp_path / f"opt_{index:04d}_status.json"
        )
        assert not np.allclose(atoms.get_positions(), starts[index - 1])
        assert (tmp_path / f"opt_{index:04d}_opt.xyz").exists()

    # Each batched member reaches the minimum its single-structure job finds.
    single_model = _BondModel()
    single = _members(_v5_calculator(single_model), 3, seed=3)[1]
    single_record = Dispatcher()({"method": "lbfgs"}, "opt", single,
                                 str(tmp_path / "single.out"))
    assert single_record["task_success"] is True
    assert single_model.batch_calls == 0
    calculator.calculate(members[1], ["energy", "forces"])
    batched_energy = calculator.results["energy"]
    single.calc.calculate(single, ["energy", "forces"])
    single_energy = single.calc.results["energy"]
    assert batched_energy == pytest.approx(single_energy, abs=2e-5)  # Hartree


def test_v5_member_failure_is_isolated_and_reported(tmp_path):
    # The tagged member fails from its 4th evaluation on: the initial point
    # and two L-BFGS steps succeed, the third step fails.
    model = _BondModel(fail_after=3)
    members = _members(_v5_calculator(model), 3, seed=4, tag=1)
    start = members[1].get_positions()
    output = tmp_path / "isolated.out"

    with pytest.warns(RuntimeWarning, match="one by one"):
        with pytest.raises(RuntimeError, match=r"member_failures \(failed members: 2\)"):
            Dispatcher()({"method": "lbfgs"}, "opt", members, str(output))

    record = _read(tmp_path / "isolated_status.json")
    assert record["task_success"] is False and record["completed"] is False
    assert record["termination_class"] == "execution_failure"
    assert record["final_metrics"]["failed_members"] == [2]
    failed = _read(tmp_path / "isolated_0002_status.json")
    assert failed["task_success"] is False and failed["completed"] is False
    assert failed["termination_class"] == "execution_failure"
    assert failed["termination_reason"] == "optimizer_execution_failed"
    assert failed["iterations"] == 3
    assert failed["error"] == "member gate failed"
    assert failed["final_metrics"]["last_recorded_metrics"]["max_f"] is not None
    # Restored to the last evaluated geometry (after two steps).
    assert np.allclose(failed["geometry"][0]["positions_angstrom"],
                       members[1].get_positions())
    assert not np.allclose(members[1].get_positions(), start)
    assert not (tmp_path / "isolated_0002_opt.xyz").exists()
    for index in (1, 3):
        member = _read(tmp_path / f"isolated_{index:04d}_status.json")
        assert member["task_success"] is True
        assert member["termination_reason"] == "convergence_criteria_satisfied"
    log = (tmp_path / "isolated_0002.out").read_text()
    assert "LBFGS stopped at iteration 3: evaluation failed" in log
    assert "Iteration: 2" in log and "Iteration: 3" not in log


def test_v5_member_that_fails_at_its_first_point_never_moves(tmp_path):
    model = _BondModel(fail_after=0)
    members = _members(_v5_calculator(model), 2, seed=5, tag=0)
    start = members[0].get_positions()

    with pytest.warns(RuntimeWarning, match="one by one"):
        with pytest.raises(RuntimeError, match="failed members: 1"):
            Dispatcher()({"method": "lbfgs"}, "opt", members,
                         str(tmp_path / "first.out"))

    failed = _read(tmp_path / "first_0001_status.json")
    assert failed["iterations"] == 0
    assert failed["final_metrics"]["last_recorded_metrics"] == {
        "max_f": None, "rms_f": None, "max_dp": None, "rms_dp": None,
    }
    assert np.array_equal(members[0].get_positions(), start)
    assert "Iteration:" not in (tmp_path / "first_0001.out").read_text()
    assert _read(tmp_path / "first_0002_status.json")["task_success"] is True


def test_v5_setup_error_of_every_member_aborts_like_a_single_job(tmp_path):
    model = _BondModel(always_fail=True)
    members = _members(_v5_calculator(model), 3, seed=8)

    with pytest.warns(RuntimeWarning, match="one by one"):
        with pytest.raises(RuntimeError, match="model setup failed"):
            Dispatcher()({"method": "lbfgs"}, "opt", members,
                         str(tmp_path / "setup.out"))

    record = _read(tmp_path / "setup_status.json")
    assert record["termination_reason"] == "exception"
    assert record["final_metrics"]["error"] == "model setup failed"
    assert not (tmp_path / "setup_0001_status.json").exists()


def test_v5_sequential_method_members_keep_single_job_records(tmp_path):
    model = _BondModel(fail_after=0)
    members = _members(_v5_calculator(model), 3, seed=6, tag=2)

    with pytest.raises(RuntimeError, match="failed members: 3"):
        Dispatcher()({"method": "sd", "level": "superloose"}, "opt", members,
                     str(tmp_path / "sd.out"))

    assert model.batch_calls == 0  # SD has no batched optimizer
    for index in (1, 2):
        member = _read(tmp_path / f"sd_{index:04d}_status.json")
        assert member["method"] == "sd" and member["task_success"] is True
    failed = _read(tmp_path / "sd_0003_status.json")
    assert failed["termination_reason"] == "optimizer_execution_failed"
    assert failed["completed"] is False


# --------------------------------------------------------------------------
# Dispatcher: FREQ
# --------------------------------------------------------------------------
def test_v5_freq_member_batch_records_each_members_own_hessian(tmp_path):
    from maple.solvation.coupling.state_equation import geometry_sha256

    # The third member fails from its first evaluation on.
    model = _BondModel(fail_after=0)
    calculator = _v5_calculator(model)
    members = _members(calculator, 3, seed=7, tag=2)

    with pytest.raises(RuntimeError, match="failed members: 3"):
        Dispatcher()({"method": "mw"}, "freq", members, str(tmp_path / "freq.out"))

    hessians = []
    for index, atoms in enumerate(members[:2], start=1):
        member = _read(tmp_path / f"freq_{index:04d}_status.json")
        assert member["workflow"] == "freq" and member["method"] == "mw"
        assert member["task_success"] is True
        assert member["final_metrics"]["internal_mode_count"] == 3 * len(SYMBOLS) - 6
        expected = calculator.get_hessian_evaluation(atoms)
        assert expected.geometry_sha256 == geometry_sha256(atoms)
        assert np.allclose(member["final_metrics"]["hessian_eV_per_A2"],
                           expected.hessian_eV_per_A2)
        hessians.append(np.asarray(member["final_metrics"]["hessian_eV_per_A2"]))
        assert (tmp_path / f"freq_{index:04d}.out").exists()
    assert not np.allclose(hessians[0], hessians[1])
    failed = _read(tmp_path / "freq_0003_status.json")
    assert failed["termination_reason"] == "exception"
    assert failed["rejected"] is True and failed["completed"] is False
    assert failed["final_metrics"]["error"] == "member gate failed"
    record = _read(tmp_path / "freq_status.json")
    assert record["final_metrics"]["failed_members"] == [3]
    assert record["member_batch"] is True
