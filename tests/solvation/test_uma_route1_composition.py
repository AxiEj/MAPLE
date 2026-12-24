"""UMA in the Route 1 additive composition.

Model-free tests replace FAIR-Chem inference with a stub while keeping ASE and
FAIR-Chem state handling real. The opt-in real-checkpoint test runs only when
MAPLE_UMA_TEST_CHECKPOINT points to a UMA checkpoint file (CPU).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator

pytest.importorskip("fairchem")
from fairchem.core import FAIRChemCalculator  # noqa: E402
from fairchem.core.models.uma.nn.execution_backends import ExecutionMode  # noqa: E402

from maple.function.calculator import set_calculator as factory  # noqa: E402
from maple.function.calculator.calculator_base import IMPLICIT_SOLVENT_FORCE_ERROR  # noqa: E402
from maple.function.calculator.extra_correction.implicit.result import SolvationResult  # noqa: E402
from maple.function.calculator.uma._uma_calculator import UMACalculator  # noqa: E402
from maple.function.read.command_control import CommandControl  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


class DummyCorrection:
    supported_properties = {"energy", "forces", "hessian", "hvp"}

    def __init__(self):
        self.evaluations = 0
        self.last_derivative_provenance = {"provider": "dummy"}

    def evaluate(self, atoms, need_forces=False, calculator=None):
        self.evaluations += 1
        return SolvationResult(
            energy_hartree=0.25,
            forces_hartree_per_angstrom=np.full((len(atoms), 3), 0.5) if need_forces else None,
            components_hartree={"polar": 0.2, "nonpolar": 0.05},
            provenance={"provider": "dummy"},
        )

    def get_hessian(self, atoms):
        return np.eye(3 * len(atoms))


def _settings(inference=None):
    turbo = inference == "turbo"  # FAIR-Chem turbo: TF32, merged MOLE and torch.compile
    return SimpleNamespace(compile=turbo, tf32=turbo, merge_mole=turbo)


@pytest.fixture
def stub_uma(monkeypatch):
    calls = []

    def model_stub(self, atoms=None, properties=None, system_changes=None):
        Calculator.calculate(self, atoms, properties, system_changes)
        calls.append(np.array(atoms.positions))
        self.results = {
            "energy": -float(np.sum(atoms.positions ** 2)),
            "free_energy": -float(np.sum(atoms.positions ** 2)),
            "forces": 2.0 * np.array(atoms.positions),
        }

    monkeypatch.setattr(FAIRChemCalculator, "calculate", model_stub)
    calc = object.__new__(UMACalculator)
    Calculator.__init__(calc)
    calc.implemented_properties = ["energy", "free_energy", "forces"]
    calc._auto_task = False
    calc._task_name = "omol"
    calc.solvent_correction = None
    calc.chargecalc = None
    calc.hessian = "analytic"
    calc.analytic_implicit_derivatives_admitted = False
    calc.analytic_composition_qualification = None
    calc.device = SimpleNamespace(type="cpu")
    calc._predictor_unit = SimpleNamespace(inference_settings=_settings(), direct_forces=False)
    return calc, calls


def _water():
    atoms = Atoms("OH2", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
    atoms.info.update({"charge": 0, "mult": 1})
    return atoms


def test_energy_then_forces_runs_the_model_once(stub_uma):
    calc, calls = stub_uma
    atoms = _water()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    atoms.get_forces()
    assert atoms.get_potential_energy() == energy
    assert len(calls) == 1


def test_geometry_and_state_changes_still_recalculate(stub_uma):
    calc, calls = stub_uma
    atoms = _water()
    atoms.calc = calc
    atoms.get_forces()
    atoms.positions[0, 2] += 0.01
    atoms.get_forces()
    assert len(calls) == 2
    atoms.info["charge"] = 1
    atoms.info["mult"] = 2
    with pytest.warns(RuntimeWarning):  # omol charged/open-shell notice
        atoms.get_potential_energy()
    assert len(calls) == 3


def test_solvent_is_added_once_to_energy_and_forces_with_structured_record(stub_uma):
    calc, calls = stub_uma
    calc.solvent_correction = correction = DummyCorrection()
    atoms = _water()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    gas_energy = -float(np.sum(atoms.positions ** 2)) / 27.211386245988
    assert energy == pytest.approx(gas_energy + 0.25)
    np.testing.assert_allclose(forces, 2.0 * atoms.positions / 27.211386245988 + 0.5)
    assert correction.evaluations == 1 and len(calls) == 1
    record = calc.results["solvation"]
    assert record["gas_energy_hartree"] == pytest.approx(gas_energy)
    assert record["delta_g_solv_hartree"] == pytest.approx(0.25)


def test_calculate_many_batches_gas_per_charge_state_and_adds_solvent_once(stub_uma):
    calc, _calls = stub_uma
    calc.solvent_correction = correction = DummyCorrection()
    batches = []

    def gas_batch(atoms_list):
        batches.append(len(atoms_list))
        return [-1.0] * len(atoms_list), [np.zeros((len(a), 3)) for a in atoms_list]

    calc._gas_batch = gas_batch
    structures = [_water(), _water(), _water()]
    structures[2].info["mult"] = 3
    result = calc.calculate_many(structures, properties=("energy", "forces"))
    assert sorted(batches) == [1, 2]
    np.testing.assert_allclose(result.energies, [-0.75] * 3)
    for forces in result.forces:
        np.testing.assert_allclose(forces, 0.5)
    assert correction.evaluations == 3


def test_turbo_inference_keeps_the_single_structure_path(stub_uma):
    calc, calls = stub_uma
    calc._predictor_unit = SimpleNamespace(inference_settings=_settings("turbo"), direct_forces=False)
    calc._gas_batch = lambda _atoms: pytest.fail("merged MOLE must not batch")
    result = calc.calculate_many([_water(), _water()], properties=("energy",))
    assert len(result.energies) == 2 and len(calls) == 2


def test_analytic_hessian_with_solvent_requires_admission(stub_uma):
    calc, _calls = stub_uma
    calc.solvent_correction = DummyCorrection()
    with pytest.raises(NotImplementedError, match="not admitted"):
        calc.get_hessian(_water())


def test_admitted_analytic_hessian_adds_solvent_and_records_unsealed_status(stub_uma):
    calc, _calls = stub_uma
    calc.solvent_correction = DummyCorrection()
    calc.analytic_implicit_derivatives_admitted = True
    calc.analytic_composition_qualification = factory.UMA_OBC2_ANALYTIC_QUALIFICATION
    calc._analytic_hessian = lambda atoms: np.full((9, 9), 2.0)
    hessian = calc.get_hessian(_water())
    np.testing.assert_allclose(hessian, np.full((9, 9), 2.0) + np.eye(9))
    provenance = calc.last_analytic_hessian_provenance
    assert provenance["composition"] == "gas-analytic+dummy-analytic"
    assert provenance["qualification"] == "capability-checked-unsealed"


def test_energy_only_solvent_rejects_forces_in_batches(stub_uma):
    calc, _calls = stub_uma

    class EnergyOnly(DummyCorrection):
        supported_properties = {"energy"}

    calc.solvent_correction = EnergyOnly()
    with pytest.raises(NotImplementedError, match="energy-consistent"):
        calc.calculate_many([_water()], properties=("energy", "forces"))
    assert IMPLICIT_SOLVENT_FORCE_ERROR


def test_admission_requires_uma_gas_and_analytic_solvent_backend(stub_uma):
    calc, _calls = stub_uma

    class Correction:
        def __init__(self, backend):
            self.backend = backend
            self.analytic_task_derivatives_admitted = False

        def _set_analytic_task_derivatives_admitted(self, admitted):
            self.analytic_task_derivatives_admitted = admitted

        def _analytic_derivative_backend(self):
            if self.backend is None:
                raise NotImplementedError("no backend")
            return self.backend

    correction = Correction(SimpleNamespace(hessian=lambda atoms: None))
    factory._admit_uma_obc2_analytic_composition(calc, correction)
    assert calc.analytic_implicit_derivatives_admitted is True
    assert correction.analytic_task_derivatives_admitted is True
    assert calc.analytic_composition_qualification == "capability-checked-unsealed"

    with pytest.raises(RuntimeError, match="ANALYTIC_COMPOSITION_UNAVAILABLE"):
        factory._admit_uma_obc2_analytic_composition(calc, Correction(None))
    assert calc.analytic_implicit_derivatives_admitted is False

    calc._predictor_unit = SimpleNamespace(inference_settings=_settings("turbo"), direct_forces=False)
    with pytest.raises(RuntimeError, match="ANALYTIC_COMPOSITION_UNAVAILABLE"):
        factory._admit_uma_obc2_analytic_composition(calc, correction)


def _parse(model, *, provider="torch", task="#freq(method=mw)"):
    return CommandControl.from_settings([
        f"#model={model}", task, "#device=cpu", "#charge(source=mol2)",
        f"#solv(implicit=water,method=gb,provider={provider},model=obc2,nonpolar=ace,"
        + ("platform=Reference," if provider == "openmm" else "") + "experimental=true)",
    ]).as_dict()


def test_parser_defaults_uma_torch_obc2_frequency_to_analytic():
    assert _parse("uma")["model_options"]["hessian"] == "analytic"
    assert _parse("uma(hessian=numerical)")["model_options"]["hessian"] == "numerical"


def test_parser_keeps_explicit_hessian_for_turbo_and_rejects_openmm_analytic():
    with pytest.raises(ValueError, match="explicit hessian=numerical"):
        _parse("uma(inference=turbo)")
    with pytest.raises(ValueError, match="analytic"):
        _parse("uma(hessian=analytic)", provider="openmm")


def test_factory_resolves_uma_default_only_for_the_admissible_profile(tmp_path):
    def resolved(solvation):
        setter = factory.SetCalculator(
            "cpu", "uma", str(tmp_path / "job.out"), atoms=_water(), implicit="gb",
            solvent="water", charge_options={"source": "mol2"},
            solvation_options={"method": "gb", "implicit": "water", "experimental": True, **solvation},
        )
        setter._resolve_uma_implicit_hessian_default(UMACalculator)
        return setter.model_options["hessian"]

    assert resolved({}) == "analytic"
    assert resolved({"provider": "openmm", "platform": "Reference"}) == "numerical"
    assert resolved({"nonpolar": "none"}) == "analytic"


@pytest.mark.skipif(
    not os.environ.get("MAPLE_UMA_TEST_CHECKPOINT"),
    reason="set MAPLE_UMA_TEST_CHECKPOINT to a UMA checkpoint file to run",
)
def test_real_uma_obc2_composition_hessian_hvp_and_batch(tmp_path):
    from maple.function.read.filereader.mol2_reader import MOL2Reader

    checkpoint = os.environ["MAPLE_UMA_TEST_CHECKPOINT"]
    atoms = MOL2Reader(str(DATA / "amber_gb_reference/mol2/mobley_4483973.mol2"), charge=0, mult=1)
    params = CommandControl.from_settings([
        f"#model=uma(checkpoint_path={checkpoint})", "#freq(method=mw)", "#device=cpu",
        "#charge(source=mol2)",
        "#solv(implicit=water,method=gb,model=obc2,nonpolar=ace,experimental=true)",
    ]).as_dict()
    calc = factory.SetCalculator(
        "cpu", "uma", str(tmp_path / "job.out"), atoms=atoms, implicit="gb", solvent="water",
        model_options=params["model_options"], solvation_options=params["solv"],
        charge_options=params["charge"],
    ).set_calculator()
    assert calc.hessian == "analytic" and calc.analytic_implicit_derivatives_admitted

    a = atoms.copy()
    a.calc = calc
    hessian = calc.get_hessian(a)
    step = 0.002
    x0 = a.positions.copy()
    numerical = np.zeros_like(hessian)
    for i in range(len(a)):
        for k in range(3):
            forces = []
            for sign in (1, -1):
                b = a.copy()
                b.positions = x0.copy()
                b.positions[i, k] += sign * step
                calc.calculate(b, properties=["energy", "forces"])
                forces.append(calc.results["forces"].reshape(-1))
            numerical[3 * i + k] = -(forces[0] - forces[1]) / (2 * step)
    numerical = 0.5 * (numerical + numerical.T)
    # float32 UMA forces: finite-difference noise ~1e-7 / step dominates.
    assert np.abs(hessian - numerical).max() < 5e-4

    direction = np.random.default_rng(0).normal(size=hessian.shape[0])
    hvp, _forces, _energy = calc.get_hvp(a, direction)
    np.testing.assert_allclose(hvp, hessian @ direction, atol=1e-5)

    batch = [atoms.copy() for _ in range(3)]
    for index, member in enumerate(batch):
        member.positions += 0.01 * index
    result = calc.calculate_many(batch, properties=("energy", "forces"))
    for member, energy, forces in zip(batch, result.energies, result.forces):
        calc.calculate(member, properties=["energy", "forces"])
        assert abs(calc.results["energy"] - energy) < 1e-6
        np.testing.assert_allclose(calc.results["forces"], forces, atol=1e-6)


def test_default_gpu_cap_keeps_the_memory_this_process_already_holds(monkeypatch):
    from maple.function.calculator.uma import _uma_calculator as uma_module

    gib = 2**30
    # A second calculator built while the first one's cached blocks are still
    # reserved: the device reports 0.4 GiB free, 5 GiB of the rest are ours.
    monkeypatch.setattr(uma_module.torch.cuda, "mem_get_info", lambda index: (0.4 * gib, 8 * gib))
    monkeypatch.setattr(uma_module.torch.cuda, "memory_reserved", lambda index: 5 * gib)
    cap = uma_module._default_gpu_cap_bytes(0)
    assert cap == 5 * gib + uma_module.UMA_GPU_DEFAULT_CAP_FRACTION * 0.4 * gib
    assert cap > 5 * gib  # the old 0.9 * free (360 MiB) cut this process below its own holdings

    monkeypatch.setattr(uma_module.torch.cuda, "memory_reserved", lambda index: 0)
    assert uma_module._default_gpu_cap_bytes(0) == uma_module.UMA_GPU_DEFAULT_CAP_FRACTION * 0.4 * gib


def test_compile_preset_is_fp32_compiled_merged_and_cuda_only(monkeypatch):
    from contextlib import contextmanager

    from maple.function.calculator.uma import _uma_calculator as uma_module

    captured = {}

    def fake_get_predict_unit(name, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(device="cuda:0")

    @contextmanager
    def fake_cuda_device(_index):
        yield

    monkeypatch.setattr(UMACalculator, "_normalize_device", staticmethod(lambda device: str(device)))
    monkeypatch.setattr(uma_module.torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(uma_module.pretrained_mlip, "get_predict_unit", fake_get_predict_unit)
    UMACalculator._build_predictor("uma-s-1p1", None, "cuda:0", inference_settings="compile")
    settings = captured["inference_settings"]
    assert (settings.tf32, settings.activation_checkpointing, settings.merge_mole, settings.compile) == (
        False, False, True, True,
    )
    assert UMACalculator._default_hessian_mode(settings, False, None) == "numerical"

    captured.clear()
    monkeypatch.setattr(
        uma_module.pretrained_mlip, "get_predict_unit",
        lambda name, **kwargs: captured.update(kwargs) or SimpleNamespace(device="cpu"),
    )
    with pytest.warns(RuntimeWarning, match="'compile' inference requires CUDA"):
        UMACalculator._build_predictor("uma-s-1p1", None, "cpu", inference_settings="compile")
    assert captured["inference_settings"] == "default"


def test_parser_accepts_compile_but_requires_an_explicit_implicit_hessian():
    params = CommandControl.from_settings([
        "#model=uma(inference=compile)", "#opt", "#device=gpu0", "#charge(source=mol2)",
        "#solv(implicit=water,method=gb,model=obc2,nonpolar=ace,experimental=true)",
    ]).as_dict()
    assert params["model_options"]["inference"] == "compile"
    with pytest.raises(ValueError, match="explicit hessian=numerical"):
        _parse("uma(inference=compile)")
    assert _parse("uma(inference=compile,hessian=numerical)")["model_options"]["hessian"] == "numerical"


@pytest.mark.parametrize("error", [ImportError("libstdc++"), OSError("disk"), MemoryError()])
def test_environment_failures_never_write_a_compatibility_copy(monkeypatch, error):
    from maple.function.calculator.uma import _uma_calculator as uma_module

    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(uma_module, "load_predict_unit", fail)
    monkeypatch.setattr(
        UMACalculator, "_prepare_compat_checkpoint",
        staticmethod(lambda *_args: pytest.fail("compatibility copy must not be written")),
    )
    with pytest.raises(type(error)):
        UMACalculator._load_checkpoint_file("uma-s-1p1", "/nonexistent/uma.pt")


def test_checkpoint_format_rejection_tries_the_compatibility_copy(monkeypatch):
    from maple.function.calculator.uma import _uma_calculator as uma_module

    loads = []

    def load(path, **_kwargs):
        loads.append(path)
        if path == "/models/uma.pt":
            raise TypeError("unexpected keyword argument 'charge_balanced_channels'")
        return SimpleNamespace(device="cpu")

    monkeypatch.setattr(uma_module, "load_predict_unit", load)
    monkeypatch.setattr(UMACalculator, "_prepare_compat_checkpoint", staticmethod(lambda *_args: "/cache/compat.pt"))
    with pytest.warns(RuntimeWarning, match="compatibility copy"):
        UMACalculator._load_checkpoint_file("uma", "/models/uma.pt")
    assert loads == ["/models/uma.pt", "/cache/compat.pt"]


def test_energy_only_solvent_single_point_reports_no_gas_only_forces(stub_uma):
    calc, calls = stub_uma

    class EnergyOnly(DummyCorrection):
        supported_properties = {"energy"}

        def evaluate(self, atoms, need_forces=False, calculator=None):
            if need_forces:
                raise NotImplementedError("energy-only provider")
            return super().evaluate(atoms, need_forces=False)

    calc.solvent_correction = EnergyOnly()
    atoms = _water()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    assert energy == pytest.approx(-float(np.sum(atoms.positions ** 2)) / 27.211386245988 + 0.25)
    assert "forces" not in calc.results
    with pytest.raises(NotImplementedError):
        atoms.get_forces()
    assert len(calls) == 1


def test_failed_solvent_composition_leaves_no_raw_model_results(stub_uma):
    calc, _calls = stub_uma

    class Broken(DummyCorrection):
        def evaluate(self, atoms, need_forces=False, calculator=None):
            raise RuntimeError("solvent failed")

    calc.solvent_correction = Broken()
    with pytest.raises(RuntimeError, match="solvent failed"):
        calc.calculate(_water(), properties=["energy"])
    assert calc.results == {}


def test_parser_default_skips_d4_and_explicit_non_molecular_tasks():
    with pytest.raises(ValueError, match="explicit hessian=numerical"):
        _parse("uma(task=omat)")
    with pytest.raises(ValueError, match="explicit hessian=numerical"):
        CommandControl.from_settings([
            "#model=uma(d4=true)", "#freq(method=mw)", "#device=cpu", "#charge(source=mol2)",
            "#solv(implicit=water,method=gb,model=obc2,nonpolar=ace,experimental=true)",
        ]).as_dict()


def test_explicit_uma_hessian_request_is_never_rewritten_by_the_default(tmp_path):
    setter = factory.SetCalculator(
        "cpu", "uma", str(tmp_path / "job.out"), atoms=_water(), implicit="gb", solvent="water",
        model_options={"hessian": "analytic"}, charge_options={"source": "mol2"},
        solvation_options={"method": "gb", "implicit": "water", "provider": "openmm",
                           "platform": "Reference", "experimental": True},
    )
    setter._resolve_uma_implicit_hessian_default(UMACalculator)
    assert setter.model_options["hessian"] == "analytic"  # explicit request is never changed


def test_fast_preset_is_fp32_merged_on_the_general_backend_for_cuda_and_cpu(monkeypatch):
    from contextlib import contextmanager

    from maple.function.calculator.uma import _uma_calculator as uma_module

    captured = []

    @contextmanager
    def fake_cuda_device(_index):
        yield

    monkeypatch.setattr(UMACalculator, "_normalize_device", staticmethod(lambda device: str(device)))
    monkeypatch.setattr(uma_module.torch.cuda, "device", fake_cuda_device)
    for device in ("cuda:0", "cpu"):
        monkeypatch.setattr(
            uma_module.pretrained_mlip, "get_predict_unit",
            lambda name, constructed=device, **kwargs: captured.append(kwargs["inference_settings"])
            or SimpleNamespace(device=constructed),
        )
        UMACalculator._build_predictor("uma-s-1p1", None, device, inference_settings="fast")
    assert len(captured) == 2
    for settings in captured:
        assert (settings.tf32, settings.merge_mole, settings.compile) == (False, True, False)
        assert settings.activation_checkpointing is True  # skipped per pass, never for large systems
        assert getattr(settings.execution_mode, "value", settings.execution_mode) == "general"
        assert UMACalculator._default_hessian_mode(settings, False, None) == "analytic"


@pytest.mark.parametrize("mode", ["umas_fast_gpu", ExecutionMode.UMAS_FAST_PYTORCH, ExecutionMode.UMAS_FAST_GPU, None])
def test_merged_experts_get_analytic_hessians_only_on_the_general_backend(stub_uma, mode):
    calc, _calls = stub_uma
    settings = SimpleNamespace(compile=False, tf32=False, merge_mole=True, execution_mode=mode)
    calc._predictor_unit = SimpleNamespace(inference_settings=settings, direct_forces=False)
    assert UMACalculator._default_hessian_mode(settings, False, None) == "numerical"
    with pytest.raises(NotImplementedError, match="Triton umas_fast"):
        calc.require_analytic_gas_hessian()
    settings.execution_mode = "general"
    assert UMACalculator._default_hessian_mode(settings, False, None) == "analytic"
    calc.require_analytic_gas_hessian()


def test_triton_backends_are_refused_without_merged_experts_and_old_releases_are_eager():
    unmerged = SimpleNamespace(compile=False, tf32=False, merge_mole=False,
                               execution_mode=ExecutionMode.UMAS_FAST_PYTORCH)
    assert UMACalculator._default_hessian_mode(unmerged, False, None) == "numerical"
    unmerged.execution_mode = ExecutionMode.GENERAL
    assert UMACalculator._default_hessian_mode(unmerged, False, None) == "analytic"
    # FAIR-Chem releases without execution_mode have no Triton backend to avoid.
    old_release = SimpleNamespace(compile=False, tf32=False, merge_mole=True)
    assert UMACalculator._default_hessian_mode(old_release, False, None) == "analytic"


def test_parser_and_factory_default_fast_uma_torch_obc2_frequency_to_analytic(tmp_path):
    assert _parse("uma(inference=fast)")["model_options"]["hessian"] == "analytic"
    setter = factory.SetCalculator(
        "cpu", "uma", str(tmp_path / "job.out"), atoms=_water(), implicit="gb", solvent="water",
        model_options={"inference": "fast"}, charge_options={"source": "mol2"},
        solvation_options={"method": "gb", "implicit": "water", "experimental": True},
    )
    setter._resolve_uma_implicit_hessian_default(UMACalculator)
    assert setter.model_options["hessian"] == "analytic"


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.activation_checkpoint_chunk_size = 131072


def _checkpointed_stub(stub_uma, monkeypatch, *, error=None, initialized=True):
    calc, _calls = stub_uma
    blocks = torch.nn.ModuleList([_Block(), _Block()])
    backbone = SimpleNamespace(max_neighbors=300, cutoff=6.0)
    model = SimpleNamespace(modules=blocks.modules, module=SimpleNamespace(backbone=backbone))
    calc._predictor_unit = SimpleNamespace(
        inference_settings=_settings(), direct_forces=False, lazy_model_intialized=initialized, model=model,
    )
    calc._no_checkpoint_max_units = None
    seen = []
    stub = FAIRChemCalculator.calculate

    def model_call(self, atoms=None, properties=None, system_changes=None):
        chunks = [block.activation_checkpoint_chunk_size for block in blocks]
        seen.append(chunks)
        if error is not None and chunks[0] is None:
            raise error
        stub(self, atoms, properties, system_changes)

    monkeypatch.setattr(FAIRChemCalculator, "calculate", model_call)
    return calc, blocks, seen


def test_small_structures_skip_activation_checkpointing_and_restore_it(stub_uma, monkeypatch):
    calc, blocks, seen = _checkpointed_stub(stub_uma, monkeypatch)
    calc.calculate(_water(), properties=["energy", "forces"])
    assert seen == [[None, None]]
    assert [block.activation_checkpoint_chunk_size for block in blocks] == [131072, 131072]


def test_out_of_memory_without_checkpointing_reruns_with_it_and_remembers(stub_uma, monkeypatch):
    calc, blocks, seen = _checkpointed_stub(
        stub_uma, monkeypatch, error=RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    calc.calculate(_water(), properties=["energy", "forces"])
    assert seen == [[None, None], [131072, 131072]]
    assert calc.results["energy"] is not None
    assert calc._no_checkpoint_max_units == calc._graph_units(_water()) - 1
    moved = _water()
    moved.positions += 0.01
    calc.calculate(moved, properties=["energy", "forces"])
    assert seen[-1] == [131072, 131072]  # that size is not tried without checkpointing again
    assert [block.activation_checkpoint_chunk_size for block in blocks] == [131072, 131072]


def test_other_errors_without_checkpointing_restore_it_and_propagate(stub_uma, monkeypatch):
    calc, blocks, seen = _checkpointed_stub(stub_uma, monkeypatch, error=ValueError("bad graph"))
    with pytest.raises(ValueError, match="bad graph"):
        calc.calculate(_water(), properties=["energy", "forces"])
    assert seen == [[None, None]]  # no retry
    assert [block.activation_checkpoint_chunk_size for block in blocks] == [131072, 131072]
    assert calc._no_checkpoint_max_units is None


def test_the_first_lazy_initializing_pass_keeps_checkpointing(stub_uma, monkeypatch):
    calc, _blocks, seen = _checkpointed_stub(stub_uma, monkeypatch, initialized=False)
    calc.calculate(_water(), properties=["energy", "forces"])
    assert seen == [[131072, 131072]]


def test_cuda_skips_checkpointing_only_within_the_free_memory_budget(stub_uma, monkeypatch):
    from maple.function.calculator.uma import _uma_calculator as uma_module

    calc, _blocks, seen = _checkpointed_stub(stub_uma, monkeypatch)
    calc.device = SimpleNamespace(type="cuda")
    units = calc._graph_units(_water())
    needed = uma_module.UMA_NO_CHECKPOINT_BASE_BYTES + uma_module.UMA_NO_CHECKPOINT_BYTES_PER_UNIT * units
    calc._gpu_budget = lambda: float(needed - 1)
    calc.calculate(_water(), properties=["energy", "forces"])
    calc._gpu_budget = lambda: float(needed)
    moved = _water()
    moved.positions += 0.01
    calc.calculate(moved, properties=["energy", "forces"])
    assert seen == [[131072, 131072], [None, None]]


def test_periodic_cells_use_the_neighbour_count_not_the_all_pairs_bound(stub_uma, monkeypatch):
    from ase.build import bulk

    calc, _blocks, _seen = _checkpointed_stub(stub_uma, monkeypatch)
    cell = bulk("Cu", "fcc", a=3.6, cubic=True)  # 4 atoms; periodic images give ~79 neighbours each
    units = calc._graph_units(cell)
    assert units > len(cell) ** 2
    calc._no_checkpoint_max_units = units - 1
    assert calc._skip_checkpointing(cell) is False
    calc._no_checkpoint_max_units = units
    assert calc._skip_checkpointing(cell) is True


@pytest.mark.skipif(
    not os.environ.get("MAPLE_UMA_TEST_CHECKPOINT"),
    reason="set MAPLE_UMA_TEST_CHECKPOINT to a UMA checkpoint file to run",
)
def test_real_uma_fast_matches_default_energy_forces_and_analytic_hessian():
    from maple.function.read.filereader.mol2_reader import MOL2Reader

    checkpoint = os.environ["MAPLE_UMA_TEST_CHECKPOINT"]
    atoms = MOL2Reader(str(DATA / "amber_gb_reference/mol2/mobley_4483973.mol2"), charge=0, mult=1)
    results = {}
    for inference in ("default", "fast"):
        calc = UMACalculator("cpu", checkpoint_path=checkpoint, inference_settings=inference)
        assert calc.hessian == "analytic"
        energies, forces = [], []
        for shift in (0.0, 0.01, 0.02):  # later passes skip activation checkpointing
            member = atoms.copy()
            member.positions += shift
            member.calc = calc
            energies.append(member.get_potential_energy())
            forces.append(member.get_forces())
        member = atoms.copy()
        member.calc = calc
        results[inference] = (np.array(energies), np.array(forces), calc.get_hessian(member))
        assert calc._predictor_unit.inference_settings.merge_mole is (inference == "fast")
    (e0, f0, h0), (e1, f1, h1) = results["default"], results["fast"]
    assert np.abs(e1 - e0).max() < 1e-7 and np.abs(f1 - f0).max() < 1e-6
    assert np.abs(h1 - h0).max() < 1e-5
