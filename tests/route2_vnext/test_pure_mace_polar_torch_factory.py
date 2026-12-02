from __future__ import annotations

from types import SimpleNamespace
import json

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from maple.function.calculator.route2 import (
    PureMACEPolarTorchCalculator,
    is_pure_mace_polar_torch_calculator,
    is_pure_mace_polar_workflow_calculator,
)
from maple.function.calculator.set_calculator import SetCalculator
from maple.function.dispatcher.dispatcher import Dispatcher
from maple.function.dispatcher.legacy_units import LegacyHartreeJobView
from maple.function.dispatcher.pure_nonmd_status import geometries_record
from maple.function.read.command_control import CommandControl
from maple.function.route2_smd_profiles import (
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V4_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V5_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5_PROFILE,
    pure_macepolar_expected_device,
    route2_smd_profile_spec,
    route2_smd_profiles_for_provider,
    validate_route2_smd_profile,
)
from maple.solvation.api.scalar_registry import (
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
    PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
    get_scalar_definition,
)
from maple.solvation.coupling.state_equation import geometry_sha256
from maple.solvation.derivatives.analytic import (
    AnalyticForceEvaluation,
    AnalyticHessianEvaluation,
    AnalyticHVPEvaluation,
)
from maple.solvation.models.base import model_input_sha256


def _water() -> Atoms:
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    atoms.info.update(charge=0, mult=1)
    return atoms


class _FakeTorchPES:
    provider_id = "test-torch-pes"

    def __init__(self, scalar_contract_id: str, *, device: str = "cpu") -> None:
        self.scalar_contract_id = scalar_contract_id
        self.device = device
        self.calls: list[str] = []

    def configuration_sha256(self) -> str:
        return "f" * 64

    def get_potential_energy(self, atoms) -> float:
        self.calls.append("energy")
        return -2.5

    def get_forces(self, atoms) -> np.ndarray:
        self.calls.append("forces")
        return np.full((len(atoms), 3), 0.125)

    def evaluate_forces(self, atoms) -> AnalyticForceEvaluation:
        version = 4 if self.scalar_contract_id.endswith("-v4") else 3
        kind = "cuda" if self.device.startswith("cuda") else "cpu"
        return AnalyticForceEvaluation(
            energy_eV=self.get_potential_energy(atoms),
            forces_eV_per_A=self.get_forces(atoms),
            geometry_sha256=geometry_sha256(atoms),
            model_input_sha256=model_input_sha256(atoms),
            configuration_sha256=self.configuration_sha256(),
            scalar_contract_id=self.scalar_contract_id,
            device=self.device,
            component_energies_eV={"test": -2.5},
            provider_id=self.provider_id,
            profile_id=f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v{version}",
            verification_evidence_id=(
                "route2-pure-macepolar-torch-fp32-v4-engineering-tests"
                if version == 4
                else "route2-pure-macepolar-torch-analytic-v3-contract-tests"
            ),
            computation_dtype="float32" if version == 4 else "float64",
        )

    def evaluate_hessian(self, atoms):
        self.calls.append("hessian")
        force_evaluation = self.evaluate_forces(atoms)
        return AnalyticHessianEvaluation(
            hessian_eV_per_A2=np.eye(3 * len(atoms)),
            forces_eV_per_A=np.full((len(atoms), 3), 0.125),
            energy_eV=-2.5,
            geometry_sha256=force_evaluation.geometry_sha256,
            configuration_sha256=force_evaluation.configuration_sha256,
            scalar_contract_id=force_evaluation.scalar_contract_id,
            device=force_evaluation.device,
            component_energies_eV={"test": -2.5},
            diagnostics={},
            provider_id=force_evaluation.provider_id,
            profile_id=force_evaluation.profile_id,
            verification_evidence_id=force_evaluation.verification_evidence_id,
            computation_dtype=force_evaluation.computation_dtype,
        )

    def hessian_vector_product(self, atoms, direction):
        self.calls.append("hvp")
        return np.asarray(direction, dtype=float)

    def evaluate_hvp(self, atoms, direction):
        force_evaluation = self.evaluate_forces(atoms)
        dtype = (
            np.float32
            if force_evaluation.computation_dtype == "float32"
            else np.float64
        )
        probe = np.asarray(direction, dtype=dtype)
        return AnalyticHVPEvaluation(
            force_evaluation=force_evaluation,
            direction=probe,
            hvp_eV_per_A2=self.hessian_vector_product(atoms, probe),
        )


def test_direct_prfo_constructor_keeps_uncertified_v3_closed(tmp_path):
    from maple.function.dispatcher.ts.algorithm.PRFO import PRFO

    calc = _fake_calculator()
    atoms = _water()
    atoms.calc = calc
    output = tmp_path / "must-not-run.out"
    with pytest.raises(ValueError, match="P-RFO remains closed"):
        PRFO(str(output), atoms)
    assert not output.exists()
    assert calc.pes.calls == []


def _fake_calculator() -> PureMACEPolarTorchCalculator:
    atoms = _water()
    spec = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE
    )
    return PureMACEPolarTorchCalculator._from_test_pes(
        atoms=atoms,
        solvent="water",
        device="cpu",
        profile_spec=spec,
        pes=_FakeTorchPES(spec.scalar_contract_id),
    )


def _fake_v4_calculator() -> PureMACEPolarTorchCalculator:
    atoms = _water()
    spec = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V4_PROFILE
    )
    return PureMACEPolarTorchCalculator._from_test_pes(
        atoms=atoms,
        solvent="water",
        device="cpu",
        profile_spec=spec,
        pes=_FakeTorchPES(spec.scalar_contract_id),
    )


def test_v4_prfo_requires_dispatcher_unit_boundary(tmp_path):
    from maple.function.dispatcher.ts.algorithm.PRFO import PRFO

    atoms = _water()
    atoms.calc = _fake_v4_calculator()
    with pytest.raises(ValueError, match="must enter through Dispatcher"):
        PRFO(str(tmp_path / "raw-v4.out"), atoms, {"max_iter": 1})
    atoms.calc = LegacyHartreeJobView(atoms.calc)
    job = PRFO(str(tmp_path / "v4-candidate.out"), atoms, {"max_iter": 1})
    assert job.atoms is atoms


def test_v4_dimer_forces_analytic_hvp_even_if_user_requests_finite_difference(tmp_path):
    from maple.function.dispatcher.ts.algorithm.dimer import Dimer

    atoms = _water()
    atoms.calc = _fake_v4_calculator()
    with pytest.raises(ValueError, match="must enter through Dispatcher"):
        Dimer(str(tmp_path / "raw-dimer.out"), atoms, {"max_iter": 1})
    atoms.calc = LegacyHartreeJobView(atoms.calc)
    job = Dimer(
        str(tmp_path / "v4-dimer.out"), atoms, {"use_hvp": False, "max_iter": 1}
    )
    assert job.params.use_hvp is True
    assert job.hvp_fn is None
    calls = {"hvp": 0}
    raw = atoms.calc.raw_calculator

    def tuple_hvp(atoms, direction, *args, **kwargs):
        calls["hvp"] += 1
        return np.asarray(direction), np.zeros_like(direction), 0.0

    raw.get_hvp = tuple_hvp
    raw.get_forces = lambda *args, **kwargs: pytest.fail("separate force call")
    raw.get_potential_energy = lambda *args, **kwargs: pytest.fail(
        "separate energy call"
    )
    job.params.rot_max_iter = 1
    job._rotate_minimize_kappa(atoms.positions.reshape(-1), job.n)
    assert calls == {"hvp": 1}


def test_v4_dimer_writes_candidate_not_saddle_claim(tmp_path):
    from maple.function.dispatcher.ts.algorithm.dimer import Dimer

    atoms = _water()
    atoms.calc = LegacyHartreeJobView(_fake_v4_calculator())
    atoms.f_max_th = atoms.f_rms_th = atoms.dp_max_th = atoms.dp_rms_th = 1e-8
    output = tmp_path / "dimer.out"
    job = Dimer(
        str(output), atoms,
        {"use_hvp": False, "max_iter": 1, "rot_max_iter": 1, "random_seed": 7},
    )
    status = job.run()
    assert status["converged"] is False
    assert status["termination_class"] == "bounded_nonconvergence"
    assert (tmp_path / "dimer_dimer_candidate.xyz").is_file()
    assert not (tmp_path / "dimer_dimer_ts.xyz").exists()
    text = output.read_text()
    assert "INFORMATION ABOUT SADDLE CANDIDATE" in text
    assert "stationary-point certification is unavailable" in text
    assert "validation-failed" not in text


def test_dimer_success_reason_preserves_v2_and_names_v4_numerical_claim(monkeypatch):
    from maple.function.dispatcher.ts.algorithm.dimer import _stationary_success_reason

    monkeypatch.setattr(
        "maple.function.dispatcher.pure_nonmd_status.is_pure_torch_v4",
        lambda atoms: False,
    )
    assert _stationary_success_reason(object()) == "resolved_index_one_saddle"
    monkeypatch.setattr(
        "maple.function.dispatcher.pure_nonmd_status.is_pure_torch_v4",
        lambda atoms: True,
    )
    assert (
        _stationary_success_reason(object())
        == "computed_index_one_stationary_point"
    )


def test_v4_dispatcher_reports_numerical_success_without_scientific_certificate(
    monkeypatch, tmp_path
):
    atoms = _water()
    atoms.calc = _fake_v4_calculator()
    dispatcher = Dispatcher()
    monkeypatch.setattr(
        dispatcher,
        "_dispatch_legacy",
        lambda *args, **kwargs: {
            "schema": "maple-pure-nonmd-status-v2",
            "workflow": "ts",
            "method": "prfo",
            "executed": True,
            "termination_class": "converged",
            "converged": True,
            "termination_reason": "optimizer_converged",
            "iterations": 2,
            "final_metrics": {
                "optimizer_converged": True,
                "numerical_stationary_point_validated": True,
            },
            "geometry": geometries_record(atoms),
            "trace": [],
        },
    )
    output = tmp_path / "numerical-ts.out"
    command = SimpleNamespace(params={"method": "prfo"})

    dispatcher(command, "ts", atoms, str(output))

    record = json.loads((tmp_path / "numerical-ts_status.json").read_text())
    assert record["schema"] == "maple-route2-workflow-outcome-v2"
    assert record["optimizer_converged"] is True
    assert record["numerical_stationary_point_validated"] is True
    assert record["certificate_status"] == "unavailable"
    assert record["scientific_certified"] is None
    assert record["candidate_only"] is False
    assert record["task_success"] is True


def test_v4_dispatcher_rejects_mixed_path_charge_before_task_execution(
    monkeypatch, tmp_path
):
    left = _water()
    right = _water()
    right.info["charge"] = 1
    left.calc = _fake_v4_calculator()
    right.calc = left.calc
    dispatcher = Dispatcher()
    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(dispatcher, "_dispatch_legacy", forbidden)
    command = SimpleNamespace(params={"method": "neb"})
    with pytest.raises(ValueError, match="symbols, masses, charge, and multiplicity"):
        dispatcher(command, "ts", [left, right], str(tmp_path / "path.out"))
    assert called is False


@pytest.mark.parametrize(
    ("jobtype", "params"),
    [
        ("freq", {"method": "mw"}),
        ("irc", {"method": "gs", "mode_index": 0}),
        ("ts", {"method": "prfo"}),
        ("ts", {"method": "dimer"}),
        ("opt", {"method": "rfo"}),
        ("md", {"ensemble": "nve"}),
    ],
)
def test_v4_derivative_and_md_workflows_reject_constraints_before_execution(
    monkeypatch, tmp_path, jobtype, params
):
    atoms = _water()
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.calc = _fake_v4_calculator()
    dispatcher = Dispatcher()
    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(dispatcher, "_dispatch_legacy", forbidden)
    with pytest.raises(ValueError, match="do not support atom constraints"):
        dispatcher(
            SimpleNamespace(params=params), jobtype, atoms,
            str(tmp_path / f"{jobtype}.out"),
        )
    assert called is False


def test_v4_force_only_lbfgs_keeps_existing_constraint_path(monkeypatch, tmp_path):
    atoms = _water()
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.calc = _fake_v4_calculator()
    dispatcher = Dispatcher()
    monkeypatch.setattr(
        dispatcher,
        "_dispatch_legacy",
        lambda *args, **kwargs: {
            "schema": "maple-pure-nonmd-status-v2",
            "workflow": "opt",
            "method": "lbfgs",
            "executed": True,
            "termination_class": "converged",
            "converged": True,
            "termination_reason": "force_criteria_satisfied",
            "iterations": 1,
            "final_metrics": {},
            "geometry": geometries_record(atoms),
            "trace": [],
        },
    )
    result = dispatcher(
        SimpleNamespace(params={"method": "lbfgs"}), "opt", atoms,
        str(tmp_path / "lbfgs.out"),
    )
    assert result["task_success"] is True


def test_v3_profiles_are_explicit_torch_identities_and_do_not_mutate_legacy():
    cpu = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE
    )
    cuda = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3_PROFILE
    )

    assert cpu.provider == cuda.provider == "torch"
    assert (
        cpu.execution_route == cuda.execution_route == "pure-torch-analytic-total-pes"
    )
    assert cpu.nonpolar_model == cuda.nonpolar_model == "torch-legacy-smd-cds"
    assert (
        cpu.supported_solvents
        == cuda.supported_solvents
        == frozenset({"water", "hexane"})
    )
    assert cpu.experimental_task_allowlist == ("sp", "opt", "freq")
    assert cuda.experimental_task_allowlist == cpu.experimental_task_allowlist
    assert cpu.allowed_response_modes == cuda.allowed_response_modes == ("frozen",)
    assert pure_macepolar_expected_device(cpu) == "cpu"
    assert pure_macepolar_expected_device(cuda) == "cuda"
    assert {cpu.name, cuda.name}.issubset(route2_smd_profiles_for_provider("torch"))
    assert validate_route2_smd_profile("torch", cpu.name, solvent="hexane") is cpu
    with pytest.raises(ValueError, match="does not support solvent"):
        validate_route2_smd_profile("torch", cpu.name, solvent="ethanol")
    with pytest.raises(ValueError, match="provider=pyddx"):
        validate_route2_smd_profile("pyddx", cpu.name, solvent="water")


@pytest.mark.parametrize(
    "scalar_id",
    [
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3,
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3,
    ],
)
def test_v3_scalar_registry_is_callable_but_not_release_admitted(scalar_id):
    scalar = get_scalar_definition(scalar_id)
    assert scalar.experimental_execution.energy
    assert scalar.experimental_execution.force
    assert scalar.experimental_execution.hessian_vector_product
    assert scalar.experimental_execution.hessian
    assert not scalar.experimental_execution.periodic_stress
    assert not scalar.enabled
    assert not scalar.admitted_capabilities.enabled_tiers
    assert scalar.nonpolar_profile == "torch-legacy-smd-cds"
    assert scalar.derivative_route.startswith("torch.float64 autograd")


def test_v4_profiles_register_fp32_l5_n194_without_mutating_v3():
    cpu = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V4_PROFILE
    )
    cuda = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4_PROFILE
    )
    v3 = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE
    )

    assert cpu.provider == cuda.provider == "torch"
    assert cpu.default_eligible and cuda.default_eligible
    assert pure_macepolar_expected_device(cpu) == "cpu"
    assert pure_macepolar_expected_device(cuda) == "cuda"
    assert "float32" in cpu.electronic_profile_binding
    assert "ddpcm-l5-n194" in cpu.electronic_energy_semantics
    assert "float64" in v3.electronic_profile_binding
    assert not v3.default_eligible


def test_v4_stationary_and_irc_policies_are_explicitly_distinct():
    from maple.function.route2_smd_profiles import route2_workflow_capability_for_params

    profile = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V4_PROFILE
    )
    assert route2_workflow_capability_for_params(
        profile, "ts", {"method": "prfo"}
    ).outcome_policy == "numerical_stationary"
    assert route2_workflow_capability_for_params(
        profile, "irc", {"method": "gs"}
    ).outcome_policy == "numerical_irc_auto"
    explicit = route2_workflow_capability_for_params(
        profile, "irc", {"method": "gs", "mode_index": 0}
    )
    assert explicit.outcome_policy == "exploratory_irc"
    assert explicit.execution_class == "candidate_only"


@pytest.mark.parametrize(
    "scalar_id",
    [
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4,
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4,
    ],
)
def test_v4_scalar_registry_is_experimental_and_has_only_v4_evidence(scalar_id):
    scalar = get_scalar_definition(scalar_id)
    assert scalar.experimental_execution.energy
    assert scalar.experimental_execution.force
    assert scalar.derivative_route.startswith("torch.float32 autograd")
    assert "float32-l5-n194" in scalar.continuum_profile
    assert scalar.experimental_evidence_artifact_ids == (
        PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
    )
    assert scalar.evidence_artifact_ids == ()
    assert not scalar.enabled


def test_torch_calculator_has_analytic_only_hessian_and_exact_typeguard():
    calculator = _fake_calculator()
    atoms = _water()
    atoms.calc = calculator

    assert calculator.SUPPORTED_HESSIAN_MODES == ("analytic",)
    assert is_pure_mace_polar_torch_calculator(calculator)
    assert is_pure_mace_polar_workflow_calculator(calculator)
    assert atoms.get_potential_energy() == pytest.approx(-2.5)
    np.testing.assert_allclose(atoms.get_forces(), 0.125)
    evaluation = calculator.get_hessian_evaluation(atoms)
    np.testing.assert_allclose(evaluation.hessian_eV_per_A2, np.eye(9))
    with pytest.raises(ValueError, match="does not accept a finite-difference step"):
        calculator.get_hessian(atoms, delta=0.004)
    hvp, forces, energy = calculator.get_hvp(atoms, np.ones((3, 3)))
    np.testing.assert_allclose(np.asarray(hvp), 1.0)
    np.testing.assert_allclose(np.asarray(forces), 0.125)
    assert float(energy) == pytest.approx(-2.5)
    assert not is_pure_mace_polar_torch_calculator(
        SimpleNamespace(workflow_kind=calculator.workflow_kind)
    )


def test_identified_hessian_context_tracks_charge_and_recomputes_on_change():
    atoms = _water()
    calculator = _fake_v4_calculator()
    atoms.calc = calculator

    neutral = calculator.get_identified_hessian_evaluation(atoms)
    atoms.info.update(charge=2, mult=1)
    ionic = calculator.get_identified_hessian_evaluation(atoms)

    assert neutral.charge == 0 and neutral.multiplicity == 1
    assert ionic.charge == 2 and ionic.multiplicity == 1
    assert neutral.model_input_sha256 != ionic.model_input_sha256
    assert calculator.pes.calls.count("hessian") == 2


def test_identified_hessian_context_cannot_be_forged_or_relabelled():
    from maple.function.calculator.route2 import _mace_polar_torch_calculator as module

    with pytest.raises(TypeError, match="calculator-issued"):
        module._IdentifiedAnalyticHessianEvaluation(
            evaluation=object(),
            model_input_sha256="a" * 64,
            charge=0,
            multiplicity=1,
            configuration_sha256="b" * 64,
            profile_id="profile",
            scalar_contract_id="scalar",
            device="cpu",
            _token=None,
        )
    context = _fake_v4_calculator().get_identified_hessian_evaluation(_water())
    with pytest.raises(AttributeError, match="immutable"):
        context.charge = 2


def test_torch_calculator_rejects_profile_device_mismatch(monkeypatch):
    spec = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3_PROFILE
    )
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is not available"):
        PureMACEPolarTorchCalculator._from_test_pes(
            atoms=_water(),
            solvent="water",
            device="cuda:0",
            profile_spec=spec,
            pes=_FakeTorchPES(spec.scalar_contract_id, device="cuda:0"),
        )
    with pytest.raises(ValueError, match="requires device=cuda"):
        PureMACEPolarTorchCalculator._from_test_pes(
            atoms=_water(),
            solvent="water",
            device="cpu",
            profile_spec=spec,
            pes=_FakeTorchPES(spec.scalar_contract_id),
        )


def test_torch_calculator_propagates_component_failure_without_fallback():
    class _FailingPES(_FakeTorchPES):
        def get_forces(self, atoms):
            raise RuntimeError("injected torch component failure")

    atoms = _water()
    spec = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE
    )
    atoms.calc = PureMACEPolarTorchCalculator._from_test_pes(
        atoms=atoms,
        solvent="water",
        device="cpu",
        profile_spec=spec,
        pes=_FailingPES(spec.scalar_contract_id),
    )
    with pytest.raises(RuntimeError, match="injected torch component failure"):
        atoms.get_forces()


def test_set_calculator_selects_torch_wrapper_without_legacy_provider(
    monkeypatch, tmp_path
):
    atoms = _water()
    profile = PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE
    scalar_id = EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3
    fake = _FakeTorchPES(scalar_id)
    monkeypatch.setattr(
        "maple.solvation.experimental.mace_polar_torch."
        "build_smd_mace_polar_torch_pes",
        lambda symbols, **kwargs: fake,
    )
    calculator = SetCalculator(
        device="cpu",
        model="macepolm",
        output=str(tmp_path / "factory.out"),
        atoms=atoms,
        d4=False,
        implicit="smd",
        solvent="water",
        solvation_options={
            "method": "smd",
            "implicit": "water",
            "experimental": True,
            "provider": "torch",
            "profile": profile,
            "response": "frozen",
            "standard_state": "1m",
        },
    ).set_calculator()

    assert type(calculator) is PureMACEPolarTorchCalculator
    assert calculator.pes is fake
    assert calculator.profile_spec.provider == "torch"
    log = (tmp_path / "factory.out").read_text()
    assert "provider=torch" in log
    assert "Hessian policy: analytic torch.float64 autograd only" in log
    assert "PySCF" not in log
    assert "Richardson" not in log


def test_set_calculator_defaults_torch_to_v5_and_routes_profile(monkeypatch, tmp_path):
    atoms = _water()
    profile = PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V5_PROFILE
    fake = _FakeTorchPES(EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5)
    observed = {}

    def fake_builder(symbols, **kwargs):
        observed.update(kwargs)
        return fake

    monkeypatch.setattr(
        "maple.solvation.experimental.mace_polar_torch."
        "build_smd_mace_polar_torch_pes",
        fake_builder,
    )
    calculator = SetCalculator(
        device="cpu",
        model="macepolm",
        output=str(tmp_path / "factory-v5.out"),
        atoms=atoms,
        implicit="smd",
        solvent="water",
        solvation_options={
            "method": "smd",
            "implicit": "water",
            "experimental": True,
            "provider": "torch",
            "standard_state": "1m",
        },
    ).set_calculator()

    assert calculator.pes is fake
    assert observed["profile"] == profile
    assert calculator.profile_spec.allowed_response_modes == ("frozen",)
    log = (tmp_path / "factory-v5.out").read_text()
    assert "dtype=float32 response=frozen" in log
    assert "torch-dense-l5/n194/tol=100eps(float32)/eta0.1" in log
    assert "guarded-lu-stability-estimate/recompute-pair-chunks" in log
    assert "CDS=torch-smooth-lebedev2702-w0.3-smd-cds-float32" in log
    assert "explicit float64 intermediates" in log


@pytest.mark.parametrize(
    "task_line",
    ["#sp", "#opt(method=lbfgs)", "#freq(method=mw,treat_imag_as_real=false)"],
)
def test_input_contract_accepts_only_initial_v3_workflows(task_line):
    command = CommandControl.from_settings(
        [
            "#model=macepolm",
            task_line,
            "#device=cpu",
            "#solv(implicit=water,method=smd,provider=torch,"
            f"profile={PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE},"
            "response=frozen,experimental=true)",
        ]
    )
    assert command.params["solv"]["provider"] == "torch"


def test_input_contract_accepts_explicit_v4_single_point():
    command = CommandControl.from_settings(
        [
            "#model=macepolm",
            "#sp",
            "#device=cpu",
            "#solv(implicit=water,method=smd,provider=torch,"
            f"profile={PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V4_PROFILE},"
            "response=frozen,experimental=true)",
        ]
    )
    assert command.params["solv"]["profile"].endswith("torch-cpu-v4")


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V5_PROFILE),
        ("cuda:0", PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5_PROFILE),
    ],
)
def test_input_contract_defaults_only_torch_to_device_specific_v5(device, expected):
    command = CommandControl.from_settings(
        [
            "#model=macepolm",
            "#sp",
            f"#device={device}",
            "#solv(implicit=water,method=smd,provider=torch," "experimental=true)",
        ]
    )
    assert command.params["solv"]["profile"] == expected
    assert command.params["solv"]["response"] == "frozen"


def test_registered_collection_factory_rejects_direct_construction():
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        RegisteredSPCollectionCalculatorFactory,
        SPCollectionSeedRecipe,
        is_registered_sp_collection_authority,
    )
    from maple.solvation.experimental.mace_polar_torch import (
        MACEPolarTorchPESSeedRecipe,
        RegisteredMACEPolarTorchPESFactory,
    )

    calculator_record = object.__new__(SPCollectionSeedRecipe)
    pes_record = object.__new__(MACEPolarTorchPESSeedRecipe)
    with pytest.raises(ValueError, match="verified seed"):
        RegisteredSPCollectionCalculatorFactory(object(), calculator_record)
    with pytest.raises(ValueError, match="verified seed"):
        RegisteredMACEPolarTorchPESFactory(object(), pes_record)
    counterfeit = object.__new__(RegisteredSPCollectionCalculatorFactory)
    object.__setattr__(counterfeit, "_pes_factory", object())
    object.__setattr__(counterfeit, "record", calculator_record)
    assert is_registered_sp_collection_authority(counterfeit) is False
    assert "ordered_symbols" not in SPCollectionSeedRecipe.__dataclass_fields__
    assert "model_input_sha256" not in SPCollectionSeedRecipe.__dataclass_fields__
    assert "symbols" not in MACEPolarTorchPESSeedRecipe.__dataclass_fields__


def test_setcalculator_owned_text_sink_never_reopens_or_falls_back(tmp_path, monkeypatch):
    import builtins

    from maple.function.calculator.set_calculator import SetCalculator

    calls: list[str] = []

    def sink(text: str) -> None:
        calls.append(text)

    calculator = SetCalculator(
        "cpu", "macepolm", str(tmp_path / "must-not-open.log"), log_sink=sink
    )
    monkeypatch.setattr(
        builtins,
        "open",
        lambda *args, **kwargs: pytest.fail("owned sink must not open the path"),
    )
    calculator.log_info(["first\n", "second\n"])
    calculator.log_error("broken\n")

    assert calls == ["first\nsecond\n", "ERROR: broken\n"]

    def failing_sink(text: str) -> None:
        raise OSError("sink failed")

    failing = SetCalculator(
        "cpu",
        "macepolm",
        str(tmp_path / "must-not-fallback.log"),
        log_sink=failing_sink,
    )
    with pytest.raises(OSError, match="sink failed"):
        failing.log_info(["one-write\n"])
    assert not (tmp_path / "must-not-fallback.log").exists()


def test_setcalculator_public_build_latches_first_sink_error(tmp_path):
    from types import MethodType
    from maple.function.calculator.set_calculator import SetCalculator

    first_error = OSError("first owned sink error")
    calls: list[str] = []

    def sink(text: str) -> None:
        calls.append(text)
        if len(calls) == 1:
            raise first_error
        raise OSError("sink retry replaced original error")

    calculator = SetCalculator(
        "cpu", "macepolm", str(tmp_path / "foreign.log"), log_sink=sink
    )

    def fail_build(self):
        self.log_info(["initializer-info\n"])
        raise AssertionError("unreachable")

    calculator._build_calculator = MethodType(fail_build, calculator)
    with pytest.raises(OSError) as captured:
        calculator.set_calculator()
    assert captured.value is first_error
    assert calls == ["initializer-info\n"]
    assert not (tmp_path / "foreign.log").exists()


def test_setcalculator_legacy_info_preserves_per_line_write_failure(monkeypatch):
    import builtins
    from maple.function.calculator.set_calculator import SetCalculator

    writes: list[str] = []

    class Handle:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def write(self, text):
            writes.append(text)
            if len(writes) == 2:
                raise OSError("second legacy write failed")

    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: Handle())
    calculator = SetCalculator("cpu", "macepolm", "legacy.log")
    with pytest.raises(OSError, match="second legacy write failed"):
        calculator.log_info(["first\n", "second\n", "third\n"])
    assert writes == ["first\n", "second\n"]


def test_pure_torch_spin_compatibility_is_class_level_and_cycle_free():
    import weakref
    from ase.calculators.calculator import Calculator
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )

    profile = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V4_PROFILE
    )
    scalar_contract_id = profile.scalar_contract_id
    if scalar_contract_id is None:
        raise AssertionError("registered V4 profile requires a scalar contract")
    pes = _FakeTorchPES(scalar_contract_id)
    calculator = PureMACEPolarTorchCalculator._from_test_pes(
        atoms=_water(), solvent="water", pes=pes, profile_spec=profile
    )
    assert (
        PureMACEPolarTorchCalculator.get_spin_polarized
        is Calculator._deprecated_get_spin_polarized
    )
    assert "get_spin_polarized" not in calculator.__dict__
    with pytest.warns(FutureWarning):
        assert calculator.get_spin_polarized() is False
    calculator_ref = weakref.ref(calculator)
    pes_ref = weakref.ref(pes)
    del calculator
    del pes
    assert calculator_ref() is None
    assert pes_ref() is None


def test_registered_collection_factory_releases_seed_and_binds_child_identity(
    monkeypatch,
):
    import gc
    import weakref

    import torch

    from maple.function.calculator.extra_correction.implicit.smd_cds import (
        smd_coulomb_radii,
    )
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
        RegisteredSPCollectionCalculatorFactory,
    )
    from maple.function.route2_smd_profiles import route2_smd_profile_spec
    from maple.function.route2_solvents import route2_solvent_spec
    from maple.solvation.continuum.torch_ddpcm import (
        TorchDDPCM,
        default_solve_residual_tolerance,
        default_topology_margin,
    )
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES
    from maple.solvation.models.mace_polar_fp32 import MACEPolarFP32Adapter
    from maple.solvation.nonpolar.legacy_smd_cds import (
        LegacySMDCDSConfig,
        TorchLegacySMDCDS,
    )

    profile = route2_smd_profile_spec(
        "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4"
    )
    adapter = object.__new__(MACEPolarFP32Adapter)
    object.__setattr__(adapter, "_testing", False)
    object.__setattr__(adapter, "_sealed", True)
    object.__setattr__(adapter, "provider_id", "official-provider")
    object.__setattr__(adapter, "model_profile_id", "official-profile")
    object.__setattr__(adapter, "device", "cpu")
    object.__setattr__(adapter, "dtype", torch.float32)
    monkeypatch.setattr(
        MACEPolarFP32Adapter, "configuration_sha256", lambda self: "a" * 64
    )
    monkeypatch.setattr(
        MACEPolarFP32Adapter,
        "metadata",
        lambda self: {"checkpoint_sha256": "b" * 64},
    )

    symbols = ("O", "H", "H")
    solvent = route2_solvent_spec("water")
    continuum = TorchDDPCM(
        symbols,
        smd_coulomb_radii(symbols, solvent="water"),
        dielectric=solvent.descriptors.dielectric,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=torch.float32,
        device="cpu",
        max_dense_bytes=1_000_000_000,
        solve_residual_tolerance=default_solve_residual_tolerance(torch.float32),
        topology_margin=default_topology_margin(torch.float32),
    )
    cds = TorchLegacySMDCDS(
        symbols,
        "water",
        device="cpu",
        dtype=torch.float32,
        config=LegacySMDCDSConfig(),
    )
    pes = object.__new__(MACEPolarTorchPES)
    object.__setattr__(pes, "_testing", False)
    object.__setattr__(pes, "_fp32", True)
    object.__setattr__(pes, "model", adapter)
    object.__setattr__(pes, "continuum", continuum)
    object.__setattr__(pes, "solvent_term", cds)
    object.__setattr__(pes, "symbols", symbols)
    object.__setattr__(pes, "device", "cpu")
    object.__setattr__(pes, "solvent", "water")
    object.__setattr__(pes, "profile_id", profile.name)
    object.__setattr__(pes, "scalar_contract_id", profile.scalar_contract_id)
    object.__setattr__(
        pes,
        "provider_id",
        "maple.pure-macepolar-frozen-ddpcm-legacy-cds.torch-v4",
    )
    seed = object.__new__(PureMACEPolarTorchCalculator)
    seed._model_name = "macepolm"
    seed._solvent = "water"
    seed._device = "cpu"
    seed._profile_spec = profile
    seed._pes = pes
    seed_ref = weakref.ref(seed)

    factory = RegisteredSPCollectionCalculatorFactory.from_seed(seed)
    del seed
    del pes
    gc.collect()

    assert seed_ref() is None
    assert factory.record.adapter_production is True
    assert factory.record.adapter_sealed is True
    assert factory.record.checkpoint_sha256 == "b" * 64
    assert factory._pes_factory.adapter is adapter
    preflight_builds = {"count": 0}
    real_build = type(factory._pes_factory).build

    def counted_build(self, child_symbols):
        preflight_builds["count"] += 1
        return real_build(self, child_symbols)

    monkeypatch.setattr(type(factory._pes_factory), "build", counted_build)
    first = Atoms(
        "OHH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        info={"charge": 0, "mult": 1},
    )
    second = Atoms(
        "CHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ],
        info={"charge": 0, "mult": 1},
    )
    third = Atoms(
        "NHHH",
        positions=[[0, 0, 0], [0.94, 0, 0], [-0.47, 0.81, 0], [-0.47, -0.81, 0]],
        info={"charge": 0, "mult": 1},
    )
    fourth = first.copy()
    fourth.info.update(charge=0, mult=1)
    collection_frames = (first, second, third, fourth)
    identities = tuple(factory.preflight(frame) for frame in collection_frames)
    first_identity, second_identity = identities[:2]
    assert preflight_builds["count"] == 0
    for frame, identity in zip(collection_frames, identities):
        child = factory.build(frame)
        factory.verify(frame, child, identity)
        del child
    assert preflight_builds["count"] == 4
    assert first_identity.ordered_symbols == ("O", "H", "H")
    assert second_identity.ordered_symbols == ("C", "H", "H", "H", "H")
    assert first_identity.ddpcm_configuration_sha256 != second_identity.ddpcm_configuration_sha256
    assert first_identity.cds_configuration_sha256 != second_identity.cds_configuration_sha256
    assert first_identity.pes_configuration_sha256 != second_identity.pes_configuration_sha256
    monkeypatch.setattr(
        MACEPolarFP32Adapter, "configuration_sha256", lambda self: "d" * 64
    )
    from maple.function.dispatcher.sp.collection import SPCollectionGlobalPreflightError
    with pytest.raises(SPCollectionGlobalPreflightError):
        factory.preflight(first)


@pytest.mark.parametrize(
    ("fp32", "device", "profile", "components"),
    [
        (True, "cpu", "profile-fp32", ("a" * 64, "b" * 64, "c" * 64)),
        (False, "cpu", "profile-fp64", ("d" * 64, "e" * 64, "f" * 64)),
        (True, "cuda:7", "profile-device", ("1" * 64, "2" * 64, "3" * 64)),
    ],
)
def test_pure_configuration_fingerprint_matches_immutable_old_payload(
    monkeypatch, fp32, device, profile, components
):
    import ast
    import textwrap
    from pathlib import Path
    from types import SimpleNamespace

    import maple.solvation.experimental.mace_polar_torch as module

    before = Path(
        "/mnt/c/Users/29860/.codex-artifacts/"
        "maple-route2-full-acceptance-20261108/boundary-repair-base/"
        "mace_polar_torch.py"
    )
    source = before.read_text()
    tree = ast.parse(source)
    old_node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_current_configuration_hash"
    )
    old_segment = ast.get_source_segment(source, old_node)
    if old_segment is None:
        raise AssertionError("immutable method source is unavailable")
    old_source = textwrap.dedent(old_segment)
    old_payloads: list[object] = []
    new_payloads: list[object] = []

    def old_sha(payload):
        old_payloads.append(payload)
        return "old-return"

    namespace = {
        "Path": Path,
        "_sha": old_sha,
        "source_files_sha256": lambda paths: "controlled-source-files",
        "mace_polar_learned_source_embedding_matrix": lambda: np.array([[1.0]]),
        "_SOURCE_CHARGE_ATOL_E": module._SOURCE_CHARGE_ATOL_E,
        "_HESSIAN_PARITY_BUDGET_EV_A2": module._HESSIAN_PARITY_BUDGET_EV_A2,
        "_SECOND_ORDER_CONTINUUM_LIMIT_BYTES": module._SECOND_ORDER_CONTINUUM_LIMIT_BYTES,
        "_MODEL_RUNTIME_RESERVE_BYTES": module._MODEL_RUNTIME_RESERVE_BYTES,
        "_CUDA_MODEL_RUNTIME_RESERVE_BYTES": module._CUDA_MODEL_RUNTIME_RESERVE_BYTES,
        "__file__": module.__file__,
    }
    exec(old_source, namespace)
    inputs = SimpleNamespace(
        provider_id="provider",
        scalar_contract_id="scalar",
        profile_id=profile,
        symbols=("O", "H", "H"),
        solvent="water",
        device=device,
        _fp32=fp32,
        _testing=False,
        _current_component_hashes=lambda: components,
    )
    old_return = namespace["_current_configuration_hash"](inputs)

    def new_sha(payload):
        new_payloads.append(payload)
        return "new-return"

    monkeypatch.setattr(module, "_sha", new_sha)
    monkeypatch.setattr(
        module, "source_files_sha256", lambda paths: "controlled-source-files"
    )
    monkeypatch.setattr(
        module,
        "mace_polar_learned_source_embedding_matrix",
        lambda: np.array([[1.0]]),
    )
    new_return = module.mace_polar_torch_configuration_fingerprint(
        provider_id=inputs.provider_id,
        scalar_contract_id=inputs.scalar_contract_id,
        profile_id=inputs.profile_id,
        symbols=inputs.symbols,
        solvent=inputs.solvent,
        device=inputs.device,
        fp32=inputs._fp32,
        component_hashes=components,
        testing=inputs._testing,
    )

    assert old_payloads == new_payloads
    assert old_return == "old-return"
    assert new_return == "new-return"


def test_input_contract_keeps_explicit_v3_unchanged():
    command = CommandControl.from_settings(
        [
            "#model=macepolm",
            "#sp",
            "#device=cpu",
            "#solv(implicit=water,method=smd,provider=torch,"
            f"profile={PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE},"
            "response=frozen,experimental=true)",
        ]
    )
    assert command.params["solv"]["profile"].endswith("torch-cpu-v3")


def test_non_torch_provider_still_requires_explicit_profile():
    with pytest.raises(ValueError, match="requires an explicit versioned profile"):
        CommandControl.from_settings(
            [
                "#model=macepolm",
                "#sp",
                "#device=cpu",
                "#solv(implicit=water,method=smd,provider=pyddx,"
                "response=frozen,experimental=true)",
            ]
        )


def test_torch_explicit_scf_is_not_replaced_by_default():
    with pytest.raises(ValueError, match="requires response in: frozen"):
        CommandControl.from_settings(
            [
                "#model=macepolm",
                "#sp",
                "#device=cpu",
                "#solv(implicit=water,method=smd,provider=torch,"
                "response=scf,experimental=true)",
            ]
        )


@pytest.mark.parametrize(
    "task_line",
    ["#ts(method=prfo)", "#irc(method=gs)", "#md(ensemble=nve,steps=1)"],
)
def test_input_contract_keeps_ts_irc_md_closed(task_line):
    with pytest.raises(ValueError, match="permits only experimental task"):
        CommandControl.from_settings(
            [
                "#model=macepolm",
                task_line,
                "#device=cpu",
                "#solv(implicit=water,method=smd,provider=torch,"
                f"profile={PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE},"
                "response=frozen,experimental=true)",
            ]
        )


def test_direct_dispatch_keeps_v3_md_closed(tmp_path):
    atoms = _water()
    atoms.calc = _fake_calculator()
    with pytest.raises(
        ValueError, match="TS, IRC, MD, and path workflows remain closed"
    ):
        Dispatcher()({}, "md", atoms, str(tmp_path / "md.out"))
