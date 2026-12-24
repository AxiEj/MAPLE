"""MAPLE's mainline calculator result-unit convention.

MAPLE ASE calculators publish Hartree, Hartree/Angstrom and Hartree/Angstrom^2
in ``results``, ``get_hessian`` and ``get_hvp``.  ``CalcABC._finalize_results``
converts an eV-native backend's energy/forces exactly once with ``EV2HARTREE``;
Hessians handed to it are already Hartree/Angstrom^2.  Route-2 evaluation
records stay eV-named and eV-valued.  These are unit-bookkeeping software
tests, not scientific validation.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import all_changes

from maple.function.calculator.calculator_base import (
    CalcABC,
    EV2HARTREE,
    reject_implicit_solvent_derivatives,
)
from maple.function.calculator.route2 import PureMACEPolarTorchCalculator
from maple.function.dispatcher.dispatcher import Dispatcher
from maple.function.route2_smd_profiles import (
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE,
    route2_smd_profile_spec,
)
from maple.solvation.api.scalar_registry import (
    PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
)
from maple.solvation.coupling.state_equation import geometry_sha256
from maple.solvation.derivatives.analytic import (
    AnalyticForceEvaluation,
    AnalyticHessianEvaluation,
    AnalyticHVPEvaluation,
)
from maple.solvation.models.base import model_input_sha256


NATIVE_ENERGY = -2.5
NATIVE_FORCES = np.array([[1.0, -2.0, 3.0]])
UNIT_SCALES = (
    pytest.param("eV", EV2HARTREE, id="ev-native"),
    pytest.param("hartree", 1.0, id="hartree-native"),
)


class _Backend(CalcABC):
    """Fixed native E/F in the declared ``MODEL_ENERGY_UNIT``."""

    implemented_properties = ("energy", "free_energy", "forces")

    def __init__(self, unit: str = "eV", *, solvent_correction=None):
        super().__init__()
        self.MODEL_ENERGY_UNIT = unit
        self.solvent_correction = solvent_correction
        self.calculate_calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        atoms = super().calculate(atoms, properties, system_changes)
        self.calculate_calls += 1
        forces = NATIVE_FORCES.copy() if "forces" in (properties or ()) else None
        self._finalize_results(atoms, energy=NATIVE_ENERGY, forces=forces)


class _StructuredCorrection:
    """Additive solvation provider; its values are Hartree by contract."""

    supported_properties = {"energy", "forces"}

    @staticmethod
    def evaluate(_atoms, *, need_forces=False):
        return SimpleNamespace(
            energy_hartree=-0.25,
            forces_hartree_per_angstrom=(
                np.array([[0.1, 0.2, 0.3]]) if need_forces else None
            ),
            components_hartree={"delta_g_solv": -0.25},
            leaf_components_hartree={"pcm": -0.25},
            derived_totals_hartree={"delta_g_solv": -0.25},
            provenance={"provider": "fake", "standard_state": "test"},
        )


class _LegacyGetEnergyCorrection:
    supported_properties = {"energy"}

    @staticmethod
    def get_energy(_atoms):
        return np.asarray(0.125), None


def test_ev_native_backend_publishes_hartree_results():
    atoms = Atoms("H")
    calc = _Backend("eV")
    atoms.calc = calc

    np.testing.assert_allclose(
        atoms.get_forces(), NATIVE_FORCES * EV2HARTREE, rtol=1e-14, atol=0.0
    )
    assert atoms.get_potential_energy() == pytest.approx(
        NATIVE_ENERGY * EV2HARTREE, rel=1e-14
    )
    assert calc.results["free_energy"] == calc.results["energy"]
    assert calc.calculate_calls == 1


def test_hartree_native_backend_results_are_unchanged():
    atoms = Atoms("H")
    calc = _Backend("hartree")
    atoms.calc = calc

    np.testing.assert_array_equal(atoms.get_forces(), NATIVE_FORCES)
    assert atoms.get_potential_energy() == NATIVE_ENERGY
    assert calc.results["free_energy"] == NATIVE_ENERGY


@pytest.mark.parametrize(("unit", "scale"), UNIT_SCALES)
def test_structured_solvation_is_added_in_hartree_with_gas_and_combined_ledger(
    unit, scale
):
    atoms = Atoms("H")
    calc = _Backend(unit, solvent_correction=_StructuredCorrection())
    atoms.calc = calc

    gas = NATIVE_ENERGY * scale
    assert atoms.get_potential_energy() == pytest.approx(gas - 0.25, rel=1e-14)
    np.testing.assert_allclose(
        atoms.get_forces(),
        NATIVE_FORCES * scale + np.array([[0.1, 0.2, 0.3]]),
        rtol=1e-14,
        atol=0.0,
    )
    solvation = calc.results["solvation"]
    assert solvation["energy_hartree"] == -0.25
    assert solvation["energy_role"] == "solvation_correction"
    assert solvation["solvation_correction_hartree"] == -0.25
    assert solvation["delta_g_solv_hartree"] == -0.25
    assert solvation["gas_energy_hartree"] == pytest.approx(gas, rel=1e-14)
    assert solvation["combined_energy_hartree"] == pytest.approx(
        gas - 0.25, rel=1e-14
    )
    assert solvation["combined_energy_hartree"] == calc.results["energy"]
    assert solvation["leaf_components_hartree"] == {"pcm": -0.25}


def test_legacy_energy_correction_is_added_in_hartree_and_rejects_forces():
    atoms = Atoms("H")
    calc = _Backend("eV", solvent_correction=_LegacyGetEnergyCorrection())
    calc.chargecalc = lambda _atoms, *, total_charge: np.asarray([total_charge])
    atoms.calc = calc

    assert atoms.get_potential_energy() == pytest.approx(
        NATIVE_ENERGY * EV2HARTREE + 0.125, rel=1e-14
    )
    with pytest.raises(NotImplementedError):
        atoms.get_forces()
    assert calc.results == {}
    assert calc.calculate_calls == 1


def test_changing_correction_invalidates_same_geometry_energy_and_forces():
    atoms = Atoms("H")
    calc = _Backend("hartree")
    atoms.calc = calc
    atoms.get_forces()
    calc.solvent_correction = _StructuredCorrection()
    assert calc.get_property("energy", allow_calculation=False) is None
    np.testing.assert_array_equal(atoms.get_forces(), NATIVE_FORCES + [[0.1, 0.2, 0.3]])
    assert atoms.get_potential_energy() == NATIVE_ENERGY - 0.25

    calc.solvent_correction = None
    assert calc.results == {}
    assert getattr(calc, "solvation_result", None) is None
    assert atoms.get_potential_energy() == NATIVE_ENERGY
    assert set(calc.results) == {"energy", "free_energy"}


@pytest.mark.parametrize(
    "prop", ["force", "forces", "stress", "stresses", "virial", "virials", "hessian", "hvp"]
)
def test_additive_derivatives_require_explicit_force_support(prop):
    calc = _Backend(solvent_correction=_LegacyGetEnergyCorrection())
    with pytest.raises(NotImplementedError):
        reject_implicit_solvent_derivatives(calc, prop)
    calc.solvent_correction = _StructuredCorrection()
    if prop in ("force", "forces"):
        assert reject_implicit_solvent_derivatives(calc, prop) == [prop]
    else:
        with pytest.raises(NotImplementedError):
            reject_implicit_solvent_derivatives(calc, prop)


@pytest.mark.parametrize("bad", [None, np.zeros((2, 3)), np.full((1, 3), np.nan)])
def test_failed_solvent_force_cannot_publish_gas_force_or_previous_result(bad):
    class Correction(_StructuredCorrection):
        @staticmethod
        def evaluate(atoms, *, need_forces=False):
            result = _StructuredCorrection.evaluate(atoms, need_forces=need_forces)
            if need_forces:
                result.forces_hartree_per_angstrom = bad
            return result

    atoms = Atoms("H")
    calc = _Backend("hartree", solvent_correction=Correction())
    atoms.calc = calc
    assert atoms.get_potential_energy() == NATIVE_ENERGY - 0.25
    with pytest.raises(NotImplementedError if bad is None else ValueError):
        atoms.get_forces()
    assert calc.results == {}
    assert getattr(calc, "solvation_result", None) is None


def test_additive_batch_restores_single_result_without_a_stale_second_ledger():
    class Correction(_StructuredCorrection):
        @staticmethod
        def evaluate(atoms, *, need_forces=False):
            result = _StructuredCorrection.evaluate(atoms, need_forces=need_forces)
            result.energy_hartree = float(atoms.positions[0, 0])
            return result

    calc = _Backend("hartree", solvent_correction=Correction())
    single = Atoms("H")
    other = Atoms("H", positions=[[1.0, 0.0, 0.0]])
    assert calc.get_property("energy", single) == NATIVE_ENERGY
    assert calc.calculate_batch([other], ["energy"])["energy"][0] == NATIVE_ENERGY + 1
    assert calc.get_property("energy", single, allow_calculation=False) == NATIVE_ENERGY
    assert calc.results["solvation"]["delta_g_solv_hartree"] == 0.0
    assert not hasattr(calc, "solvation_result")


def test_direct_solvent_access_respects_provider_contract():
    class Correction:
        provider_api_version = 1
        supported_properties = {"energy", "forces"}

        def evaluate(self, atoms, *, need_forces=False, calculator):
            assert calculator is backend
            return _StructuredCorrection.evaluate(atoms, need_forces=need_forces)

    atoms = Atoms("H")
    correction = Correction()
    backend = _Backend(solvent_correction=correction)
    assert backend.implicit_solv_energy(atoms) == -0.25
    delta, force = backend.implicit_solv_energy_and_force(atoms)
    assert delta == -0.25
    np.testing.assert_array_equal(force, [[0.1, 0.2, 0.3]])
    correction.supported_properties = {"energy"}
    with pytest.raises(NotImplementedError):
        backend.implicit_solv_energy_and_force(atoms)


def test_analytic_hessian_is_published_once_in_hartree():
    class _AnalyticBackend(_Backend):
        hessian = "analytic"

        @staticmethod
        def _analytic_hessian(_atoms):
            # Backend contract: already Hartree/A^2 (eV backends scale the
            # energy by EV2HARTREE inside the differentiated function).
            return np.diag([1.0, 2.0, 3.0])

    atoms = Atoms("H")
    calc = _AnalyticBackend("eV")
    public = calc.get_hessian(atoms)
    np.testing.assert_array_equal(public, np.diag([1.0, 2.0, 3.0]))

    calc._finalize_results(atoms, energy=0.0, hessian=public)
    np.testing.assert_array_equal(calc.results["hessian"], public)


def test_numerical_hessian_of_ev_backend_is_hartree_per_a2():
    stiffness_eV_per_A2 = np.array([2.0, 3.0, 4.0])

    class _HarmonicEVBackend(CalcABC):
        """E = sum(k x^2)/2 in eV and F = -k x in eV/A for one atom."""

        implemented_properties = ("energy", "free_energy", "forces")
        MODEL_ENERGY_UNIT = "eV"
        hessian = "numerical"

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            atoms = super().calculate(atoms, properties, system_changes)
            x = atoms.positions.reshape(-1)
            self._finalize_results(
                atoms,
                energy=0.5 * float(stiffness_eV_per_A2 @ (x * x)),
                forces=(-stiffness_eV_per_A2 * x).reshape(1, 3),
            )

    atoms = Atoms("H", positions=[[0.1, -0.2, 0.3]])
    hessian = _HarmonicEVBackend().get_hessian(atoms)

    np.testing.assert_allclose(
        hessian, np.diag(stiffness_eV_per_A2) * EV2HARTREE, rtol=1e-9, atol=1e-12
    )


def test_dispatcher_and_direct_single_point_print_hartree_without_double_conversion(
    tmp_path,
):
    from maple.function.dispatcher.sp.sp import SinglePoint

    expected_energy = f"Energy: {NATIVE_ENERGY * EV2HARTREE:.10f} Hartree"
    # Gradient = -force; the first force component is 1.0 eV/A.
    expected_gradient = f"{-1.0 * EV2HARTREE:.8f}"

    atoms = Atoms("H")
    raw = _Backend("eV")
    atoms.calc = raw
    output = tmp_path / "sp.out"
    command = SimpleNamespace(params={"level": "medium", "sp": {"verbose": 1}})
    Dispatcher()(command, "sp", atoms, str(output))

    assert atoms.calc is raw
    assert raw.calculate_calls == 1
    assert raw.results["energy"] == pytest.approx(NATIVE_ENERGY * EV2HARTREE)
    text = output.read_text(encoding="utf-8")
    assert expected_energy in text
    assert expected_gradient in text

    direct_atoms = Atoms("H")
    direct = _Backend("eV")
    direct_atoms.calc = direct
    direct_output = tmp_path / "direct-sp.out"
    SinglePoint(str(direct_output), direct_atoms, {"sp": {"verbose": 1}}).run()

    assert direct.calculate_calls == 1
    assert expected_energy in direct_output.read_text(encoding="utf-8")


class _TorchRecordPES:
    """Fake V3 PES that keeps the eV evaluation records the facade receives."""

    provider_id = "test.hartree-convention.torch"
    device = "cpu"

    def __init__(self, spec) -> None:
        self.scalar_contract_id = spec.scalar_contract_id
        self.profile_id = spec.name
        coupling = np.arange(81.0).reshape(9, 9) / 100.0
        self.hessian_eV_per_A2 = coupling + coupling.T + np.diag(np.arange(1.0, 10.0))
        self.last_hvp_evaluation: AnalyticHVPEvaluation | None = None

    @staticmethod
    def configuration_sha256() -> str:
        return "f" * 64

    def get_potential_energy(self, atoms) -> float:
        return NATIVE_ENERGY

    def _forces_eV_per_A(self, atoms) -> np.ndarray:
        return -0.01 * np.arange(1.0, 3 * len(atoms) + 1).reshape(len(atoms), 3)

    def evaluate_forces(self, atoms) -> AnalyticForceEvaluation:
        return AnalyticForceEvaluation(
            energy_eV=NATIVE_ENERGY,
            forces_eV_per_A=self._forces_eV_per_A(atoms),
            geometry_sha256=geometry_sha256(atoms),
            model_input_sha256=model_input_sha256(atoms),
            configuration_sha256=self.configuration_sha256(),
            scalar_contract_id=self.scalar_contract_id,
            device=self.device,
            component_energies_eV={"test": NATIVE_ENERGY},
            provider_id=self.provider_id,
            profile_id=self.profile_id,
            verification_evidence_id=PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
            computation_dtype="float64",
        )

    def evaluate_hessian(self, atoms) -> AnalyticHessianEvaluation:
        return AnalyticHessianEvaluation(
            hessian_eV_per_A2=self.hessian_eV_per_A2,
            forces_eV_per_A=self._forces_eV_per_A(atoms),
            energy_eV=NATIVE_ENERGY,
            geometry_sha256=geometry_sha256(atoms),
            configuration_sha256=self.configuration_sha256(),
            scalar_contract_id=self.scalar_contract_id,
            device=self.device,
            component_energies_eV={"test": NATIVE_ENERGY},
            diagnostics={},
            provider_id=self.provider_id,
            profile_id=self.profile_id,
            verification_evidence_id=PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
            computation_dtype="float64",
        )

    def evaluate_hvp(self, atoms, direction) -> AnalyticHVPEvaluation:
        probe = np.asarray(direction, dtype=np.float64)
        evaluation = AnalyticHVPEvaluation(
            force_evaluation=self.evaluate_forces(atoms),
            direction=probe,
            hvp_eV_per_A2=(self.hessian_eV_per_A2 @ probe.reshape(-1)).reshape(-1, 3),
        )
        self.last_hvp_evaluation = evaluation
        return evaluation


def test_pure_torch_results_hessian_and_hvp_are_ev2hartree_times_ev_records():
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        info={"charge": 0, "mult": 1},
    )
    spec = route2_smd_profile_spec(
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V3_PROFILE
    )
    pes = _TorchRecordPES(spec)
    calculator = PureMACEPolarTorchCalculator._from_test_pes(
        atoms=atoms, solvent="water", device="cpu", profile_spec=spec, pes=pes
    )
    atoms.calc = calculator

    force_record = pes.evaluate_forces(atoms)
    np.testing.assert_allclose(
        atoms.get_forces(),
        EV2HARTREE * force_record.forces_eV_per_A,
        rtol=1e-14,
        atol=0.0,
    )
    assert atoms.get_potential_energy() == pytest.approx(
        EV2HARTREE * force_record.energy_eV, rel=1e-14
    )

    hessian = calculator.get_hessian(atoms)
    hessian_record = calculator.get_hessian_evaluation(atoms)
    np.testing.assert_allclose(
        hessian, EV2HARTREE * hessian_record.hessian_eV_per_A2, rtol=1e-14, atol=0.0
    )
    # The immutable record itself stays eV-valued.
    np.testing.assert_array_equal(
        hessian_record.hessian_eV_per_A2, pes.hessian_eV_per_A2
    )

    direction = np.linspace(-0.4, 0.4, 9)
    hvp, forces, energy = calculator.get_hvp(atoms, direction)
    record = pes.last_hvp_evaluation
    assert record is not None
    np.testing.assert_allclose(
        np.asarray(hvp),
        EV2HARTREE * record.hvp_eV_per_A2.reshape(-1),
        rtol=1e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(forces),
        EV2HARTREE * record.force_evaluation.forces_eV_per_A.reshape(-1),
        rtol=1e-14,
        atol=0.0,
    )
    assert float(energy) == pytest.approx(
        EV2HARTREE * record.force_evaluation.energy_eV, rel=1e-14
    )
    # Hn is consistent with the published Hartree Hessian.
    np.testing.assert_allclose(
        np.asarray(hvp), hessian @ direction, rtol=1e-12, atol=1e-15
    )
