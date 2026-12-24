"""V5 native batching: B geometries of one molecule in one Torch graph.

Every batched component must reproduce its unbatched values member by member
(to the rounding of the batched kernels) together with exact per-member
gradients: no member may see another member's coordinates.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from maple.function.calculator.extra_correction.implicit.smd_cds import (
    smd_coulomb_radii,
)
from maple.function.route2_solvents import route2_solvent_spec
from maple.solvation.continuum.torch_ddpcm import TorchDDPCM
from maple.solvation.coupling.exact_gto import (
    mace_polar_learned_source_embedding_matrix,
)
from maple.solvation.nonpolar.smooth_smd_cds import TorchSmoothSMDCDS

V5_POLICIES = {
    "operator_assembly": "batched-fp32",
    "stability_check": "guarded-lu-power-estimate",
    "memory_policy": "recompute-pair-chunks",
    "topology_ambiguity": "warn",
}
# Development geometries (Angstrom) shared with test_smooth_sasa_cds.py.
SYMBOLS = ("C", "C", "O", "N", "H", "H", "H", "H", "H")
POSITIONS = np.array(
    [
        [-1.335, -0.191, 0.000], [0.165, 0.035, 0.000], [0.668, 1.155, 0.000],
        [0.907, -1.089, 0.000], [-1.582, -1.256, 0.000], [-1.766, 0.278, 0.884],
        [-1.766, 0.278, -0.884], [1.910, -1.012, 0.000], [0.470, -1.996, 0.000],
    ]
)
GLYCINE = (
    ("N", "C", "C", "O", "O", "H", "H", "H", "H", "H"),
    [
        [-1.870, 0.236, 0.000], [-0.628, -0.524, 0.000], [0.567, 0.405, 0.000],
        [0.455, 1.615, 0.000], [1.756, -0.233, 0.000], [-1.904, 0.844, 0.812],
        [-1.904, 0.844, -0.812], [-0.601, -1.176, 0.879], [-0.601, -1.176, -0.879],
        [2.471, 0.428, 0.000],
    ],
)
METHANETHIOL_AMINE = (
    ("C", "S", "C", "N", "H", "H", "H", "H", "H", "H", "H"),
    [
        [-1.786, 0.000, 0.000], [0.034, 0.000, 0.000], [0.578, 1.712, 0.000],
        [2.044, 1.837, 0.000], [-2.156, 1.022, 0.000], [-2.156, -0.511, 0.885],
        [-2.156, -0.511, -0.885], [0.216, 2.234, 0.889], [0.216, 2.234, -0.889],
        [2.382, 2.796, 0.000], [2.411, 1.335, 0.810],
    ],
)
MOLECULES = ((SYMBOLS, POSITIONS), GLYCINE, METHANETHIOL_AMINE)


def _members(
    coordinates, count: int, scale: float, seed: int, stretch: float | None = 1.25
) -> np.ndarray:
    """Distinct geometries; with ``stretch`` the last member is stretched."""

    base = np.asarray(coordinates, dtype=np.float64)
    rng = np.random.default_rng(seed)
    members = base + scale * rng.standard_normal((count, *base.shape))
    if stretch is not None:
        members[-1] = stretch * (base - base.mean(axis=0)) + base.mean(axis=0)
    return members


def _gradients(energies, positions):
    return torch.autograd.grad(energies.sum(), positions)[0]


@pytest.mark.parametrize("molecule", MOLECULES, ids=("acetamide", "glycine", "thio"))
@pytest.mark.parametrize("dtype", (torch.float64, torch.float32))
def test_batched_smooth_cds_equals_each_member(molecule, dtype) -> None:
    symbols, coordinates = molecule
    term = TorchSmoothSMDCDS(symbols, "water", dtype=dtype)
    members = _members(coordinates, 4, 0.08, seed=3)
    batch = torch.tensor(members, dtype=dtype, requires_grad=True)
    energies = term.energy_torch_batch(batch)
    gradient = _gradients(energies, batch)
    assert energies.shape == (len(members),)
    tolerance = 1e-12 if dtype is torch.float64 else 2e-6
    for index, geometry in enumerate(members):
        positions = torch.tensor(geometry, dtype=dtype, requires_grad=True)
        energy = term.energy_torch(positions)
        expected = torch.autograd.grad(energy, positions)[0]
        assert float(energies[index]) == pytest.approx(
            float(energy), rel=tolerance, abs=tolerance
        )
        scale = max(1.0, float(expected.abs().max()))
        assert float((gradient[index] - expected).abs().max()) <= tolerance * scale


def test_batched_smooth_cds_rejects_unbatched_input() -> None:
    symbols, coordinates = MOLECULES[0]
    term = TorchSmoothSMDCDS(symbols, "water", dtype=torch.float64)
    with pytest.raises(ValueError):
        term.energy_torch_batch(torch.tensor(coordinates, dtype=torch.float64))


def _v5_continuum() -> TorchDDPCM:
    water = route2_solvent_spec("water")
    return TorchDDPCM(
        SYMBOLS,
        smd_coulomb_radii(SYMBOLS, solvent="water"),
        dielectric=water.descriptors.dielectric,
        dtype=torch.float32,
        device="cpu",
        **V5_POLICIES,
    )


def _source(positions):
    embedding = torch.tensor(
        mace_polar_learned_source_embedding_matrix(), dtype=torch.float32
    )
    charges = torch.tensor(
        [-0.3, 0.6, -0.5, -0.7, 0.1, 0.1, 0.1, 0.3, 0.3], dtype=torch.float32
    )
    centred = positions - positions.mean(dim=-2, keepdim=True)
    dipoles = 0.02 * torch.tanh(centred)
    charges = charges.expand(*positions.shape[:-1])
    return torch.cat((charges[..., None], dipoles), dim=-1) @ embedding.T


def test_batched_ddpcm_equals_each_member() -> None:
    continuum = _v5_continuum()
    members = _members(POSITIONS, 3, 0.05, seed=11)
    batch = torch.tensor(members, dtype=torch.float32, requires_grad=True)
    energies = continuum.energy_torch_batch(batch, _source(batch))
    gradient = _gradients(energies, batch)
    assert energies.shape == (len(members),)
    for index, geometry in enumerate(members):
        positions = torch.tensor(geometry, dtype=torch.float32, requires_grad=True)
        energy = continuum._state_torch(positions, _source(positions)).energy
        expected = torch.autograd.grad(energy, positions)[0]
        assert float(energies[index]) == pytest.approx(float(energy), rel=2e-5)
        scale = float(expected.abs().max())
        assert float((gradient[index] - expected).abs().max()) <= 2e-4 * scale


def test_batched_ddpcm_requires_the_batched_assembly_policy() -> None:
    water = route2_solvent_spec("water")
    continuum = TorchDDPCM(
        SYMBOLS,
        smd_coulomb_radii(SYMBOLS, solvent="water"),
        dielectric=water.descriptors.dielectric,
        dtype=torch.float32,
        device="cpu",
    )
    batch = torch.tensor(POSITIONS[None], dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="batched-fp32"):
        continuum.energy_torch_batch(batch, _source(batch))


def test_batched_ddpcm_rejects_mismatched_shapes() -> None:
    continuum = _v5_continuum()
    batch = torch.tensor(np.stack((POSITIONS, POSITIONS)), dtype=torch.float32)
    with pytest.raises(ValueError):
        continuum.energy_torch_batch(batch, _source(batch)[:1])
    with pytest.raises(ValueError):
        continuum.energy_torch_batch(batch[0], _source(batch[0]))


def test_batched_stability_estimate_equals_each_member() -> None:
    continuum = _v5_continuum()
    members = _members(POSITIONS, 3, 0.05, seed=4)
    batch = torch.tensor(members, dtype=torch.float32)
    geometry = continuum._geometry(batch)
    L = continuum._operators_batched(batch, geometry)[0]
    stacked = TorchDDPCM._assess_matrix_stability_estimated("L", L)
    assert len(stacked) == len(members)
    for index, (diagnostics, failures) in enumerate(stacked):
        single, single_failures = TorchDDPCM._assess_matrix_stability_estimated(
            "L", L[index]
        )
        assert failures == single_failures == ()
        assert diagnostics.assessment == single.assessment
        assert diagnostics.minimum_singular_value == pytest.approx(
            single.minimum_singular_value, rel=1e-4
        )
        assert diagnostics.maximum_singular_value == pytest.approx(
            single.maximum_singular_value, rel=1e-4
        )


# --- PES and calculator: real V5 ddPCM/CDS, smooth stand-in for MACE-POLAR ---

CPU_V5 = "pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v5"


class _SmoothModel:
    """Neutral smooth energy/source of the coordinates (not MACE-POLAR)."""

    device = "cpu"
    dtype = torch.float32

    def __init__(self, fail_batch: bool = False):
        self.fail_batch = fail_batch
        self.batch_calls = 0

    def configuration_sha256(self):
        return "a" * 64

    @staticmethod
    def _energy_source(positions):
        centred = positions - positions.mean(dim=-2, keepdim=True)
        charges = 0.2 * torch.tanh(centred[..., 0])
        charges = charges - charges.mean(dim=-1, keepdim=True)
        dipoles = 0.02 * torch.tanh(centred)[..., (1, 2, 0)]
        source = torch.cat((charges[..., None], dipoles), dim=-1)
        energy = 0.07 * centred.square().sum(dim=(-2, -1))
        return energy, source

    def energy_source_torch(self, atoms, positions):
        return self._energy_source(positions)

    def energy_source_torch_batch(self, atoms_list, positions):
        self.batch_calls += 1
        if self.fail_batch:
            raise RuntimeError("member gate failed")
        return self._energy_source(positions)


def _v5_test_pes(model=None):
    from maple.solvation.experimental.mace_polar_torch import (
        MACEPolarTorchPES,
        build_registered_torch_components,
    )

    continuum, cds = build_registered_torch_components(
        SYMBOLS, solvent="water", device="cpu", version="v5"
    )
    return MACEPolarTorchPES._for_testing(
        symbols=SYMBOLS,
        model=model or _SmoothModel(),
        continuum=continuum,
        solvent_term=cds,
        device="cpu",
        requested_profile=CPU_V5,
    )


def _atoms_members(count: int, seed: int):
    from ase import Atoms

    return [
        Atoms(SYMBOLS, positions=geometry, info={"charge": 0, "mult": 1})
        for geometry in _members(POSITIONS, count, 0.05, seed=seed, stretch=None)
    ]


def test_pes_batch_records_equal_single_records() -> None:
    pes = _v5_test_pes()
    members = _atoms_members(3, seed=8)
    records = pes.evaluate_forces_batch(members)
    assert len(records) == len(members)
    for atoms, record in zip(members, records):
        single = pes.evaluate_forces(atoms)
        assert record.geometry_sha256 == single.geometry_sha256
        assert record.model_input_sha256 == single.model_input_sha256
        assert record.configuration_sha256 == single.configuration_sha256
        assert record.energy_eV == pytest.approx(single.energy_eV, rel=1e-6, abs=1e-5)
        for name, value in single.component_energies_eV.items():
            assert record.component_energies_eV[name] == pytest.approx(
                value, rel=2e-5, abs=1e-5
            )
        scale = float(np.abs(single.forces_eV_per_A).max())
        assert np.abs(record.forces_eV_per_A - single.forces_eV_per_A).max() <= (
            2e-4 * scale
        )


class _RegisteredView:
    """Show a testing PES under the registered CPU V5 identity (calculator only)."""

    provider_id = "engineering-test-provider"
    device = "cpu"
    native_batch = True

    def __init__(self, pes):
        from maple.function.route2_smd_profiles import route2_smd_profile_spec

        self._pes = pes
        self.single_calls = 0
        self.scalar_contract_id = route2_smd_profile_spec(CPU_V5).scalar_contract_id

    def configuration_sha256(self):
        return "d" * 64

    def _view(self, record):
        from dataclasses import replace

        return replace(
            record,
            scalar_contract_id=self.scalar_contract_id,
            profile_id=CPU_V5,
            provider_id=self.provider_id,
            configuration_sha256=self.configuration_sha256(),
            evaluation_sha256="",
        )

    def evaluate_forces(self, atoms):
        self.single_calls += 1
        return self._view(self._pes.evaluate_forces(atoms))

    def evaluate_forces_batch(self, atoms_list):
        return [self._view(r) for r in self._pes.evaluate_forces_batch(atoms_list)]


def _calculator(members, model):
    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        PureMACEPolarTorchCalculator,
    )
    from maple.function.route2_smd_profiles import route2_smd_profile_spec

    return PureMACEPolarTorchCalculator._from_test_pes(
        atoms=members[0],
        solvent="water",
        device="cpu",
        profile_spec=route2_smd_profile_spec(CPU_V5),
        pes=_RegisteredView(_v5_test_pes(model)),
    )


def test_calculator_batch_matches_single_calculations_in_hartree() -> None:
    from maple.function.calculator._batch import calculate_batch

    members = _atoms_members(4, seed=9)
    model = _SmoothModel()
    calculator = _calculator(members, model)
    batch = calculate_batch(calculator, members, ["energy", "forces"])
    assert model.batch_calls == 1
    assert calculator.pes.single_calls == 0  # no silent per-member fallback
    for index, atoms in enumerate(members):
        calculator.calculate(atoms, ["energy", "forces"])
        energy = calculator.results["energy"]
        forces = calculator.results["forces"]
        assert batch["energy"][index] == pytest.approx(energy, rel=1e-6, abs=1e-6)
        scale = float(np.abs(forces).max())
        assert np.abs(batch["forces"][index] - forces).max() <= 2e-4 * scale


def test_calculator_batch_gate_failure_is_reported_per_member() -> None:
    from maple.function.calculator._batch import calculate_batch

    members = _atoms_members(3, seed=10)
    model = _SmoothModel(fail_batch=True)
    calculator = _calculator(members, model)
    # The batch is handed back and every member is evaluated on its own.
    with pytest.warns(RuntimeWarning, match="one by one"):
        batch = calculate_batch(calculator, members, ["energy", "forces"])
    assert model.batch_calls == 1
    assert calculator.pes.single_calls == len(members)
    for index, atoms in enumerate(members):
        calculator.calculate(atoms, ["energy", "forces"])
        assert batch["energy"][index] == calculator.results["energy"]
        assert np.array_equal(batch["forces"][index], calculator.results["forces"])


def test_batch_preflight_scales_with_members(monkeypatch) -> None:
    from maple.solvation.experimental import mace_polar_torch as pes_module

    continuum, _ = pes_module.build_registered_torch_components(
        SYMBOLS, solvent="water", device="cpu", version="v5"
    )
    first = continuum.estimate_resources(derivative_order=1)
    per_member = first.conservative_peak_bytes + 4 * 1024**2 * len(SYMBOLS)
    need = 3 * per_member + pes_module._MODEL_RUNTIME_RESERVE_BYTES
    monkeypatch.setattr(pes_module, "_available_host_memory_bytes", lambda: need - 1)
    with pytest.raises(MemoryError, match="first-order preflight"):
        pes_module._resource_preflight(
            continuum, "cpu", derivative_order=1,
            limit_bytes=pes_module._V5_MAX_DENSE_BYTES, members=3,
        )
    monkeypatch.setattr(pes_module, "_available_host_memory_bytes", lambda: need)
    record = pes_module._resource_preflight(
        continuum, "cpu", derivative_order=1,
        limit_bytes=pes_module._V5_MAX_DENSE_BYTES, members=3,
    )
    assert record["estimated_total_bytes"] == need
    assert record["batch_members"] == 3
    single = pes_module._resource_preflight(
        continuum, "cpu", derivative_order=1,
        limit_bytes=pes_module._V5_MAX_DENSE_BYTES,
    )
    assert "batch_members" not in single


# --- V5 numerical Hessian fallback --------------------------------------------


def test_hessian_record_binds_its_derivative_method() -> None:
    from maple.solvation.derivatives.analytic import (
        ANALYTIC_HESSIAN_DERIVATIVE_POLICY_SHA256,
        FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY_SHA256,
        AnalyticHessianEvaluation,
    )

    fields = dict(
        hessian_eV_per_A2=np.eye(3),
        forces_eV_per_A=np.zeros((1, 3)),
        energy_eV=-1.0,
        geometry_sha256="1" * 64,
        configuration_sha256="2" * 64,
        scalar_contract_id="engineering-test-scalar",
        device="cpu",
        component_energies_eV={"total": -1.0},
        diagnostics={},
    )
    analytic = AnalyticHessianEvaluation(**fields)
    numerical = AnalyticHessianEvaluation(
        **fields, derivative_method="central-difference-of-autograd-forces"
    )
    assert analytic.derivative_method == "torch-autograd"
    assert analytic.derivative_policy_sha256 == ANALYTIC_HESSIAN_DERIVATIVE_POLICY_SHA256
    assert (
        numerical.derivative_policy_sha256
        == FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY_SHA256
    )
    assert numerical.evaluation_sha256 != analytic.evaluation_sha256
    with pytest.raises(ValueError, match="derivative_method"):
        AnalyticHessianEvaluation(**fields, derivative_method="guess")


def _small_step(monkeypatch) -> None:
    """These smooth-model geometries lie near ddPCM f=1 kinks (chi/max(1,f));
    a 0.001 A step keeps most stencils on one branch."""
    from maple.solvation.experimental import mace_polar_torch as pes_module

    monkeypatch.setattr(pes_module, "_FD_HESSIAN_STEP_ANGSTROM", 0.001)


def _expect_force_difference(evaluation, central, analytic) -> None:
    from maple.solvation.experimental.mace_polar_torch import (
        _FD_HESSIAN_STEP_ANGSTROM,
    )

    assert evaluation.derivative_method == "central-difference-of-autograd-forces"
    assert evaluation.diagnostics["coordinate_finite_differences"] is True
    assert (
        evaluation.diagnostics["finite_difference_step_angstrom"]
        == _FD_HESSIAN_STEP_ANGSTROM
    )
    assert evaluation.diagnostics["force_evaluation_count"] == 2 * 3 * len(SYMBOLS)
    assert evaluation.energy_eV == central.energy_eV
    assert np.array_equal(evaluation.forces_eV_per_A, central.forces_eV_per_A)
    # Columns whose stencil crosses the ddPCM f=1 kink are flagged, not exact.
    kinks = set(evaluation.diagnostics["normalizer_kink_columns"])
    clean = [column for column in range(3 * len(SYMBOLS)) if column not in kinks]
    assert clean
    scale = float(np.abs(analytic.hessian_eV_per_A2).max())
    difference = np.abs(evaluation.hessian_eV_per_A2 - analytic.hessian_eV_per_A2)
    assert float(difference[:, clean].max()) <= 2e-2 * scale


def test_v5_hessian_falls_back_to_force_differences_when_preflight_fails(
    monkeypatch,
) -> None:
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=12)[0]
    analytic = pes.evaluate_hessian(atoms)
    assert analytic.derivative_method == "torch-autograd"

    def no_memory(self, atoms):
        raise MemoryError("Torch second-order preflight requires 9 bytes")

    monkeypatch.setattr(MACEPolarTorchPES, "_analytic_hessian", no_memory)
    _small_step(monkeypatch)
    evaluation = pes.evaluate_hessian(atoms)
    _expect_force_difference(evaluation, pes.evaluate_forces(atoms), analytic)
    assert "second-order preflight" in evaluation.diagnostics[
        "analytic_hessian_unavailable"
    ]


def test_v5_hessian_falls_back_after_out_of_memory_and_halves_batches(
    monkeypatch,
) -> None:
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=13)[0]
    analytic = pes.evaluate_hessian(atoms)

    def out_of_memory(self, atoms, copies, count, start, stop):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    original_batch = MACEPolarTorchPES.evaluate_forces_batch

    def bounded_batch(self, atoms_list):
        if len(atoms_list) > 8:
            raise MemoryError("Torch first-order preflight (simulated)")
        return original_batch(self, atoms_list)

    monkeypatch.setattr(MACEPolarTorchPES, "_rows_from_copies", out_of_memory)
    monkeypatch.setattr(MACEPolarTorchPES, "evaluate_forces_batch", bounded_batch)
    _small_step(monkeypatch)
    evaluation = pes.evaluate_hessian(atoms)
    assert evaluation.diagnostics["force_batch_width"] == 8
    assert "OutOfMemoryError" in evaluation.diagnostics["analytic_hessian_unavailable"]
    _expect_force_difference(evaluation, pes.evaluate_forces(atoms), analytic)


def test_v4_hessian_keeps_failing_closed_on_memory(monkeypatch) -> None:
    from maple.solvation.experimental.mace_polar_torch import (
        MACEPolarTorchPES,
        build_registered_torch_components,
    )

    continuum, cds = build_registered_torch_components(
        SYMBOLS, solvent="water", device="cpu", version="v4"
    )
    pes = MACEPolarTorchPES._for_testing(
        symbols=SYMBOLS,
        model=_SmoothModel(),
        continuum=continuum,
        solvent_term=cds,
        device="cpu",
        requested_profile="pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4",
    )

    def no_memory(self, atoms):
        raise MemoryError("no memory")

    monkeypatch.setattr(MACEPolarTorchPES, "_analytic_hessian", no_memory)
    with pytest.raises(MemoryError):
        pes.evaluate_hessian(_atoms_members(1, seed=14)[0])


def test_force_difference_summary_states_the_method(monkeypatch) -> None:
    from maple.solvation.derivatives.molecular_modes import (
        hessian_numerical_diagnostics,
        hessian_numerical_summary,
    )
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    def no_memory(self, atoms):
        raise MemoryError("no memory")

    monkeypatch.setattr(MACEPolarTorchPES, "_analytic_hessian", no_memory)
    evaluation = _v5_test_pes().evaluate_hessian(_atoms_members(1, seed=15)[0])
    record = hessian_numerical_diagnostics(evaluation)
    assert record["derivative_method"] == "central-difference-of-autograd-forces"
    assert record["finite_difference_step_angstrom"] == 0.005  # production step
    assert "central differences of analytic forces" in hessian_numerical_summary(
        evaluation
    )


def test_v5_hvp_falls_back_to_force_differences(monkeypatch) -> None:
    from maple.solvation.derivatives.analytic import (
        FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY,
        FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY_SHA256,
    )
    from maple.solvation.experimental import mace_polar_torch as pes_module

    assert (
        FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY["step_angstrom"]
        == pes_module._FD_HESSIAN_STEP_ANGSTROM
    )
    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=16)[0]
    direction = np.random.default_rng(2).standard_normal((len(SYMBOLS), 3))
    analytic = pes.evaluate_hvp(atoms, direction)
    assert analytic.derivative_method == "torch-autograd"

    def no_memory(self, atoms, direction, *, include_central_force):
        raise MemoryError("Torch second-order preflight (simulated)")

    monkeypatch.setattr(
        pes_module.MACEPolarTorchPES, "_evaluate_hvp_tensors", no_memory
    )
    numerical = pes.evaluate_hvp(atoms, direction)
    assert numerical.derivative_method == "central-difference-of-autograd-forces"
    assert (
        numerical.derivative_policy_sha256
        == FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY_SHA256
    )
    assert np.array_equal(numerical.direction, analytic.direction)
    assert numerical.force_evaluation.energy_eV == pytest.approx(
        analytic.force_evaluation.energy_eV, rel=1e-6
    )
    scale = float(np.abs(analytic.hvp_eV_per_A2).max())
    assert np.abs(numerical.hvp_eV_per_A2 - analytic.hvp_eV_per_A2).max() <= (
        1e-2 * scale
    )
    zero = pes.evaluate_hvp(atoms, np.zeros_like(direction))
    assert not np.any(zero.hvp_eV_per_A2)


@pytest.mark.parametrize("entrypoint", ["evaluate_hvp", "hessian_vector_product"])
def test_hvp_force_fallback_rejects_normalizer_branch_crossing(
    monkeypatch, entrypoint
) -> None:
    """A cross-kink force difference is not local curvature."""
    from maple.solvation.experimental import mace_polar_torch as pes_module

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=16)[0]
    direction = np.random.default_rng(3).standard_normal((len(SYMBOLS), 3))

    def no_memory(self, atoms, direction, *, include_central_force):
        raise MemoryError("Torch second-order preflight (simulated)")

    monkeypatch.setattr(
        pes_module.MACEPolarTorchPES, "_evaluate_hvp_tensors", no_memory
    )
    monkeypatch.setattr(
        pes_module.MACEPolarTorchPES,
        "_kink_columns",
        lambda self, atoms, displaced: [0],
    )

    with pytest.raises(RuntimeError, match="crosses a ddPCM normalizer branch"):
        getattr(pes, entrypoint)(atoms, direction)


def _force_fallback(monkeypatch) -> None:
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    def no_memory(self, atoms):
        raise MemoryError("Torch second-order preflight (simulated)")

    monkeypatch.setattr(MACEPolarTorchPES, "_analytic_hessian", no_memory)


def test_force_difference_hessian_ignores_ase_constraints(monkeypatch) -> None:
    from ase.constraints import FixAtoms

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=17)[0]
    _small_step(monkeypatch)
    _force_fallback(monkeypatch)
    with pytest.warns(RuntimeWarning, match="central differences"):
        free = pes.evaluate_hessian(atoms)
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.warns(RuntimeWarning, match="central differences"):
        fixed = pes.evaluate_hessian(atoms)
    assert np.array_equal(fixed.hessian_eV_per_A2, free.hessian_eV_per_A2)
    assert np.abs(fixed.hessian_eV_per_A2[:, :3]).max() > 1e-2


def test_out_of_memory_inside_the_batched_solve_halves_the_batch(monkeypatch) -> None:
    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=18)[0]
    solve = torch.linalg.solve

    def bounded_solve(A, B, *args, **kwargs):
        if A.ndim == 3 and A.shape[0] > 8:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return solve(A, B, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "solve", bounded_solve)
    _small_step(monkeypatch)
    _force_fallback(monkeypatch)
    with pytest.warns(RuntimeWarning, match="central differences"):
        evaluation = pes.evaluate_hessian(atoms)
    assert evaluation.diagnostics["force_batch_width"] == 8


def test_columns_crossing_the_normalizer_kink_are_recorded(monkeypatch) -> None:
    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=19)[0]
    analytic = pes.evaluate_hessian(atoms).hessian_eV_per_A2
    _force_fallback(monkeypatch)  # production step 0.005 A
    with pytest.warns(RuntimeWarning, match="kink"):
        evaluation = pes.evaluate_hessian(atoms)
    kinks = evaluation.diagnostics["normalizer_kink_columns"]
    assert evaluation.diagnostics["normalizer_kink_column_count"] == len(kinks)
    error = np.abs(evaluation.hessian_eV_per_A2 - analytic).max(axis=0)
    bad = set(np.flatnonzero(error > 2e-2 * np.abs(analytic).max()).tolist())
    assert bad <= set(kinks)


@pytest.mark.skipif(
    __import__("os").environ.get("MAPLE_ROUTE2_REAL_MACEPOL") != "1",
    reason="set MAPLE_ROUTE2_REAL_MACEPOL=1 in the pinned real-checkpoint job",
)
def test_real_mace_polar_batch_equals_single_evaluations() -> None:
    from maple.solvation.experimental.mace_polar_torch import (
        build_smd_mace_polar_torch_pes,
        torch_profile_name,
    )

    pes = build_smd_mace_polar_torch_pes(
        SYMBOLS,
        solvent="water",
        device="cpu",
        profile=torch_profile_name("cpu", "v5"),
    )
    members = _atoms_members(3, seed=20)
    for atoms, record in zip(members, pes.evaluate_forces_batch(members)):
        single = pes.evaluate_forces(atoms)
        # One FP32 ulp of the ~2 keV vacuum energy; forces at FP32 noise.
        assert record.energy_eV == pytest.approx(single.energy_eV, abs=2e-3)
        assert np.abs(record.forces_eV_per_A - single.forces_eV_per_A).max() < 5e-3


@pytest.mark.parametrize("copies", [1, 2, 5, 32])
def test_v5_copy_batched_hessian_rows_equal_sequential_rows(monkeypatch, copies) -> None:
    """Rows from K disjoint copies equal one-row-per-pass rows (block-diagonal)."""
    from maple.solvation.experimental import mace_polar_torch as module

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=21)[0]
    with pes._execution_context():
        positions = pes._positions(atoms, requires_grad=True)
        total, _, _ = pes._energy_components(atoms, positions)
        gradient = torch.autograd.grad(total, positions, create_graph=True)[0]
        sequential = pes._hessian_rows(gradient.reshape(-1), positions)
    monkeypatch.setattr(module, "_HESSIAN_COPY_BATCH_MAX", copies)
    evaluation = pes.evaluate_hessian(atoms)
    hessian = torch.as_tensor(evaluation.hessian_eV_per_A2, dtype=sequential.dtype)
    # FP32 summation order of batched vs single kernels only: 10x tighter than
    # the V5 Hessian precision budget (1000 eps max|H|); a cross-copy leak would
    # be O(max|H|).
    scale = float(sequential.abs().max())
    tolerance = 100 * torch.finfo(torch.float32).eps * scale
    torch.testing.assert_close(hessian, sequential.detach(), rtol=0, atol=tolerance)
    assert evaluation.diagnostics["hessian_row_batch"] == min(copies, 3 * len(atoms))
    assert evaluation.derivative_method == "torch-autograd"


def test_v5_copy_batch_halves_on_out_of_memory_and_keeps_rows(monkeypatch) -> None:
    from maple.solvation.experimental import mace_polar_torch as module
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=22)[0]
    reference = pes.evaluate_hessian(atoms).hessian_eV_per_A2
    original = MACEPolarTorchPES._rows_from_copies
    attempts = []

    def bounded(self, members_atoms, copies, count, start, stop):
        attempts.append(copies)
        if copies > 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return original(self, members_atoms, copies, count, start, stop)

    monkeypatch.setattr(module, "_HESSIAN_COPY_BATCH_MAX", 16)
    monkeypatch.setattr(MACEPolarTorchPES, "_rows_from_copies", bounded)
    evaluation = pes.evaluate_hessian(atoms)
    assert attempts == [16, 8, 4]
    assert evaluation.diagnostics["hessian_row_batch"] == 4
    scale = float(np.abs(reference).max())
    np.testing.assert_allclose(
        evaluation.hessian_eV_per_A2, reference, rtol=0,
        atol=100 * np.finfo(np.float32).eps * scale,
    )


def test_v5_copy_batch_never_retries_non_memory_errors(monkeypatch) -> None:
    from maple.solvation.experimental.mace_polar_torch import MACEPolarTorchPES

    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=23)[0]
    calls = []

    def broken(self, members_atoms, copies, count, start, stop):
        calls.append(copies)
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(MACEPolarTorchPES, "_rows_from_copies", broken)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        pes.evaluate_hessian(atoms)
    assert len(calls) == 1


def test_energy_only_inference_does_not_poison_later_force_graph():
    from maple.solvation.experimental.mace_polar_torch import _cached_source_embedding

    _cached_source_embedding.cache_clear()
    pes = _v5_test_pes()
    atoms = _atoms_members(1, seed=17)[0]
    try:
        with torch.inference_mode():
            energy = pes.get_potential_energy(atoms)
        record = pes.evaluate_forces(atoms)
        assert record.energy_eV == pytest.approx(energy, abs=1e-6)
    finally:
        _cached_source_embedding.cache_clear()
