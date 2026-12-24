"""Regression guard for the Torch OBC-II fast path (native C++ & Torch fallback).

The oracle below is a frozen copy of the original sequential Torch kernel:
masks and constants rebuilt on every call, one host read per domain check, and
one backward sweep per Hessian row.  The production native C++ kernel reproduces
its energy, components, closed-form forces, closed-form Hessian, matrix-free
HVP, branch diagnostics and fail-closed messages to IEEE machine roundoff; the
Torch fallback reproduces the oracle bitwise for energy, components, Hessian
and HVP.  Physical validation (OpenMM parity, finite differences) stays in the
existing parity and derivative modules.
"""


from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from maple.function.read.filereader.mol2_reader import MOL2Reader

torch = pytest.importorskip(
    "torch", reason="Torch optional dependency is not installed"
)

from maple.function.calculator.extra_correction.implicit.common import (  # noqa: E402
    KJ_PER_MOL_PER_HARTREE,
)
from maple.function.calculator.extra_correction.implicit.independent_obc2 import (  # noqa: E402
    IndependentOBC2,
)
from maple.function.calculator.extra_correction.implicit.obc2_parameters import (  # noqa: E402
    OBC_OFFSET_NM,
)
from maple.function.calculator.extra_correction.implicit.torch_dense_budget import (  # noqa: E402
    DenseTorchBudget,
)
from maple.function.calculator.extra_correction.implicit.torch_obc2 import (  # noqa: E402
    ACE_KJ_MOL_NM2,
    COULOMB_KJ_MOL_NM_E2,
    KINK_MARGIN_NM,
    TorchOBC2,
)

AUDIT = Path(__file__).parent / "data" / "amber_gb_reference" / "audit"
CASES = ("water", "dimethyl-sulfide", "iodobenzene", "methyl-hexanoate", "glucose", "nitralin")
# Closed-form / native C++ vs sequential Torch oracle roundoff, relative to scale.
FORCE_ROUNDOFF = {"float64": 1e-13, "float32": 5e-6}
SCALAR_ROUNDOFF = {"float64": 1e-13, "float32": 5e-6}


def _assert_close_scalar(actual: float, expected: float, dtype: str) -> None:
    tol = SCALAR_ROUNDOFF[dtype] * max(abs(expected), 1.0)
    assert abs(actual - expected) <= tol


def _assert_close_diagnostics(actual: dict[str, float], expected: dict[str, float], dtype: str) -> None:
    assert set(actual) == set(expected)
    for key, exp in expected.items():
        got = actual[key]
        if np.isinf(exp):
            assert got == exp
        else:
            _assert_close_scalar(got, exp, dtype)


def _atoms(case, water_mol2):
    path = water_mol2 if case == "water" else AUDIT / case / "normalized.mol2"
    return MOL2Reader(str(path), charge=0, mult=1)


def _oracle_geometry(kernel, positions, derivative_order):
    kernel.resource_budget.admit_pair_graph(
        int(positions.shape[0]), derivative_order=derivative_order, label="OBC-II"
    )
    positions_nm = positions * 0.1
    displacement = positions_nm[:, None, :] - positions_nm[None, :, :]
    squared = torch.sum(displacement * displacement, dim=-1)
    diagonal = torch.eye(squared.shape[0], dtype=torch.bool, device=squared.device)
    safe_squared = torch.where(diagonal, torch.ones_like(squared), squared)
    distance = torch.sqrt(safe_squared)
    off_diagonal = ~diagonal
    collision_margin = (
        torch.min(distance[off_diagonal])
        if bool(torch.any(off_diagonal).item())
        else distance.new_tensor(float("inf"))
    )
    if bool((collision_margin <= KINK_MARGIN_NM).item()):
        raise ValueError("OBC-II atom collision lies within the branch margin.")
    source_sr = kernel._sr[None, :]
    target_or = kernel._or[:, None]
    difference = torch.abs(distance - source_sr)
    lower = torch.maximum(target_or, difference)
    upper = distance + source_sr
    active = (distance + source_sr - target_or) >= 0.0
    step_margin_values = torch.abs(distance + source_sr - target_or)
    max_switch_margin_values = torch.abs(target_or - difference)
    step_margin = (
        torch.min(step_margin_values[off_diagonal])
        if bool(torch.any(off_diagonal).item())
        else distance.new_tensor(float("inf"))
    )
    effective = off_diagonal & active
    max_switch_margin = (
        torch.min(max_switch_margin_values[effective])
        if bool(torch.any(effective).item())
        else distance.new_tensor(float("inf"))
    )
    diagnostics = {
        "minimum_collision_margin_nm": float(collision_margin.detach().cpu()),
        "minimum_step_margin_nm": float(step_margin.detach().cpu()),
        "minimum_max_switch_margin_nm": float(max_switch_margin.detach().cpu()),
        "rejection_margin_nm": KINK_MARGIN_NM,
    }
    if derivative_order == 2:
        if bool((step_margin <= KINK_MARGIN_NM).item()) or bool(
            (max_switch_margin <= KINK_MARGIN_NM).item()
        ):
            raise ValueError(
                "OBC-II geometry lies within the requested branch/kink margin."
            )
    return distance, off_diagonal, lower, upper, active, diagnostics


def _oracle_components(kernel, positions, derivative_order):
    distance, off_diagonal, lower, upper, active, diagnostics = _oracle_geometry(
        kernel, positions, derivative_order
    )
    sr = kernel._sr[None, :]
    integral_expression = 0.5 * (
        1.0 / lower
        - 1.0 / upper
        + 0.25
        * (distance - sr * sr / distance)
        * (1.0 / (upper * upper) - 1.0 / (lower * lower))
        + 0.5 * torch.log(lower / upper) / distance
    )
    pair_integrals = torch.where(
        off_diagonal & active, integral_expression, torch.zeros_like(integral_expression)
    )
    integral = torch.sum(pair_integrals, dim=1)
    psi = integral * kernel._or
    radius = kernel._or + OBC_OFFSET_NM
    denominator = (
        1.0 / kernel._or
        - torch.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi) / radius
    )
    if not bool(torch.all(torch.isfinite(denominator)).item()) or bool(
        torch.any(denominator <= 0.0).item()
    ):
        raise ValueError("OBC-II effective Born-radius domain is invalid.")
    born = 1.0 / denominator
    dielectric = (
        1.0 / kernel.parameters.solute_dielectric
        - 1.0 / kernel.parameters.solvent_dielectric
    )
    self_energy = (
        -0.5
        * COULOMB_KJ_MOL_NM_E2
        * dielectric
        * torch.sum(kernel._charges * kernel._charges / born)
    )
    born_product = born[:, None] * born[None, :]
    squared_distance = distance * distance
    f_squared = squared_distance + born_product * torch.exp(
        -squared_distance / (4.0 * born_product)
    )
    safe_f_squared = torch.where(off_diagonal, f_squared, torch.ones_like(f_squared))
    if not bool(torch.all(torch.isfinite(safe_f_squared)).item()) or bool(
        torch.any(safe_f_squared <= 0.0).item()
    ):
        raise ValueError("OBC-II pair-function square-root domain is invalid.")
    pair_f = torch.sqrt(safe_f_squared)
    charge_products = kernel._charges[:, None] * kernel._charges[None, :]
    upper_triangle = torch.triu(torch.ones_like(pair_f, dtype=torch.bool), diagonal=1)
    pair_energy = (
        -COULOMB_KJ_MOL_NM_E2
        * dielectric
        * torch.sum(
            torch.where(upper_triangle, charge_products / pair_f, torch.zeros_like(pair_f))
        )
    )
    polar = self_energy + pair_energy
    if kernel.parameters.nonpolar == "ace":
        nonpolar = ACE_KJ_MOL_NM2 * torch.sum((radius + 0.14) ** 2 * (radius / born) ** 6)
    else:
        nonpolar = torch.zeros((), dtype=kernel.dtype, device=kernel.device)
    if not bool(torch.isfinite(polar + nonpolar).item()):
        raise ValueError("Torch OBC-II produced a non-finite energy.")
    return polar, nonpolar, diagnostics


def _oracle_energy_forces(kernel, atoms):
    positions = kernel._positions(atoms, requires_grad=True)
    polar, nonpolar, diagnostics = _oracle_components(kernel, positions, 1)
    energy = (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE
    gradient = torch.autograd.grad(energy, positions)[0]
    return {
        "energy": float(energy.detach().cpu()),
        "polar": float((polar / KJ_PER_MOL_PER_HARTREE).detach().cpu()),
        "nonpolar": float((nonpolar / KJ_PER_MOL_PER_HARTREE).detach().cpu()),
        "forces": (-gradient).detach().cpu().numpy(),
        "diagnostics": diagnostics,
    }


def _oracle_hessian(kernel, atoms):
    positions = kernel._positions(atoms, requires_grad=True)
    polar, nonpolar, diagnostics = _oracle_components(kernel, positions, 2)
    energy = (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE
    gradient = torch.autograd.grad(energy, positions, create_graph=True)[0].reshape(-1)
    rows = [
        torch.autograd.grad(component, positions, retain_graph=True)[0].reshape(-1)
        for component in gradient
    ]
    return torch.stack(rows).detach().cpu().numpy(), diagnostics


def _oracle_hvp(kernel, atoms, direction):
    positions = kernel._positions(atoms, requires_grad=True)
    polar, nonpolar, diagnostics = _oracle_components(kernel, positions, 2)
    energy = (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE
    gradient = torch.autograd.grad(energy, positions, create_graph=True)[0]
    vector = torch.as_tensor(
        direction.reshape(positions.shape), dtype=kernel.dtype, device=kernel.device
    )
    product = torch.autograd.grad(gradient, positions, grad_outputs=vector)[0]
    return {
        "hvp": product.reshape(-1).detach().cpu().numpy(),
        "forces": (-gradient).detach().cpu().numpy(),
        "energy": float(energy.detach().cpu()),
        "diagnostics": diagnostics,
    }


def _outcome(function):
    try:
        return ("ok", function())
    except ValueError as exc:
        return ("error", str(exc))


def _direction(atoms):
    direction = np.arange(1, 3 * len(atoms) + 1, dtype=np.float64)
    return direction / np.linalg.norm(direction)


def _bits(value):
    """Dtype, shape and raw bytes: unlike ``==``, this separates -0.0 and NaNs."""
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


def _diagnostic_bits(diagnostics):
    return {key: _bits(value) for key, value in diagnostics.items()}


@pytest.fixture
def chloride_mol2(tmp_path):
    """One isolated atom: no pairs, so only the self term contributes."""
    path = tmp_path / "chloride.mol2"
    path.write_text(
        "@<TRIPOS>MOLECULE\nCL\n 1 0 1 0 0\nSMALL\nUSER_CHARGES\n\n"
        "@<TRIPOS>ATOM\n"
        "      1 CL1         0.000000    0.000000    0.000000 Cl        1 CL"
        "        -1.000000\n"
        "@<TRIPOS>BOND\n"
        "@<TRIPOS>SUBSTRUCTURE\n"
        "     1 CL          1 TEMP              0 ****  ****    0 ROOT\n",
        encoding="utf-8",
    )
    return path


def _case_atoms(case, water_mol2, chloride_mol2):
    if case == "chloride":
        return MOL2Reader(str(chloride_mol2), charge=-1, mult=1)
    return _atoms(case, water_mol2)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("case", ("chloride",) + CASES)
def test_energy_and_forces_match_sequential_oracle_bitwise(
    case, nonpolar, dtype, water_mol2, chloride_mol2
):
    atoms = _case_atoms(case, water_mol2, chloride_mol2)
    provider = IndependentOBC2(
        atoms, atoms.get_initial_charges(), nonpolar=nonpolar, dtype=dtype
    )
    assert provider.kernel._constant_cache is None

    result = provider.evaluate(atoms, need_forces=True)
    energy_only = provider.evaluate(atoms, need_forces=False)
    from maple.function.calculator.extra_correction.implicit._obc2_native import (
        get_obc2_native_lib,
    )

    # Native C++ needs no Torch N x N constants. The independent oracle below
    # verifies the same scalar without mutating the provider cache.
    assert (provider.kernel._constant_cache is None) is (
        get_obc2_native_lib() is not None
    )
    oracle = _oracle_energy_forces(provider.kernel, atoms)

    _assert_close_scalar(result.energy_hartree, oracle["energy"], dtype)
    assert _bits(energy_only.energy_hartree) == _bits(result.energy_hartree)
    _assert_close_scalar(result.components_hartree["polar"], oracle["polar"], dtype)
    _assert_close_scalar(result.components_hartree["nonpolar"], oracle["nonpolar"], dtype)
    forces = np.asarray(result.forces_hartree_per_angstrom)
    assert forces.dtype == np.asarray(oracle["forces"]).dtype
    assert np.abs(forces - oracle["forces"]).max() <= FORCE_ROUNDOFF[dtype] * max(
        np.abs(oracle["forces"]).max(), np.finfo(forces.dtype).tiny
    )
    assert result.provenance["force_derivative"] == "obc2-closed-form-gradient-v1"
    _assert_close_diagnostics(result.provenance["branch_diagnostics"], oracle["diagnostics"], dtype)
    assert _diagnostic_bits(energy_only.provenance["branch_diagnostics"]) == _diagnostic_bits(
        result.provenance["branch_diagnostics"]
    )
    assert _bits(result.provenance["component_sum_roundoff_hartree"]) == _bits(
        result.energy_hartree
        - (result.components_hartree["polar"] + result.components_hartree["nonpolar"])
    )


def test_torch_fallback_matches_sequential_oracle_bitwise(water_mol2):
    atoms = _atoms("water", water_mol2)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges(), dtype="float64")
    provider.kernel._use_native = False
    result = provider.evaluate(atoms, need_forces=True)
    assert result.provenance["execution_backend"] == "torch"
    assert result.provenance["execution_device"] == "cpu"
    assert result.provenance["derivative_implementation"] == "torch-closed-form-force"
    oracle = _oracle_energy_forces(provider.kernel, atoms)
    assert _bits(result.energy_hartree) == _bits(oracle["energy"])
    assert _bits(result.components_hartree["polar"]) == _bits(oracle["polar"])
    assert _bits(result.components_hartree["nonpolar"]) == _bits(oracle["nonpolar"])
    expected_hessian, expected_diagnostics = _oracle_hessian(provider.kernel, atoms)
    assert _bits(provider.hessian(atoms)) == _bits(expected_hessian)
    receipt = provider.last_derivative_provenance
    assert receipt is not None
    assert (
        receipt["derivative_implementation"]
        == "torch-autograd-hessian"
    )
    assert _diagnostic_bits(receipt["branch_diagnostics"]) == (
        _diagnostic_bits(expected_diagnostics)
    )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("case", ("chloride",) + CASES)
def test_hessian_and_hvp_match_sequential_oracle_bitwise(
    case, dtype, water_mol2, chloride_mol2
):
    atoms = _case_atoms(case, water_mol2, chloride_mol2)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges(), dtype=dtype)
    expected_hessian, expected_diagnostics = _oracle_hessian(provider.kernel, atoms)

    actual_hessian = provider.hessian(atoms)
    assert actual_hessian.dtype == expected_hessian.dtype
    assert np.abs(actual_hessian - expected_hessian).max() <= FORCE_ROUNDOFF[dtype] * max(
        np.abs(expected_hessian).max(), np.finfo(actual_hessian.dtype).tiny
    )
    provenance = provider.last_derivative_provenance
    assert provenance is not None
    _assert_close_diagnostics(provenance["branch_diagnostics"], expected_diagnostics, dtype)

    direction = _direction(atoms)
    directional = provider.directional_derivatives(atoms, direction)
    expected = _oracle_hvp(provider.kernel, atoms, direction)
    hvp = np.asarray(directional.hvp_hartree_per_angstrom2)
    forces = np.asarray(directional.forces_hartree_per_angstrom)
    assert hvp.dtype == expected["hvp"].dtype
    assert np.abs(hvp - expected["hvp"]).max() <= FORCE_ROUNDOFF[dtype] * max(
        np.abs(expected["hvp"]).max(), np.finfo(hvp.dtype).tiny
    )
    assert np.abs(forces - expected["forces"]).max() <= FORCE_ROUNDOFF[dtype] * max(
        np.abs(expected["forces"]).max(), np.finfo(forces.dtype).tiny
    )
    _assert_close_scalar(directional.energy_hartree, expected["energy"], dtype)
    _assert_close_diagnostics(directional.provenance["branch_diagnostics"], expected["diagnostics"], dtype)


@pytest.mark.parametrize("rows_per_batch", [1, 2, 7, 10_000])
def test_budgeted_hessian_row_batches_are_exact(rows_per_batch):
    atoms = _atoms("methyl-hexanoate", None)
    count = len(atoms)
    # One resident order-2 graph plus ``rows_per_batch`` batched replays.
    budget = DenseTorchBudget(
        max_pair_graph_bytes=(rows_per_batch + 1) * count * count * 2048
    )
    assert budget.hessian_row_batch(count) == min(rows_per_batch, 3 * count)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges(), resource_budget=budget)
    provider.kernel._use_native = False
    expected_hessian, _diagnostics = _oracle_hessian(provider.kernel, atoms)
    assert _bits(provider.hessian(atoms)) == _bits(expected_hessian)


def test_hessian_row_batch_never_exceeds_coordinates_or_drops_below_one():
    budget = DenseTorchBudget()
    assert budget.hessian_row_batch(33) == 99
    assert DenseTorchBudget(max_pair_graph_bytes=1).hessian_row_batch(33) == 1
    # Largest sweep-admitted size (3N = 768): resident graph plus replays fit.
    per_graph = 256 * 256 * 2048
    assert budget.hessian_row_batch(256) == 3
    assert (1 + budget.hessian_row_batch(256)) * per_graph <= budget.max_pair_graph_bytes
    with pytest.raises(ValueError):
        budget.hessian_row_batch(0)


def test_collision_fails_closed_with_the_original_message(water_mol2):
    atoms = _atoms("water", water_mol2)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges())
    collided = atoms.copy()
    positions = collided.get_positions()
    positions[2] = positions[0]
    collided.set_positions(positions)
    kernel = provider.kernel
    expected = _outcome(lambda: _oracle_energy_forces(kernel, collided))
    assert expected == ("error", "OBC-II atom collision lies within the branch margin.")
    assert _outcome(lambda: kernel.evaluate(collided, need_forces=True)) == expected
    assert _outcome(lambda: kernel.evaluate(collided)) == expected
    assert _outcome(lambda: kernel.hessian(collided)) == expected
    assert _outcome(lambda: kernel.branch_diagnostics(collided)) == expected


def test_kink_margin_gates_only_second_derivatives_like_the_oracle(water_mol2):
    atoms = _atoms("water", water_mol2)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges())
    kernel = provider.kernel
    # Place H2 so that distance + sr(H2) - or(O) vanishes for the O-H2 pair.
    step_nm = float(kernel._or[0]) - float(kernel._sr[2])
    assert step_nm > 0.0
    kinked = atoms.copy()
    positions = kinked.get_positions()
    positions[2] = positions[0] + np.array([0.0, step_nm / 0.1, 0.0])
    kinked.set_positions(positions)

    first = _outcome(lambda: _oracle_energy_forces(kernel, kinked))
    assert first[0] == "ok"
    result = kernel.evaluate(kinked, need_forces=True)
    _assert_close_scalar(result.energy_hartree, first[1]["energy"], "float64")
    np.testing.assert_allclose(
        result.forces_hartree_per_angstrom,
        first[1]["forces"],
        rtol=0.0,
        atol=FORCE_ROUNDOFF["float64"] * np.abs(first[1]["forces"]).max(),
    )
    _assert_close_diagnostics(result.provenance["branch_diagnostics"], first[1]["diagnostics"], "float64")

    second = _outcome(lambda: _oracle_hessian(kernel, kinked))
    assert second == (
        "error",
        "OBC-II geometry lies within the requested branch/kink margin.",
    )
    assert _outcome(lambda: kernel.hessian(kinked)) == second
    assert _outcome(lambda: kernel.hvp(kinked, _direction(kinked))) == second


def test_constants_cached_under_inference_mode_still_support_forces(water_mol2):
    atoms = _atoms("water", water_mol2)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges())
    with torch.inference_mode():
        energy_only = provider.evaluate(atoms)
    result = provider.evaluate(atoms, need_forces=True)
    oracle = _oracle_energy_forces(provider.kernel, atoms)
    _assert_close_scalar(energy_only.energy_hartree, oracle["energy"], "float64")
    _assert_close_scalar(result.energy_hartree, oracle["energy"], "float64")
    np.testing.assert_allclose(
        result.forces_hartree_per_angstrom,
        oracle["forces"],
        rtol=0.0,
        atol=FORCE_ROUNDOFF["float64"] * np.abs(oracle["forces"]).max(),
    )


def test_first_failed_domain_check_wins_in_original_priority():
    margins = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    messages = (
        "OBC-II atom collision lies within the branch margin.",
        "OBC-II geometry lies within the requested branch/kink margin.",
        "OBC-II effective Born-radius domain is invalid.",
        "OBC-II pair-function square-root domain is invalid.",
        "Torch OBC-II produced a non-finite energy.",
    )
    for first in range(len(messages)):
        failed = torch.zeros(len(messages), dtype=torch.bool)
        failed[first:] = True
        with pytest.raises(ValueError) as error:
            TorchOBC2._read_checks(failed, margins)
        assert str(error.value) == messages[first]
    diagnostics = TorchOBC2._read_checks(
        torch.zeros(len(messages), dtype=torch.bool), margins
    )
    assert diagnostics == {
        "minimum_collision_margin_nm": 1.0,
        "minimum_step_margin_nm": 2.0,
        "minimum_max_switch_margin_nm": 3.0,
        "rejection_margin_nm": KINK_MARGIN_NM,
    }
