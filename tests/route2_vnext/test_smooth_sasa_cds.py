"""Smooth Lebedev accessible surface and the V5 SMD-CDS component."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from maple.solvation.nonpolar import legacy_smd_cds as legacy
from maple.solvation.nonpolar.smooth_smd_cds import (
    SmoothSMDCDSConfig,
    TorchSmoothSMDCDS,
    cutoff_switch,
    smooth_atomic_tensions,
)
from maple.solvation.surfaces.smooth_sasa import (
    SmoothSASAConfig,
    quintic_step,
    smooth_sasa_areas_torch,
)
from maple.solvation.surfaces.lebedev import ordered_lebedev_grid

# Neutral development-style geometries (Angstrom): acetamide, glycine and a
# small thioether/phosphate-free amine-ester to touch the H, C, N, O and S
# tension branches, including the nitrogen carbon-environment term.
ACETAMIDE = (
    ("C", "C", "O", "N", "H", "H", "H", "H", "H"),
    [
        [-1.335, -0.191, 0.000], [0.165, 0.035, 0.000], [0.668, 1.155, 0.000],
        [0.907, -1.089, 0.000], [-1.582, -1.256, 0.000], [-1.766, 0.278, 0.884],
        [-1.766, 0.278, -0.884], [1.910, -1.012, 0.000], [0.470, -1.996, 0.000],
    ],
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
MOLECULES = (ACETAMIDE, GLYCINE, METHANETHIOL_AMINE)


def _dense_reference_areas(positions, radii, config):
    """Unpruned O(N^2 P) evaluation used only to prove pruning is exact."""

    grid = ordered_lebedev_grid(config.n_lebedev)
    directions = torch.tensor(np.array(grid.directions), dtype=positions.dtype)
    weights = torch.tensor(np.array(grid.weights), dtype=positions.dtype)
    points = positions[:, None, :] + radii[:, None, None] * directions[None]
    distance = torch.linalg.vector_norm(
        points[:, :, None, :] - positions[None, None, :, :], dim=-1
    )
    step = quintic_step(
        (distance - radii[None, None, :]) / config.switch_width_angstrom + 0.5
    )
    eye = torch.eye(len(radii), dtype=torch.bool)[:, None, :]
    step = torch.where(eye, torch.ones_like(step), step)
    return radii**2 * torch.sum(step.prod(-1) * weights[None], dim=-1)


def test_isolated_sphere_area_is_exact() -> None:
    positions = torch.tensor([[0.3, -1.1, 2.0]], dtype=torch.float64)
    radii = torch.tensor([1.9], dtype=torch.float64)
    areas = smooth_sasa_areas_torch(positions, radii).areas_angstrom2
    assert float(areas[0]) == pytest.approx(4.0 * math.pi * 1.9**2, rel=1e-13)


def test_two_overlapping_spheres_approach_the_exact_union_area() -> None:
    radii = torch.tensor([1.9, 1.6], dtype=torch.float64)
    for separation in (2.2, 2.8, 3.3):
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [separation, 0.0, 0.0]], dtype=torch.float64
        )
        areas = smooth_sasa_areas_torch(positions, radii).areas_angstrom2
        for k, (own, other) in enumerate(((1.9, 1.6), (1.6, 1.9))):
            # Exposed area 4 pi R^2 - 2 pi R h with the buried cap height h.
            plane = (separation**2 + own**2 - other**2) / (2.0 * separation)
            exact = 4.0 * math.pi * own**2 - 2.0 * math.pi * own * (own - plane)
            assert float(areas[k]) == pytest.approx(exact, rel=5e-3)


@pytest.mark.parametrize("molecule", MOLECULES)
def test_neighbour_pruning_is_exact(molecule) -> None:
    symbols, coordinates = molecule
    positions = torch.tensor(coordinates, dtype=torch.float64)
    radii = torch.tensor(
        [legacy._BONDI_MANTINA[s] + 0.4 for s in symbols], dtype=torch.float64
    )
    config = SmoothSASAConfig()
    pruned = smooth_sasa_areas_torch(positions, radii, config).areas_angstrom2
    dense = _dense_reference_areas(positions, radii, config)
    np.testing.assert_allclose(pruned.numpy(), dense.numpy(), rtol=0, atol=1e-12)


def test_areas_are_translation_exact_and_permutation_equivariant() -> None:
    symbols, coordinates = GLYCINE
    positions = torch.tensor(coordinates, dtype=torch.float64)
    radii = torch.tensor(
        [legacy._BONDI_MANTINA[s] + 0.4 for s in symbols], dtype=torch.float64
    )
    base = smooth_sasa_areas_torch(positions, radii).areas_angstrom2
    shifted = smooth_sasa_areas_torch(
        positions + torch.tensor([1.7, -0.4, 3.2], dtype=torch.float64), radii
    ).areas_angstrom2
    np.testing.assert_allclose(shifted.numpy(), base.numpy(), rtol=0, atol=1e-11)
    order = torch.tensor([3, 0, 9, 1, 2, 8, 4, 7, 6, 5])
    permuted = smooth_sasa_areas_torch(positions[order], radii[order]).areas_angstrom2
    np.testing.assert_allclose(permuted.numpy(), base[order].numpy(), atol=1e-11)


def test_quintic_step_is_c2_at_both_ends() -> None:
    t = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
    value = quintic_step(t)
    first = torch.autograd.grad(value.sum(), t, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), t)[0]
    assert value.tolist() == [0.0, 1.0]
    assert first.abs().max() == 0.0
    assert second.abs().max() == 0.0


def test_cutoff_switch_matches_legacy_inside_and_is_finite_at_the_cutoff() -> None:
    reference, width = 1.55, 0.30
    inside = torch.tensor([1.20, 1.50, 1.80], dtype=torch.float64)
    expected = torch.exp(width / (inside - reference - width))
    value = cutoff_switch(
        inside, torch.tensor(reference, dtype=torch.float64), torch.tensor(width, dtype=torch.float64)
    )
    np.testing.assert_allclose(value.numpy(), expected.numpy(), rtol=1e-14)
    for dtype in (torch.float32, torch.float64):
        cutoff = reference + width
        distance = torch.tensor(
            [cutoff - 1e-7, cutoff, cutoff + 1e-7, 3.0], dtype=dtype, requires_grad=True
        )
        switch = cutoff_switch(
            distance,
            torch.tensor(reference, dtype=dtype),
            torch.tensor(width, dtype=dtype),
        )
        gradient = torch.autograd.grad(switch.sum(), distance, create_graph=True)[0]
        hessian = torch.autograd.grad(gradient.sum(), distance)[0]
        assert bool(torch.isfinite(gradient).all()) and bool(torch.isfinite(hessian).all())
        assert float(switch[1:].detach().abs().max()) == 0.0
        assert float(switch[0].detach()) < 2e-35


@pytest.mark.parametrize("molecule", MOLECULES)
@pytest.mark.parametrize("solvent", ["water", "hexane", "acetonitrile", "1-octanol"])
def test_vectorized_tensions_equal_the_legacy_formulas(molecule, solvent) -> None:
    symbols, coordinates = molecule
    component = TorchSmoothSMDCDS(symbols, solvent, dtype=torch.float64)
    positions = torch.tensor(coordinates, dtype=torch.float64) * legacy._COORDINATE_SCALE
    vectorized = smooth_atomic_tensions(positions, component._tables)
    reference = legacy._atomic_tensions_reference(
        tuple(symbols), positions, component._sigma, component._hsigma
    )
    np.testing.assert_allclose(vectorized.numpy(), reference.numpy(), rtol=0, atol=1e-10)


@pytest.mark.parametrize("molecule", MOLECULES)
def test_smooth_cds_is_close_to_dareal_and_differentiable(molecule) -> None:
    symbols, coordinates = molecule
    positions = torch.tensor(coordinates, dtype=torch.float64, requires_grad=True)
    smooth = TorchSmoothSMDCDS(symbols, "water", dtype=torch.float64)
    state = smooth.evaluate_torch(positions)
    dareal = legacy.TorchLegacySMDCDS(symbols, "water", dtype=torch.float64)
    reference = dareal.evaluate_torch(positions.detach())
    # Same parameters; only the surface definition differs (finite switch
    # width and angular rule).  Development-panel scale: mean 0.009 kcal/mol.
    assert abs(float(state.energy_kcal_mol) - float(reference.energy_kcal_mol)) < 0.06
    gradient = torch.autograd.grad(state.energy_eV, positions, create_graph=True)[0]
    direction = torch.tensor(
        np.random.default_rng(7).standard_normal(positions.shape), dtype=torch.float64
    )
    step = 1e-5
    plus = smooth.energy_torch(positions.detach() + step * direction)
    minus = smooth.energy_torch(positions.detach() - step * direction)
    finite = float(plus - minus) / (2 * step)
    analytic = float((gradient * direction).sum())
    assert finite == pytest.approx(analytic, rel=1e-6, abs=1e-12)
    rows = [
        torch.autograd.grad(value, positions, retain_graph=True)[0].reshape(-1)
        for value in gradient.reshape(-1)
    ]
    hessian = torch.stack(rows)
    assert float((hessian - hessian.T).abs().max()) <= 1e-12 * max(
        1.0, float(hessian.abs().max())
    )


def test_configuration_identity_tracks_surface_settings() -> None:
    symbols, _ = ACETAMIDE
    default = TorchSmoothSMDCDS(symbols, "water", dtype=torch.float32)
    wider = TorchSmoothSMDCDS(
        symbols,
        "water",
        dtype=torch.float32,
        config=SmoothSMDCDSConfig(surface=SmoothSASAConfig(switch_width_angstrom=0.4)),
    )
    assert default.configuration_sha256() != wider.configuration_sha256()
    assert default.configuration_sha256() == TorchSmoothSMDCDS(
        symbols, "water", dtype=torch.float32
    ).configuration_sha256()
    with pytest.raises(TypeError):
        default.evaluate_torch(torch.zeros((9, 3), dtype=torch.float64))
    with pytest.raises(ValueError, match="Unsupported"):
        TorchSmoothSMDCDS(("C", "Si"), "water")
    with pytest.raises(ValueError):
        SmoothSASAConfig(switch_width_angstrom=0.0)
