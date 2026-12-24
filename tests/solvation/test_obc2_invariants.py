"""Implicit invariants of the Torch OBC-II/ACE model: exact proofs and random properties.

Proofs (sympy, exact arithmetic, universal over each branch domain):

* the descreening slope dI/dr used by the closed-form forces equals the
  derivative of the descreening integral I on all three branches of
  L = max(o, |r - s|);
* I is the integral of (s^2 - (x - r)^2) / (4 r x^3) from L to r + s, whose
  integrand is non-negative there, so I >= 0;
* the Born-radius, pair-distance and ACE slopes equal the true derivatives;
* t(psi) = psi - 0.8 psi^2 + 4.85 psi^3 = psi q(psi) with q > 0, so psi >= 0
  gives 0 <= tanh(t) < 1 and every Born radius satisfies o <= B < o R/(R - o).
  The "denominator <= 0" domain check can therefore only fire for non-finite
  input, never for finite valid parameters and coordinates.

The chain-rule assembly of these slopes into forces is checked on random
molecules below (closed form against autograd), as are the symmetries every
pairwise implicit-solvent energy must have.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

torch = pytest.importorskip("torch", reason="Torch optional dependency is not installed")
import sympy as sp  # noqa: E402  (a dependency of torch)

r, s, o, R, x, psi, P, I, A = sp.symbols("r s o R x psi P I A", positive=True)
U = r + s
HALF, QUARTER = sp.Rational(1, 2), sp.Rational(1, 4)
TANH_POLYNOMIAL = psi - sp.Rational(4, 5) * psi**2 + sp.Rational(97, 20) * psi**3


def _integral(lower):
    """The descreening integral exactly as written in TorchOBC2._forward."""
    return HALF * (
        1 / lower
        - 1 / U
        + QUARTER * (r - s**2 / r) * (1 / U**2 - 1 / lower**2)
        + HALF * sp.log(lower / U) / r
    )


def _claimed_slope(lower, lower_slope):
    """dI/dr exactly as written in TorchOBC2._closed_form_gradient."""
    inverse_lower, inverse_upper = 1 / lower, 1 / U
    return HALF * (
        -lower_slope * inverse_lower**2
        + inverse_upper**2
        + QUARTER * (1 + s**2 / r**2) * (inverse_upper**2 - inverse_lower**2)
        + QUARTER * (r - s**2 / r) * (-2 * inverse_upper**3 + 2 * lower_slope * inverse_lower**3)
        + HALF * ((lower_slope * inverse_lower - inverse_upper) / r - sp.log(lower / U) / r**2)
    )


@pytest.mark.parametrize(
    ("lower", "lower_slope"),
    [(o, 0), (r - s, 1), (s - r, -1)],
    ids=["L=o", "L=r-s", "L=s-r"],
)
def test_descreening_slope_is_the_derivative_on_every_branch(lower, lower_slope):
    residual = sp.diff(_integral(lower), r) - _claimed_slope(lower, lower_slope)
    assert sp.simplify(residual) == 0


def test_descreening_integral_is_a_non_negative_integral():
    lower = sp.Symbol("L", positive=True)
    integrand = (s**2 - (x - r) ** 2) / (4 * r * x**3)
    assert sp.simplify(sp.integrate(integrand, (x, lower, U)) - _integral(lower)) == 0
    # s^2 - (x - r)^2 = (r + s - x)(x - r + s): both factors are >= 0 for
    # |r - s| <= L <= x <= r + s, the only interval an active pair integrates.
    assert sp.expand((r + s - x) * (x - r + s) - (s**2 - (x - r) ** 2)) == 0


def test_born_radius_slope_and_bounds():
    born = 1 / (1 / o - sp.tanh(TANH_POLYNOMIAL) / R)
    claimed = (
        born**2
        * (1 - sp.tanh(TANH_POLYNOMIAL) ** 2)
        * (1 - sp.Rational(8, 5) * psi + sp.Rational(291, 20) * psi**2)
        * o
        / R
    )
    slope = sp.diff(born.subs(psi, o * I), I) - claimed.subs(psi, o * I)
    assert sp.simplify(slope) == 0

    quadratic = 1 - sp.Rational(4, 5) * psi + sp.Rational(97, 20) * psi**2
    assert sp.expand(psi * quadratic - TANH_POLYNOMIAL) == 0
    # Positive leading coefficient and negative discriminant: q(psi) > 0.
    assert sp.Poly(quadratic, psi).LC() > 0 and sp.discriminant(quadratic, psi) < 0
    # psi >= 0 => 0 <= tanh(t) < 1 => 1/o - 1/R < 1/B <= 1/o; R = o + 0.009 nm > o.
    assert sp.simplify(born.subs(sp.tanh(TANH_POLYNOMIAL), 0) - o) == 0
    assert sp.simplify(born.subs(sp.tanh(TANH_POLYNOMIAL), 1) - o * R / (R - o)) == 0


def test_pair_distance_and_ace_slopes():
    exponential = sp.exp(-(r**2) / (4 * P))
    f = sp.sqrt(r**2 + P * exponential)
    assert sp.simplify(sp.diff(f, P) - exponential * (1 + r**2 / (4 * P)) / (2 * f)) == 0
    assert sp.simplify(sp.diff(f, r) - r * (1 - exponential / 4) / f) == 0

    born = sp.Symbol("B", positive=True)
    ace = A * (R + sp.Rational(7, 50)) ** 2 * (R / born) ** 6
    assert sp.simplify(sp.diff(ace, born) + 6 * A * (R + sp.Rational(7, 50)) ** 2 * (R / born) ** 6 / born) == 0


# ---------------------------------------------------------------------------
# Random synthetic molecules (no OpenMM, CPU float64)
# ---------------------------------------------------------------------------

CASES = 24


def _molecule(rng, count: int | None = None, nonpolar: str = "ace"):
    from maple.function.calculator.extra_correction.implicit.obc2_parameters import build_obc2_parameters
    from maple.function.calculator.extra_correction.implicit.radii import RadiusResult
    from maple.function.calculator.extra_correction.implicit.torch_obc2 import TorchOBC2

    count = int(rng.integers(2, 15)) if count is None else count
    positions = []
    while len(positions) < count:  # no pair closer than 1 Å
        trial = rng.uniform(-3.5, 3.5, size=3)
        if all(np.linalg.norm(trial - p) >= 1.0 for p in positions):
            positions.append(trial)
    radius_nm = rng.uniform(0.11, 0.20, size=count)
    scale = rng.uniform(0.6, 0.95, size=count)
    charges = rng.normal(0.0, 0.4, size=count)
    charges -= charges.mean()
    provider_parameters = np.column_stack([radius_nm, scale])
    radii = RadiusResult(
        profile="synthetic-obc2-property-test",
        radii_angstrom=radius_nm * 10.0,
        provider_parameters=provider_parameters,
        provenance={"testing_only": True},
    )
    parameters = build_obc2_parameters(charges, radii, nonpolar=nonpolar)
    atoms = Atoms(f"C{count}", positions=np.array(positions))
    return atoms, TorchOBC2(parameters, device="cpu", dtype=torch.float64), parameters


def _energy_forces(model, atoms):
    result = model.evaluate(atoms, need_forces=True)
    return result.energy_hartree, np.asarray(result.forces_hartree_per_angstrom)


def _rotation(rng):
    q, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(upper))
    return q if np.linalg.det(q) > 0 else -q


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
def test_energy_is_invariant_and_forces_are_equivariant_under_rigid_motions(nonpolar):
    rng = np.random.default_rng(20261206)
    for _ in range(CASES):
        atoms, model, _parameters = _molecule(rng, nonpolar=nonpolar)
        energy, forces = _energy_forces(model, atoms)
        scale = max(np.abs(forces).max(), 1e-12)
        # Pairwise energy: Newton's third law, so the net force vanishes.
        assert np.abs(forces.sum(axis=0)).max() <= 1e-12 * scale

        moved = atoms.copy()
        moved.positions += rng.uniform(-10.0, 10.0, size=3)
        e_moved, f_moved = _energy_forces(model, moved)
        assert abs(e_moved - energy) <= 1e-12 * abs(energy) + 1e-15
        assert np.abs(f_moved - forces).max() <= 1e-10 * scale

        rotation = _rotation(rng)
        turned = atoms.copy()
        turned.positions = atoms.positions @ rotation.T
        e_turned, f_turned = _energy_forces(model, turned)
        assert abs(e_turned - energy) <= 1e-12 * abs(energy) + 1e-15
        assert np.abs(f_turned - forces @ rotation.T).max() <= 1e-10 * scale


def test_relabelling_atoms_permutes_forces_and_keeps_the_energy():
    from maple.function.calculator.extra_correction.implicit.obc2_parameters import build_obc2_parameters
    from maple.function.calculator.extra_correction.implicit.radii import RadiusResult
    from maple.function.calculator.extra_correction.implicit.torch_obc2 import TorchOBC2

    rng = np.random.default_rng(7)
    for _ in range(CASES):
        atoms, model, parameters = _molecule(rng)
        energy, forces = _energy_forces(model, atoms)
        order = rng.permutation(len(atoms))
        radius_nm = np.asarray(parameters.offset_radii_nm) + 0.009
        scale = np.asarray(parameters.scaled_offset_radii_nm) / np.asarray(parameters.offset_radii_nm)
        radii = RadiusResult(
            profile="synthetic-obc2-property-test",
            radii_angstrom=radius_nm[order] * 10.0,
            provider_parameters=np.column_stack([radius_nm[order], scale[order]]),
            provenance={"testing_only": True},
        )
        relabelled = TorchOBC2(
            build_obc2_parameters(np.asarray(parameters.charges)[order], radii, nonpolar="ace"),
            device="cpu",
            dtype=torch.float64,
        )
        permuted = Atoms(f"C{len(atoms)}", positions=atoms.positions[order])
        e_perm, f_perm = _energy_forces(relabelled, permuted)
        assert abs(e_perm - energy) <= 1e-12 * abs(energy) + 1e-15
        assert np.abs(f_perm - forces[order]).max() <= 1e-10 * max(np.abs(forces).max(), 1e-12)


def test_born_radii_stay_inside_the_proven_bounds():
    rng = np.random.default_rng(11)
    for _ in range(CASES):
        atoms, model, parameters = _molecule(rng)
        positions = torch.tensor(atoms.positions, dtype=torch.float64)
        with torch.no_grad():
            *_energies, terms = model._forward(positions, derivative_order=0)
        born = terms.born.numpy()
        offset = np.asarray(parameters.offset_radii_nm)
        radius = offset + 0.009
        assert np.all(terms.psi.numpy() >= 0.0)
        assert np.all(born >= offset * (1 - 1e-12))
        assert np.all(born < offset * radius / (radius - offset))


def test_closed_form_forces_equal_autograd_forces():
    rng = np.random.default_rng(13)
    for _ in range(CASES):
        atoms, model, _parameters = _molecule(rng)
        positions = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=True)
        energy = model._energy_hartree(positions, derivative_order=1)
        (autograd,) = torch.autograd.grad(energy, positions)
        _energy, forces = _energy_forces(model, atoms)
        scale = max(np.abs(forces).max(), 1e-12)
        assert np.abs(forces + autograd.numpy()).max() <= 1e-12 * scale


def test_forces_are_minus_the_directional_derivative_of_the_energy():
    rng = np.random.default_rng(17)
    step = 1.0e-4
    for _ in range(CASES):
        atoms, model, _parameters = _molecule(rng)
        direction = rng.normal(size=atoms.positions.shape)
        direction /= np.linalg.norm(direction)
        _energy, forces = _energy_forces(model, atoms)
        plus, minus = atoms.copy(), atoms.copy()
        plus.positions += step * direction
        minus.positions -= step * direction
        derivative = (model.evaluate(plus).energy_hartree - model.evaluate(minus).energy_hartree) / (2 * step)
        assert abs(derivative + np.sum(forces * direction)) <= 1e-7 * max(np.abs(forces).max(), 1e-10)


def test_batch_members_equal_single_evaluations_bitwise():
    rng = np.random.default_rng(19)
    for _ in range(CASES // 3):
        atoms, model, _parameters = _molecule(rng)
        geometries = atoms.positions[None] + rng.normal(0.0, 0.05, size=(5, *atoms.positions.shape))
        batch = model.evaluate_batch(geometries, need_forces=True)
        for geometry, member in zip(geometries, batch):
            single = model.evaluate(Atoms(atoms.get_chemical_symbols(), positions=geometry), need_forces=True)
            assert member.energy_hartree == single.energy_hartree
            assert np.array_equal(member.forces_hartree_per_angstrom, single.forces_hartree_per_angstrom)


def test_hessian_is_symmetric_and_matches_its_hessian_vector_products():
    rng = np.random.default_rng(23)
    for _ in range(CASES // 3):
        atoms, model, _parameters = _molecule(rng, count=int(rng.integers(2, 9)))
        hessian = np.asarray(model.hessian(atoms))
        scale = max(np.abs(hessian).max(), 1e-12)
        assert np.abs(hessian - hessian.T).max() <= 1e-10 * scale
        direction = rng.normal(size=hessian.shape[0])
        assert np.abs(np.asarray(model.hvp(atoms, direction)) - hessian @ direction).max() <= 1e-9 * scale * np.abs(direction).sum()
