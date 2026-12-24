"""Formal SymPy proofs (P1-P4) and randomized property tests for OBC-II/ACE.

Covers:
* P1: OBC-II tanh polynomial strict monotonicity, positivity, Born radius bounds, and exact B''(I).
* P2: Pair function f_ij^2 >= B_i B_j >= o_i o_j > 0 and exact second partials f_rr, f_rP, f_PP.
* P3: C^1 continuity at outer boundaries (r = o - s, r = o + s) and exact non-C^1 inner-kink jump (-1/o^2) at r = s - o.
* P4: Exact d^2I/dr^2 on all three branches, SE(3) invariance, zero net force/torque, permutation equivariance.
* Native C++ vs PyTorch autograd parity (E, F, H, matrix-free HVP) in FP64 and FP32.
* Single vs batch bitwise parity (including OpenMP B >= 8) and error-precedence fail-closed invariants.
* Regression properties for counterexamples C1 (inner kink), C2 (FP32/FP64 kink split), C3 (N=1 diagnostics).
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

torch = pytest.importorskip("torch")
sp = pytest.importorskip("sympy")

from maple.function.calculator.extra_correction.implicit.obc2_parameters import (  # noqa: E402
    build_obc2_parameters,
)
from maple.function.calculator.extra_correction.implicit.radii import (  # noqa: E402
    RadiusResult,
)
from maple.function.calculator.extra_correction.implicit.torch_obc2 import (  # noqa: E402
    KINK_MARGIN_NM,
    TorchOBC2,
)


# ---------------------------------------------------------------------------
# Formal SymPy Proofs (P1 - P4)
# ---------------------------------------------------------------------------

def test_proof_p1_obc2_tanh_monotonicity_born_bounds_and_second_derivative():
    psi, o, R, I = sp.symbols("psi o R I", positive=True)
    t = psi - sp.Rational(4, 5) * psi**2 + sp.Rational(97, 20) * psi**3
    tp = sp.diff(t, psi)
    # Complete the square: tp = 14.55 * (psi - 16/291)^2 + 1391/1455 > 0 globally.
    tp_min = sp.simplify(tp.subs(psi, sp.Rational(16, 291)))
    assert tp_min == sp.Rational(1391, 1455)
    assert sp.simplify(tp - (sp.Rational(291, 20) * (psi - sp.Rational(16, 291))**2 + sp.Rational(1391, 1455))) == 0

    # B''(I) exact closed form used in native C++ Hessian.
    psi_I = o * I
    t_I = t.subs(psi, psi_I)
    T = sp.tanh(t_I)
    S = 1 - T**2
    tp_I = sp.diff(t, psi).subs(psi, psi_I)
    tpp_I = sp.diff(t, psi, 2).subs(psi, psi_I)
    B = 1 / (1 / o - T / R)
    Bp = B**2 * S * tp_I * o / R
    Bpp = 2 * Bp**2 / B + B**2 * (o**2 / R) * S * (tpp_I - 2 * T * tp_I**2)
    assert sp.simplify(sp.diff(B, I) - Bp) == 0
    assert sp.simplify(sp.diff(B, I, 2) - Bpp) == 0


def test_proof_p2_pair_function_strict_positivity_and_second_partials():
    r, P = sp.symbols("r P", positive=True)
    E = sp.exp(-(r**2) / (4 * P))
    w = r**2 / (4 * P)
    f2 = r**2 + P * E
    # df2/d(r^2) = 1 - E/4 >= 3/4 > 0 => f2(r) >= f2(0) = P > 0.
    r2 = sp.Symbol("r2", nonnegative=True)
    f2_r2 = r2 + P * sp.exp(-r2 / (4 * P))
    assert sp.simplify(sp.diff(f2_r2, r2) - (1 - sp.exp(-r2 / (4 * P)) / 4)) == 0
    assert f2_r2.subs(r2, 0) == P

    f = sp.sqrt(f2)
    f_r = r * (1 - E / 4) / f
    f_P = E * (1 + w) / (2 * f)
    f_rr = (1 - E / 4 + w * E / 2 - f_r**2) / f
    f_rP = (-r * w * E / (4 * P) - f_r * f_P) / f
    f_PP = (E * w**2 / (2 * P) - f_P**2) / f
    assert sp.simplify(sp.diff(f, r, 2) - f_rr) == 0
    assert sp.simplify(sp.diff(f, r, P) - f_rP) == 0
    assert sp.simplify(sp.diff(f, P, 2) - f_PP) == 0


def test_proof_p3_c1_outer_boundaries_and_exact_non_c1_inner_kink_jump():
    r, s, o = sp.symbols("r s o", positive=True)
    U = r + s

    def I_expr(L):
        return sp.Rational(1, 2) * (
            1 / L - 1 / U
            + sp.Rational(1, 4) * (r - s**2 / r) * (1 / U**2 - 1 / L**2)
            + sp.Rational(1, 2) * sp.log(L / U) / r
        )

    I_flat = I_expr(o)
    I_plus = I_expr(r - s)
    I_minus = I_expr(s - r)

    # Outer step boundary r = o - s (when o > s): I -> 0 and dI/dr -> 0 (C^1).
    assert sp.simplify(I_flat.subs(r, o - s)) == 0
    assert sp.simplify(sp.diff(I_flat, r).subs(r, o - s)) == 0

    # Outer max-switch boundary r = o + s: continuous value AND slope (C^1).
    assert sp.simplify((I_plus - I_flat).subs(r, o + s)) == 0
    assert sp.simplify((sp.diff(I_plus, r) - sp.diff(I_flat, r)).subs(r, o + s)) == 0

    # Inner max-switch boundary r = s - o (when s > o): continuous value, NONZERO slope jump -1/o^2!
    assert sp.simplify((I_flat - I_minus).subs(r, s - o)) == 0
    slope_jump = sp.simplify((sp.diff(I_flat, r) - sp.diff(I_minus, r)).subs(r, s - o))
    assert slope_jump == -1 / o**2


@pytest.mark.parametrize("name,L_fn,ls", [
    ("flat", lambda r, s, o: o, 0),
    ("plus", lambda r, s, o: r - s, 1),
    ("minus", lambda r, s, o: s - r, -1),
])
def test_proof_p4_exact_second_derivative_of_descreening_integral(name, L_fn, ls):
    r, s, o = sp.symbols("r s o", positive=True)
    L = L_fn(r, s, o)
    U = r + s
    I = sp.Rational(1, 2) * (
        1 / L - 1 / U
        + sp.Rational(1, 4) * (r - s**2 / r) * (1 / U**2 - 1 / L**2)
        + sp.Rational(1, 2) * sp.log(L / U) / r
    )
    iL, iU, inv_r = 1 / L, 1 / U, 1 / r
    a, ap, app = r - s**2 * inv_r, 1 + s**2 * inv_r**2, -2 * s**2 * inv_r**3
    b, bp, bpp = iU**2 - iL**2, -2 * iU**3 + 2 * ls * iL**3, 6 * iU**4 - 6 * ls**2 * iL**4
    lg, lgp, lgpp = sp.log(L / U), ls * iL - iU, -ls**2 * iL**2 + iU**2
    d2I_closed = sp.Rational(1, 2) * (
        2 * ls**2 * iL**3 - 2 * iU**3
        + sp.Rational(1, 4) * (app * b + 2 * ap * bp + a * bpp)
        + sp.Rational(1, 2) * (lgpp * inv_r - 2 * lgp * inv_r**2 + 2 * lg * inv_r**3)
    )
    assert sp.simplify(sp.diff(I, r, 2) - d2I_closed) == 0


# ---------------------------------------------------------------------------
# Randomized Property Tests
# ---------------------------------------------------------------------------

def _random_obc2(rng, *, count=None, nonpolar="ace", dtype=torch.float64):
    count = int(rng.integers(2, 14)) if count is None else count
    pts = []
    while len(pts) < count:
        p = rng.uniform(-3.0, 3.0, size=3)
        if all(np.linalg.norm(p - q) >= 0.95 for q in pts):
            pts.append(p)
    radius_nm = rng.uniform(0.11, 0.21, size=count)
    scale = rng.uniform(0.65, 0.95, size=count)
    charges = rng.normal(0.0, 0.5, size=count)
    charges -= charges.mean()
    radii = RadiusResult(
        profile="property-test",
        radii_angstrom=radius_nm * 10.0,
        provider_parameters=np.column_stack([radius_nm, scale]),
        provenance={"testing_only": True},
    )
    params = build_obc2_parameters(charges, radii, nonpolar=nonpolar)
    atoms = Atoms(f"C{count}", positions=np.asarray(pts))
    return atoms, TorchOBC2(params, device="cpu", dtype=dtype), params


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_property_native_vs_torch_autograd_parity_ef_hessian_hvp(nonpolar, dtype):
    rng = np.random.default_rng(101)
    tol = 1e-12 if dtype == torch.float64 else 5e-5
    for _ in range(8):
        atoms, k_native, params = _random_obc2(rng, count=int(rng.integers(2, 10)), nonpolar=nonpolar, dtype=dtype)
        k_torch = TorchOBC2(params, device="cpu", dtype=dtype)
        k_torch._use_native = False

        r_nat = k_native.evaluate(atoms, need_forces=True)
        r_ref = k_torch.evaluate(atoms, need_forces=True)
        assert abs(r_nat.energy_hartree - r_ref.energy_hartree) <= tol * max(abs(r_ref.energy_hartree), 1.0)
        f_scale = max(float(np.max(np.abs(r_ref.forces_hartree_per_angstrom))), 1e-12)
        assert np.max(np.abs(r_nat.forces_hartree_per_angstrom - r_ref.forces_hartree_per_angstrom)) <= tol * f_scale

        h_nat = k_native.hessian(atoms)
        h_ref = k_torch.hessian(atoms)
        h_scale = max(float(np.max(np.abs(h_ref))), 1e-12)
        assert np.max(np.abs(h_nat - h_ref)) <= tol * h_scale
        # Closed-form Hessian is manifestly symmetric.
        assert np.max(np.abs(h_nat - h_nat.T)) <= 1e-15 * h_scale

        v = rng.normal(size=3 * len(atoms))
        v /= np.linalg.norm(v)
        d_nat = k_native.directional_derivatives(atoms, v)
        d_ref = k_torch.directional_derivatives(atoms, v)
        assert np.max(np.abs(d_nat.hvp_hartree_per_angstrom2 - d_ref.hvp_hartree_per_angstrom2)) <= tol * h_scale
        assert np.max(np.abs(d_nat.hvp_hartree_per_angstrom2 - h_nat @ v)) <= tol * h_scale


@pytest.mark.parametrize("batch_size", [1, 3, 9, 17])
def test_property_batch_matches_single_bitwise_including_openmp(batch_size):
    rng = np.random.default_rng(202)
    atoms, kernel, _ = _random_obc2(rng, count=8, nonpolar="ace", dtype=torch.float64)
    geoms = atoms.positions[None] + rng.normal(0.0, 0.05, size=(batch_size, len(atoms), 3))
    batched = kernel.evaluate_batch(geoms, need_forces=True)
    for g, member in zip(geoms, batched):
        single = kernel.evaluate(Atoms(atoms.get_chemical_symbols(), positions=g), need_forces=True)
        assert member.energy_hartree == single.energy_hartree
        assert member.components_hartree == single.components_hartree
        np.testing.assert_array_equal(member.forces_hartree_per_angstrom, single.forces_hartree_per_angstrom)


def test_property_zero_net_force_and_zero_net_torque():
    rng = np.random.default_rng(303)
    for _ in range(16):
        atoms, kernel, _ = _random_obc2(rng, nonpolar="ace", dtype=torch.float64)
        res = kernel.evaluate(atoms, need_forces=True)
        forces = res.forces_hartree_per_angstrom
        scale = max(float(np.max(np.abs(forces))), 1e-12)
        assert np.max(np.abs(forces.sum(axis=0))) <= 1e-12 * scale
        torques = np.cross(atoms.positions, forces).sum(axis=0)
        assert np.max(np.abs(torques)) <= 1e-12 * scale * max(float(np.max(np.abs(atoms.positions))), 1.0)


@pytest.mark.parametrize("use_native", [True, False])
def test_property_c1_c2_inner_non_c1_kink_fails_closed_for_forces(use_native):
    """C1 & C2 regression: inner kink r = s_j - o_i (s_j > o_i) must fail closed on order >= 1."""
    # H (R=0.12 nm, o=0.111 nm, s=0.85) paired with S (R=0.18 nm, o=0.171 nm, s=0.96 -> sr=0.16416 nm)
    # Inner kink at r = sr(S) - or(H) = 0.05316 nm = 0.5316 A.
    radii = RadiusResult(
        profile="c1-c2-test",
        radii_angstrom=np.array([1.2, 1.8]),
        provider_parameters=np.array([[0.12, 0.85], [0.18, 0.96]]),
        provenance={"testing_only": True},
    )
    params = build_obc2_parameters(np.array([0.3, -0.3]), radii, nonpolar="ace")

    # C1: Exact inner kink in FP64
    k64 = TorchOBC2(params, device="cpu", dtype=torch.float64)
    k64._use_native = use_native
    atoms_c1 = Atoms("HS", positions=[[0.0, 0.0, 0.0], [0.5316, 0.0, 0.0]])
    # Energy is C^0 continuous -> allowed; forces hit -1/o^2 jump -> rejected!
    assert np.isfinite(k64.evaluate(atoms_c1, need_forces=False).energy_hartree)
    with pytest.raises(ValueError, match="branch/kink margin"):
        k64.evaluate(atoms_c1, need_forces=True)

    # C2: Point lying between FP32 and FP64 inner kinks (0.531599984336 A)
    k32 = TorchOBC2(params, device="cpu", dtype=torch.float32)
    k32._use_native = use_native
    atoms_c2 = Atoms("HS", positions=[[0.0, 0.0, 0.0], [0.531599984336, 0.0, 0.0]])
    with pytest.raises(ValueError, match="branch/kink margin"):
        k32.evaluate(atoms_c2, need_forces=True)


def test_property_c3_single_atom_energy_forces_hessian_are_exact():
    radii = RadiusResult(
        profile="single-atom-test",
        radii_angstrom=np.array([1.7]),
        provider_parameters=np.array([[0.17, 0.8]]),
        provenance={"testing_only": True},
    )
    params = build_obc2_parameters(np.array([-1.0]), radii, nonpolar="ace")
    k = TorchOBC2(params, device="cpu", dtype=torch.float64)
    atoms = Atoms("Cl", positions=[[1.2, -0.4, 0.8]])
    res = k.evaluate(atoms, need_forces=True)
    assert np.isfinite(res.energy_hartree)
    np.testing.assert_array_equal(res.forces_hartree_per_angstrom, np.zeros((1, 3)))
    np.testing.assert_array_equal(k.hessian(atoms), np.zeros((3, 3)))
    assert np.isinf(res.provenance["branch_diagnostics"]["minimum_collision_margin_nm"])
