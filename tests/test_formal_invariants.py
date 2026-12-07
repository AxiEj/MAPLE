"""Formal invariant verification for MAPLE: SymPy symbolic proofs & fixed-invariant regression tests.

Part A (Tests 1-10): Machine-checked symbolic proofs (SymPy) of implicit mathematical
and physical invariants that HOLD across MAPLE's algorithms.

Part B (Tests 11-22): Regression tests verifying all 12 implicit invariants whose
counterexamples (CE-1..CE-12) were discovered on mainline (29afeaff) and subsequently
fixed on this branch.
"""
from __future__ import annotations

import importlib
import math
import struct
from unittest.mock import patch

import numpy as np
import pytest
import sympy as sp
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms

from maple.function.calculator.calculator_base import CalcABC, EV2HARTREE
from maple.function.dispatcher._shared import bfgs_update, bofill_update
from maple.function.dispatcher.frequency import frequency as freq_mod
from maple.function.dispatcher.frequency.frequency import (
    AMU,
    ANG2_TO_M2,
    C,
    CM_TO_M,
    Frequency,
    GRIMME_BAV_AMU_A2,
    HA_AMU_A2_TO_CM1,
    HARTREE_J,
    HARTREE_TO_KCAL_PER_MOL,
    HARTREE_TO_KJ_PER_MOL,
    MWFrequency,
)
from maple.function.dispatcher.md.barostat.crescale import CRescaleBarostat
from maple.function.dispatcher.md.dcd_writer import DCDWriter
from maple.function.dispatcher.md.ensemble.npt import NPT
from maple.function.dispatcher.md.utils import (
    AMU_ANG2_PER_FS2_TO_EV,
    BOHR_TO_ANGSTROM,
    EV_PER_ANG3_TO_BAR,
    HA_PER_ANG_TO_AU,
    is_linear_molecule as md_is_linear,
)
from maple.function.dispatcher.optimization.algorithm.RFO import RFO
from maple.function.read.command_control import CommandControl


# =============================================================================
# PART A: MACHINE-CHECKED FORMAL PROOFS (SYMPY)
# =============================================================================

def test_proof_01_rigid_projector_and_rank_k_identity():
    """THEOREM 1: For Q^T Q = I_k, P = I - Q Q^T satisfies P^2 = P, P^T = P, PQ = 0,
    and P H P == H - Q(Q^T H) - (H Q)Q^T + Q(Q^T H Q)Q^T identically."""
    n, k = 4, 2
    # Construct symbolic orthonormal Q via general orthogonal Givens angle theta in R^4
    th, ph = sp.symbols("theta phi", real=True)
    q1 = sp.Matrix([sp.cos(th), sp.sin(th), 0, 0])
    q2 = sp.Matrix([0, 0, sp.cos(ph), sp.sin(ph)])
    Q = sp.Matrix.hstack(q1, q2)
    assert sp.simplify(Q.T * Q - sp.eye(k)) == sp.zeros(k, k)

    P = sp.eye(n) - Q * Q.T
    assert sp.simplify(P.T - P) == sp.zeros(n, n)
    assert sp.simplify(P * P - P) == sp.zeros(n, n)
    assert sp.simplify(P * Q) == sp.zeros(n, k)

    H = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"h_{min(i,j)}{max(i,j)}", real=True))
    lhs = P * H * P
    rhs = H - Q * (Q.T * H) - (H * Q) * Q.T + Q * (Q.T * H * Q) * Q.T
    assert sp.simplify(lhs - rhs) == sp.zeros(n, n)


def test_proof_02_qeq_kkt_charge_conservation_and_nonsingularity():
    """THEOREM 2: For any SPD hardness block H_NN, the QEq KKT matrix is nonsingular
    (det(K) = -det(H) * (1^T H^-1 1) < 0) and its closed-form solution satisfies sum(q_i) == Q."""
    # Exact closed-form Schur-complement proof for arbitrary N=3 generic SPD H = L L^T
    a, c, f = sp.symbols("a c f", positive=True)
    b, d, e = sp.symbols("b d e", real=True)
    L = sp.Matrix([[a, 0, 0], [b, c, 0], [d, e, f]])
    H = L * L.T
    ones = sp.ones(3, 1)
    chi = sp.Matrix(sp.symbols("chi1 chi2 chi3", real=True))
    Q = sp.Symbol("Q", real=True)

    # Solve H y = 1 and H u = -chi via lower/upper triangular substitution (instant!)
    Hinv_1 = L.T.LUsolve(L.LUsolve(ones))
    Hinv_neg_chi = L.T.LUsolve(L.LUsolve(-chi))
    denom = sp.cancel((ones.T * Hinv_1)[0])
    # Positive definiteness: 1^T H^-1 1 = ||L^-1 1||^2 > 0
    v = L.LUsolve(ones)
    assert sp.cancel(denom - v.dot(v)) == 0
    # Schur-complement KKT solution: lam = (1^T H^-1 (-chi) - Q) / (1^T H^-1 1), q = H^-1 (-chi - lam * 1)
    lam = ((ones.T * Hinv_neg_chi)[0] - Q) / denom
    q = Hinv_neg_chi - lam * Hinv_1
    # Verify KKT stationarity H q + lam * 1 == -chi AND exact charge conservation 1^T q == Q
    assert (H * q + lam * ones + chi).applyfunc(sp.cancel) == sp.zeros(3, 1)
    assert sp.cancel((ones.T * q)[0] - Q) == 0

    # Verify det(K) == -det(H) * (1^T H^-1 1) on generic 2x2 SPD
    H2 = sp.Matrix([[a ** 2, a * b], [a * b, b ** 2 + c ** 2]])
    o2 = sp.ones(2, 1)
    K2 = sp.BlockMatrix([[H2, o2], [o2.T, sp.zeros(1, 1)]]).as_explicit()
    assert sp.cancel(K2.det() + H2.det() * (o2.T * H2.inv() * o2)[0]) == 0


def test_proof_03_lbfgs_two_loop_equals_spd_inverse_hessian_and_strict_descent():
    """THEOREM 3: L-BFGS two-loop recursion computes z = H_m g where H_m is symmetric PD
    whenever s_k^T y_k > 0 and gamma > 0, guaranteeing strict descent (-z)^T g < 0."""
    n = 2
    g = sp.Matrix(sp.symbols("g1 g2", real=True))
    s0 = sp.Matrix(sp.symbols("s01 s02", real=True))
    y0 = sp.Matrix(sp.symbols("y01 y02", real=True))
    gamma = sp.Symbol("gamma", positive=True)
    rho0 = 1 / (y0.dot(s0))

    # Two-loop (m=1)
    a0 = rho0 * s0.dot(g)
    q = g - a0 * y0
    z = gamma * q
    b0 = rho0 * y0.dot(z)
    z_twoloop = z + s0 * (a0 - b0)

    # Explicit BFGS rank-2 update of H0 = gamma * I
    I2 = sp.eye(n)
    V0 = I2 - rho0 * y0 * s0.T
    H1 = V0.T * (gamma * I2) * V0 + rho0 * s0 * s0.T
    assert (H1 - H1.T).applyfunc(sp.cancel) == sp.zeros(n, n)
    assert (z_twoloop - H1 * g).applyfunc(sp.cancel) == sp.zeros(n, 1)

    # Quadratic form g^T H1 g = gamma * ||V0 g||^2 + rho0 * (s0^T g)^2 >= 0,
    # strictly > 0 for g != 0 because V0 g = 0 and s0^T g = 0 implies g = 0!
    quad_explicit = (g.T * H1 * g)[0]
    v0g = V0 * g
    quad_sos = gamma * v0g.dot(v0g) + rho0 * (s0.dot(g)) ** 2
    assert sp.cancel(quad_explicit - quad_sos) == 0


def test_proof_04_bfgs_and_bofill_symmetry_and_exact_secant():
    """THEOREM 4: BFGS and Bofill (for ANY phi in R) preserve symmetry H = H^T
    and satisfy the exact secant equation H_new * s == y identically."""
    n = 3
    H = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"h_{min(i,j)}{max(i,j)}", real=True))
    s = sp.Matrix(sp.symbols("s1 s2 s3", real=True))
    y = sp.Matrix(sp.symbols("y1 y2 y3", real=True))
    phi = sp.Symbol("phi", real=True)

    # BFGS
    Hs = H * s
    H_bfgs = H + (y * y.T) / y.dot(s) - (Hs * Hs.T) / s.dot(Hs)
    assert (H_bfgs - H_bfgs.T).applyfunc(sp.cancel) == sp.zeros(n, n)
    assert (H_bfgs * s - y).applyfunc(sp.cancel) == sp.zeros(n, 1)

    # Bofill = (1 - phi) * MS(SR1) + phi * PSB
    z = y - Hs
    s2 = s.dot(s)
    sz = s.dot(z)
    psb = (z * s.T + s * z.T) / s2 - (sz / (s2 ** 2)) * (s * s.T)
    ms = (z * z.T) / sz
    H_bof = H + (1 - phi) * ms + phi * psb
    assert (H_bof - H_bof.T).applyfunc(sp.cancel) == sp.zeros(n, n)
    assert (H_bof * s - y).applyfunc(sp.cancel) == sp.zeros(n, 1)


def test_proof_05_neb_projection_householder_and_dynamic_k_bounds():
    """THEOREM 5: NEB F_perp . tau == 0; CI-NEB F_CI is an exact Householder reflection
    reversing F . tau while preserving ||F||; dynamic k(dE) is strictly monotone in [k_min, k_max]."""
    F = sp.Matrix(sp.symbols("fx fy fz", real=True))
    th, ph = sp.symbols("th ph", real=True)
    tau = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
    assert sp.simplify(tau.dot(tau) - 1) == 0

    F_perp = F - F.dot(tau) * tau
    assert sp.simplify(F_perp.dot(tau)) == 0

    F_ci = F - 2 * F.dot(tau) * tau
    assert sp.trigsimp(sp.expand(F_ci.dot(tau) + F.dot(tau))) == 0
    assert sp.trigsimp(sp.expand(F_ci.dot(F_ci) - F.dot(F))) == 0

    # Dynamic spring monotonicity and range
    k_min, k_max, alpha = sp.symbols("k_min k_max alpha", positive=True)
    u = sp.Symbol("u", real=True)  # u = dE / delta_max in [0, 1]
    k_expr = k_max - (k_max - k_min) * sp.exp(-alpha * u)
    dk_du = sp.diff(k_expr, u)
    # dk/du = alpha * (k_max - k_min) * exp(-alpha * u) > 0 when k_max > k_min
    assert sp.simplify(dk_du - alpha * (k_max - k_min) * sp.exp(-alpha * u)) == 0
    assert sp.simplify(k_expr.subs(u, 0) - k_min) == 0
    assert sp.limit(k_expr, u, sp.oo) == k_max


def test_proof_06_grimme_qrrho_weight_and_bounded_rotor_inertia():
    """THEOREM 6: Grimme weight w(nu) = 1/(1+(w0/nu)^4) is strictly increasing on (0, oo)
    with limits 0 and 1, w(w0) = 1/2; effective inertia mu_eff -> B_av (finite) as nu -> 0+."""
    nu, w0, h, c, Bav = sp.symbols("nu w0 h c Bav", positive=True)
    w = 1 / (1 + (w0 / nu) ** 4)
    dw = sp.simplify(sp.diff(w, nu))
    # dw = 4 * w0^4 * nu^3 / (nu^4 + w0^4)^2 > 0 for all nu, w0 > 0
    assert dw.is_positive is True
    assert sp.limit(w, nu, 0, dir="+") == 0
    assert sp.limit(w, nu, sp.oo) == 1
    assert sp.simplify(w.subs(nu, w0) - sp.Rational(1, 2)) == 0

    mu = h / (8 * sp.pi ** 2 * c * nu)
    mu_eff = (mu * Bav) / (mu + Bav)
    assert sp.limit(mu_eff, nu, 0, dir="+") == Bav
    assert sp.limit(mu, nu, 0, dir="+") == sp.oo  # explains CE-5 divergence when Bav=None!


def test_proof_07_velocity_verlet_symplectic_and_time_reversible():
    """THEOREM 7: Velocity Verlet has exact unit Jacobian determinant det(J) == 1 (symplectic)
    and exact time-reversibility Phi_{-h}(Phi_h(q, p)) == (q, p); LF-Middle map is bijective."""
    q0, p0, h, m = sp.symbols("q0 p0 h m", real=True)
    f = sp.Function("f")  # arbitrary smooth force f(q) = -V'(q)

    def vv_step(q, p, dt):
        p_half = p + sp.Rational(1, 2) * dt * f(q)
        q_next = q + dt * p_half / m
        p_next = p_half + sp.Rational(1, 2) * dt * f(q_next)
        return q_next, p_next

    q1, p1 = vv_step(q0, p0, h)
    J = sp.Matrix([[sp.diff(q1, q0), sp.diff(q1, p0)], [sp.diff(p1, q0), sp.diff(p1, p0)]])
    assert sp.simplify(J.det() - 1) == 0

    q_back, p_back = vv_step(q1, p1, -h)
    assert sp.simplify(q_back - q0) == 0
    assert sp.simplify(p_back - p0) == 0

    # LF-Middle carried <-> standard exact inverse
    v, F = sp.symbols("v F", real=True)
    vc = v - sp.Rational(1, 2) * h * F / m
    v_rt = vc + sp.Rational(1, 2) * h * F / m
    assert sp.simplify(v_rt - v) == 0


def test_proof_08_bussi_vrescale_nonnegativity_and_exact_mean():
    """THEOREM 8: Bussi Eq. A7 alpha^2 is a sum of squares (>= 0 identically for all r1 in R,
    S >= 0), and E[alpha^2 K | K] == K_bar + exp(-dt/tau) * (K - K_bar)."""
    f, c, r1, S, K, K_bar, Nf = sp.symbols("f c r1 S K K_bar Nf", positive=True)
    r1 = sp.Symbol("r1", real=True)
    one_m_f = sp.Symbol("omf", positive=True)  # 1 - f > 0

    alpha_sq = f + c * one_m_f * (r1 ** 2 + S) + 2 * sp.sqrt(f * c * one_m_f) * r1
    sos_form = (sp.sqrt(f) + sp.sqrt(c * one_m_f) * r1) ** 2 + c * one_m_f * S
    assert sp.simplify(alpha_sq - sos_form) == 0

    # Conditional expectation E[alpha^2 * K | K] with E[r1]=0, E[r1^2]=1, E[S]=Nf-1, c=K_bar/(Nf*K)
    exp_alpha_sq = alpha_sq.subs({r1 ** 2: 1, r1: 0, S: Nf - 1, c: K_bar / (Nf * K), one_m_f: 1 - f})
    mean_K_new = sp.simplify(exp_alpha_sq * K)
    assert sp.simplify(mean_K_new - (K_bar + f * (K - K_bar))) == 0


def test_proof_09_codata_unit_dimensional_identities():
    """THEOREM 9: Core MAPLE unit conversion constants agree with CODATA 2018 SI relations."""
    e_charge = 1.602176634e-19
    bohr_m = 5.29177210903e-11
    ha_ev = HARTREE_J / e_charge
    assert EV2HARTREE == pytest.approx(1.0 / ha_ev, rel=1e-9)
    assert HA_PER_ANG_TO_AU == pytest.approx(bohr_m * 1e10, rel=1e-11)
    assert HA_AMU_A2_TO_CM1 == pytest.approx(
        math.sqrt(HARTREE_J / (AMU * ANG2_TO_M2)) / (2.0 * math.pi * C / CM_TO_M), rel=1e-12
    )
    amu_ang2_fs2_ev = (AMU * ANG2_TO_M2 / 1e-30) / e_charge
    assert AMU_ANG2_PER_FS2_TO_EV == pytest.approx(amu_ang2_fs2_ev, rel=1e-7)
    assert EV_PER_ANG3_TO_BAR == pytest.approx(e_charge / 1e-30 * 1e-5, rel=1e-7)
    assert HARTREE_TO_KJ_PER_MOL == pytest.approx(HARTREE_J * 6.02214076e23 / 1000.0, rel=1e-8)
    assert HARTREE_TO_KCAL_PER_MOL == pytest.approx(HARTREE_TO_KJ_PER_MOL / 4.184, rel=1e-7)


def test_proof_10_additive_solvation_gradient_hessian_and_fixatoms_commutation():
    """THEOREM 10: For E_tot = E_gas + dE, differentiation and FixAtoms masking Z commute
    with additive solvation composition: Z(H_gas + dH) == Z(H_gas) + Z(dH)."""
    x1, x2 = sp.symbols("x1 x2", real=True)
    E_gas = sp.Function("E_gas")(x1, x2)
    dE = sp.Function("dE")(x1, x2)
    E_tot = E_gas + dE
    vars_ = [x1, x2]
    F_tot = sp.Matrix([-sp.diff(E_tot, v) for v in vars_])
    F_sum = sp.Matrix([-sp.diff(E_gas, v) for v in vars_]) + sp.Matrix([-sp.diff(dE, v) for v in vars_])
    assert sp.simplify(F_tot - F_sum) == sp.zeros(2, 1)

    H_tot = sp.hessian(E_tot, vars_)
    H_gas = sp.hessian(E_gas, vars_)
    dH = sp.hessian(dE, vars_)
    assert sp.simplify(H_tot - (H_gas + dH)) == sp.zeros(2, 2)

    # FixAtoms mask M = diag(0, 1) commutes with addition
    M = sp.diag(0, 1)
    assert sp.simplify(M * (H_gas + dH) * M - (M * H_gas * M + M * dH * M)) == sp.zeros(2, 2)


# =============================================================================
# PART B: REGRESSION TESTS FOR THE 12 MAINLINE INVARIANT VIOLATIONS (CE-1..CE-12)
# =============================================================================

def test_invariant_01_frequency_preserves_all_3N_modes_at_exact_boundary(tmp_path):
    """CE-1 fixed (frequency.py:_compute_mw): Mode conservation len(freqs) == 3N holds
    even at exact IEEE-754 boundary |nu| == 5.0 cm^-1 (positive and negative)."""
    at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    at.set_masses([1.0, 1.0])
    mw = MWFrequency(str(tmp_path / "ce1.out"), at)
    mw.verbosity = 0
    lam_5 = (5.0 / HA_AMU_A2_TO_CM1) ** 2
    cands = [lam_5]
    lo = hi = lam_5
    for _ in range(4):
        lo = float(np.nextafter(lo, 0.0))
        hi = float(np.nextafter(hi, np.inf))
        cands.extend([lo, hi])
    hit_exact_pos = hit_exact_neg = False
    for sign in (1.0, -1.0):
        for lam in cands:
            k = 0.5 * sign * lam
            H = np.zeros((6, 6), dtype=np.float64)
            H[0, 0] = H[3, 3] = k
            H[0, 3] = H[3, 0] = -k
            freqs, modes = mw.compute_frequencies(H)
            assert len(freqs) == 3 * len(at)
            assert modes.shape == (3 * len(at), 3 * len(at))
            if any(f == 5.0 for f in freqs):
                hit_exact_pos = True
            if any(f == -5.0 for f in freqs):
                hit_exact_neg = True
    assert hit_exact_pos and hit_exact_neg


def test_invariant_02_frequency_all_exports_only_valid_symbols():
    """CE-2 fixed (frequency.py:__all__): Every symbol in __all__ exists and wildcard import succeeds."""
    assert "Frequency" in freq_mod.__all__
    assert "FrequencyDriver" not in freq_mod.__all__
    for name in freq_mod.__all__:
        assert hasattr(freq_mod, name), f"Missing exported symbol: {name}"
    ns = {}
    exec("from maple.function.dispatcher.frequency.frequency import *", ns)
    assert ns["Frequency"] is Frequency


def test_invariant_03_monatomic_thermo_is_finite_with_zero_rotation(tmp_path):
    """CE-3 fixed (frequency.py:compute_thermo): Monatomic ideal gas has zero rotation and finite G_corr."""
    ar = Atoms("Ar", positions=[[0.0, 0.0, 0.0]])
    mw = MWFrequency(str(tmp_path / "ce3.out"), ar)
    mw.verbosity = 0
    freqs, modes = mw.compute_frequencies(np.zeros((3, 3)))
    assert len(freqs) == 3 and modes.shape == (3, 3)
    thermo = mw.compute_thermo(freqs)
    assert mw._is_linear_molecule() is False
    assert thermo.h_rot_kjmol == 0.0
    assert thermo.s_rot_jmolK == 0.0
    assert math.isfinite(thermo.s_trans_jmolK) and thermo.s_trans_jmolK > 0.0
    assert math.isfinite(thermo.g_correction_kjmol)


def test_invariant_04_long_alkane_classified_nonlinear_and_linear_molecules_linear(tmp_path):
    """CE-4 fixed (frequency.py:_is_linear_molecule): 3D C26H54 is nonlinear while true linear species are linear."""
    coords, syms = [], []
    for i in range(26):
        x = i * 1.26
        y = 0.44 if i % 2 == 0 else -0.44
        coords.append([x, y, 0.0]); syms.append("C")
        sign = 1.0 if i % 2 == 0 else -1.0
        coords.append([x, y + sign * 0.63, 0.89]); syms.append("H")
        coords.append([x, y + sign * 0.63, -0.89]); syms.append("H")
    coords.append([-0.89, -0.44, 0.0]); syms.append("H")
    coords.append([25 * 1.26 + 0.89, 0.44, 0.0]); syms.append("H")
    alkane = Atoms(symbols=syms, positions=coords)

    mw_alk = MWFrequency(str(tmp_path / "ce4_alk.out"), alkane)
    assert md_is_linear(alkane) is False
    assert mw_alk._is_linear_molecule() is False

    h2o = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    assert MWFrequency(str(tmp_path / "ce4_h2o.out"), h2o)._is_linear_molecule() is False

    co2_noisy = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [1.16, 1e-5, 0.0], [-1.16, -1e-5, 0.0]])
    assert MWFrequency(str(tmp_path / "ce4_co2.out"), co2_noisy)._is_linear_molecule() is True

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    assert MWFrequency(str(tmp_path / "ce4_h2.out"), h2)._is_linear_molecule() is True


def test_invariant_05_ilowfreq3_bounded_as_nu_to_zero(tmp_path):
    """CE-5 fixed (frequency.py:compute_thermo): ilowfreq=3 defaults Bav_amuA2=GRIMME_BAV_AMU_A2 so S_vib saturates."""
    h2o = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    mw2 = MWFrequency(str(tmp_path / "ce5_2.out"), h2o, ilowfreq=2, nu_floor_cm1=1e-6)
    mw3 = MWFrequency(str(tmp_path / "ce5_3.out"), h2o, ilowfreq=3, nu_floor_cm1=1e-6)
    assert mw3.Bav_amuA2 == GRIMME_BAV_AMU_A2

    s2_vals = [mw2._grimme_entropy(nu, 298.15, 0.0) for nu in (1e-4, 1e-6, 1e-8)]
    s3_vals = [mw3._free_rotor_entropy(nu, 298.15, getattr(mw3, "Bav_amuA2", None)) for nu in (1e-4, 1e-6, 1e-8)]
    assert abs(s2_vals[-1] - s2_vals[0]) < 0.05
    assert abs(s3_vals[-1] - s3_vals[0]) < 0.05
    # Even explicit None falls back to GRIMME_BAV_AMU_A2 rather than diverging
    assert abs(mw3._free_rotor_entropy(1e-8, 298.15, None) - mw3._free_rotor_entropy(1e-4, 298.15, None)) < 0.05


def test_invariant_06_freq_verbosity_and_verbose_both_propagate(tmp_path):
    """CE-6 fixed (command_control.py vs frequency.py): Both #freq(verbosity=10) and #freq(verbose=10) set verbose=10."""
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

    cc_vty = CommandControl.from_settings(["#model=ani2x", "#freq(verbosity=10)"])
    assert Frequency(str(tmp_path / "ce6_1.out"), at, paras=cc_vty.as_dict()).params.verbose == 10

    cc_v = CommandControl.from_settings(["#model=ani2x", "#freq(verbose=10)"])
    assert Frequency(str(tmp_path / "ce6_2.out"), at, paras=cc_v.as_dict()).params.verbose == 10

    cc_def = CommandControl.from_settings(["#model=ani2x", "#freq"])
    assert Frequency(str(tmp_path / "ce6_3.out"), at, paras=cc_def.as_dict()).params.verbose == 1


def test_invariant_07_calcabc_analytic_hessian_masks_fixatoms_without_correction():
    """CE-7 fixed (calculator_base.py:get_hessian): Analytic Hessian zeroes FixAtoms rows/cols even without additive_correction."""
    raw_eye = np.eye(6)

    class _QuadCalc(CalcABC):
        MODEL_NAMES = ("_ce7_quad",)
        MODEL_ENERGY_UNIT = "hartree"
        SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
        implemented_properties = ["energy", "free_energy", "forces", "hessian"]

        def __init__(self):
            super().__init__()
            self.hessian = "analytic"

        def _calculate(self, atoms_list, properties):
            es, fs = [], []
            for at in atoms_list:
                x = at.get_positions().reshape(-1)
                es.append(0.5 * float(x @ x))
                fs.append((-x).reshape(-1, 3))
            out = {"energy": es}
            if "forces" in properties:
                out["forces"] = fs
            return out

        def _analytic_hessian(self, atoms):
            return raw_eye

    at = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    at.set_constraint(FixAtoms(indices=[0]))
    calc = _QuadCalc()

    calc.hessian = "numerical"
    H_num = calc.get_hessian(at)
    calc.hessian = "analytic"
    H_ana = calc.get_hessian(at)

    assert np.allclose(H_ana[:3, :], 0.0) and np.allclose(H_ana[:, :3], 0.0)
    assert np.allclose(H_ana, H_num, atol=1e-10)
    # Must not mutate caller-owned cached matrix in-place
    assert np.allclose(np.diag(raw_eye), 1.0)


def test_invariant_08_rfo_strictly_descends_on_indefinite_and_hard_case_hessians(tmp_path):
    """CE-8 fixed (RFO.py:_rfo_step_mw): Always shifts below min(0, w_min) on indefinite Hessians (incl. hard case)."""
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    rfo = RFO(at, str(tmp_path / "ce8.out"), paras={"trust_radius_init": 0.2, "verbose": 0})
    H_indef = np.diag([-2.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    # Case 1: Indefinite Hessian with ||s_unc|| <= R -> must level-shift to boundary and descend!
    g_mw = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    s_mw, on_boundary, model_change = rfo._rfo_step_mw(H_indef, g_mw, trust_radius=0.2)
    assert on_boundary is True
    assert np.isclose(np.linalg.norm(s_mw), 0.2, rtol=1e-6)
    assert float(np.dot(g_mw, s_mw)) < 0.0
    assert model_change < 0.0

    # Case 2: Moré-Sorensen hard case (gradient orthogonal to negative-curvature eigenvector)
    g_hard = np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0])
    s_hard, on_b_hard, mc_hard = rfo._rfo_step_mw(H_indef, g_hard, trust_radius=0.2)
    assert on_b_hard is True
    assert np.isclose(np.linalg.norm(s_hard), 0.2, rtol=1e-6)
    assert float(np.dot(g_hard, s_hard)) <= 0.0
    assert mc_hard < 0.0

    # Case 3: Strictly PD Hessian with small Newton step stays interior
    H_pd = np.diag([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    s_pd, on_b_pd, mc_pd = rfo._rfo_step_mw(H_pd, g_mw, trust_radius=0.2)
    assert on_b_pd is False
    assert np.allclose(s_pd, -g_mw / 2.0)
    assert mc_pd < 0.0

    # Case 4: PSD Hessian with rigid-body zero modes avoids drift and stays interior
    H_psd = np.diag([-1e-15, 0.0, 1e-15, 2.0, 2.0, 2.0])
    g_vib = np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.0])
    s_psd, on_b_psd, mc_psd = rfo._rfo_step_mw(H_psd, g_vib, trust_radius=0.2)
    assert on_b_psd is False
    assert np.allclose(s_psd, np.array([0.0, 0.0, 0.0, -0.05, 0.0, 0.0]))
    assert mc_psd < 0.0


def test_invariant_09_npt_vrescale_applies_thermostat_to_full_step_velocity(tmp_path):
    """CE-9 fixed (npt.py:_run_simulation): NPT(thermostat='v-rescale') passes full-step velocity to VRescaleThermostat."""
    class _ConstForceCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            n = len(atoms)
            f = np.zeros((n, 3))
            f[0, 0] = 0.5
            f[1, 0] = -0.5
            self.results = {"energy": 0.0, "forces": f, "stress": np.zeros(6)}

    at = Atoms("H2", positions=[[4.0, 5.0, 5.0], [5.0, 5.0, 5.0]], cell=[10, 10, 10], pbc=True)
    at.calc = _ConstForceCalc()
    out = tmp_path / "ce9.out"; out.write_text("")
    npt = NPT(str(out), at, paras={
        "thermostat": "v-rescale", "barostat": "berendsen", "timestep": 0.5, "steps": 1,
        "temperature": 300.0, "tau_t": 100.0, "log_every": 1, "traj_every": 1, "rst_every": 1,
        "random_seed": 0, "verbose": 0,
    })
    v_init = np.zeros((2, 3))
    seen = {}
    orig_apply = npt.thermostat.apply

    def _spy_apply(vel):
        seen["v_arg"] = vel.copy()
        return orig_apply(vel)

    npt.thermostat.apply = _spy_apply
    npt._run_simulation(v_init, velocity_representation="standard", n_steps=1)
    from maple.function.dispatcher.md.utils import AMU_TO_AU, FS_TO_AU
    f_au = np.array([[0.5, 0, 0], [-0.5, 0, 0]]) * HA_PER_ANG_TO_AU
    m_au = at.get_masses()[:, None] * AMU_TO_AU
    v_full_expected = 1.0 * f_au / m_au * (0.5 * FS_TO_AU)
    assert np.allclose(seen["v_arg"], v_full_expected, rtol=1e-12)


def test_invariant_10_crescale_barostat_rescales_velocities_inversely():
    """CE-10 fixed (crescale.py:apply): Cell/positions scale by mu and velocities scale by 1/mu (Bernetti & Bussi Eq. 8)."""
    class _HighStressCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3)),
                            "stress": np.array([-0.5, -0.5, -0.5, 0.0, 0.0, 0.0])}

    at = Atoms("Ar", positions=[[5, 5, 5]], cell=[10, 10, 10], pbc=True)
    at.calc = _HighStressCalc()
    baro = CRescaleBarostat(at, pressure=1.0, temperature=300.0, tau_p=10.0, timestep=1.0, rng=np.random.default_rng(0))
    v = np.array([[1e-3, -2e-3, 3e-3]])
    v_before = v.copy()
    vol_before = at.get_volume()
    ret = baro.apply(v)
    vol_after = at.get_volume()
    mu = (vol_after / vol_before) ** (1.0 / 3.0)
    assert abs(vol_after - vol_before) / vol_before > 0.1
    assert isinstance(ret, float)
    assert np.allclose(v, v_before / mu, rtol=1e-12)


def test_invariant_11_dcd_writer_writes_valid_charmm_header_and_appends_cleanly(tmp_path):
    """CE-11 fixed (dcd_writer.py): CHARMM ICNTRL layout as read by VMD dcdplugin / MDAnalysis libdcd.

    Header payload (after the 4-byte record marker): "CORD" | NSET +4 | ISTART +8 | NSAVC +12 |
    NSTEP +16 | NAMNF +36 (must be 0) | DELTA +40 (float32, AKMA) | unit-cell flag +44 | version +80.
    """
    akma_fs = 48.88821291
    for is_periodic in (False, True):
        dcd_path = tmp_path / f"traj_{is_periodic}.dcd"
        at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]],
                   cell=[10, 10, 10] if is_periodic else None, pbc=is_periodic)
        with DCDWriter(dcd_path, natoms=2, timestep=0.5, is_periodic=is_periodic, first_step=5, save_interval=2) as w:
            w.write_frame(at, step=7)
            w.write_frame(at, step=9)

        hdr = dcd_path.read_bytes()[4:88]
        assert hdr[0:4] == b"CORD"
        nset, istart, nsavc, nstep = struct.unpack_from("<4i", hdr, 4)
        assert (nset, istart, nsavc, nstep) == (2, 7, 2, 9)
        assert struct.unpack_from("<i", hdr, 36)[0] == 0                       # NAMNF: no fixed atoms
        assert np.isclose(struct.unpack_from("<f", hdr, 40)[0] * akma_fs, 0.5)  # DELTA
        assert struct.unpack_from("<i", hdr, 44)[0] == (1 if is_periodic else 0)
        assert struct.unpack_from("<i", hdr, 80)[0] == 24

        with DCDWriter.open_for_append(dcd_path) as app:
            assert np.isclose(app.timestep, 0.5, rtol=1e-6)
            assert app.is_periodic is is_periodic
            assert (app.istart, app.save_interval, app._nframes) == (7, 2, 2)
            app.write_frame(at, step=11)

        nset2, istart2, _, nstep2 = struct.unpack_from("<4i", dcd_path.read_bytes(), 8)
        assert (nset2, istart2, nstep2) == (3, 7, 11)

    # Before the first frame, the header ISTART guess sits on the save grid (frames at step % NSAVC == 0),
    # so a run that dies before close() still gets correct times after an off-grid restart.
    with DCDWriter(tmp_path / "grid.dcd", natoms=2, first_step=1324, save_interval=100) as w:
        assert w.istart == 1400


def test_invariant_12_uma_default_gpu_cap_respects_own_process_reservation():
    """CE-12 fixed (_uma_calculator.py): Default CUDA cap preserves this process's own reservations."""
    from maple.function.calculator.uma._uma_calculator import UMACalculator, UMA_GPU_DEFAULT_CAP_FRACTION

    gib = 1024 ** 3
    total = 8 * gib

    # Fresh process (0 reserved, 8 GiB free) -> 0.9 * 8 = 7.2 GiB
    assert np.isclose(UMACalculator._resolve_default_gpu_cap_bytes(total, total, 0), UMA_GPU_DEFAULT_CAP_FRACTION * total)

    # Another job uses 4 GiB (0 own reserved, 4 GiB free) -> 0.9 * 4 = 3.6 GiB
    assert np.isclose(UMACalculator._resolve_default_gpu_cap_bytes(4 * gib, total, 0), UMA_GPU_DEFAULT_CAP_FRACTION * 4 * gib)

    # This process already reserved 5 GiB (3 GiB free) -> cap = 5 + 0.9*3 = 7.7 GiB >= 5.0 GiB!
    cap = UMACalculator._resolve_default_gpu_cap_bytes(3 * gib, total, 5 * gib)
    assert cap >= 5 * gib
    assert np.isclose(cap, 5 * gib + UMA_GPU_DEFAULT_CAP_FRACTION * 3 * gib)
    assert cap <= total

    # Mixed: this process reserved 5 GiB, another job uses 2 GiB (1 GiB free) -> cap = 5.9 GiB
    cap_mix = UMACalculator._resolve_default_gpu_cap_bytes(1 * gib, total, 5 * gib)
    assert 5 * gib <= cap_mix < 6 * gib


def test_invariant_13_npt_evaluates_calculator_once_per_step(tmp_path):
    """MD hot-path invariant: NPT evaluates the calculator once per step (not 4x/step)."""
    class _CountingStressCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def __init__(self):
            super().__init__()
            self.calls = 0

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.calls += 1
            n = len(atoms)
            self.results = {"energy": -1.0, "forces": np.zeros((n, 3)), "stress": np.zeros(6)}

    for thermo, baro in (("v-rescale", "c-rescale"), ("langevin", "berendsen")):
        at = Atoms("Ar2", positions=[[2, 2, 2], [6, 6, 6]], cell=[10, 10, 10], pbc=True)
        calc = _CountingStressCalc()
        at.calc = calc
        out = tmp_path / f"npt_{thermo}.out"; out.write_text("")
        n_steps = 10
        npt = NPT(str(out), at, paras={
            "thermostat": thermo, "barostat": baro, "timestep": 0.5, "steps": n_steps,
            "temperature": 300.0, "pressure": 1.0, "log_every": 10, "traj_every": 10,
            "rst_every": 100, "random_seed": 0, "verbose": 0,
        })
        npt.run()
        # 1 initial eval (+1 normalization for langevin) + 1 eval per MD step
        assert calc.calls <= n_steps + 2, f"Expected ~{n_steps + 1} calls for {thermo}+{baro}, got {calc.calls}"


def test_invariant_14_make_neighbors_multi_matches_single_bit_exact():
    """GPU neighbor-list invariant: multi-cutoff single pass matches per-cutoff make_neighbors exactly."""
    import torch
    from ase.build import bulk
    from maple.function.calculator._inputs import make_neighbors, make_neighbors_multi

    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        coord = torch.tensor(cu.positions, dtype=torch.float32, device=dev)
        cell = torch.tensor(cu.cell.array, dtype=torch.float32, device=dev)
        multi = make_neighbors_multi(coord, cell, [4.5, 9.0, 9.0], cell_np=cu.cell.array)
        for rad in (4.5, 9.0):
            nb_s, sh_s = make_neighbors(coord, cell, True, rad)
            nb_m, sh_m = multi[rad]
            assert torch.equal(nb_m, nb_s)
            assert torch.equal(sh_m, sh_s)


def test_invariant_15_dcd_is_readable_by_mdanalysis_with_correct_time_axis_and_cell(tmp_path):
    """External-reader invariant: MDAnalysis (VMD dcdplugin layout) reads frames, times and cells back,
    including a frame appended through the restart path."""
    mda_dcd = pytest.importorskip("MDAnalysis.coordinates.DCD")
    rng = np.random.default_rng(0)
    for is_periodic in (False, True):
        path = tmp_path / f"ext_{is_periodic}.dcd"
        at = Atoms("H2O", positions=[[1.0, 2.0, 3.0], [1.96, 2.0, 3.0], [0.76, 2.93, 3.0]],
                   cell=[12.0, 13.0, 14.0] if is_periodic else None, pbc=is_periodic)
        frames = []
        with DCDWriter(path, natoms=3, timestep=0.5, is_periodic=is_periodic, first_step=0, save_interval=10) as w:
            for k in range(1, 4):
                at.positions = at.positions + rng.normal(scale=0.05, size=(3, 3))
                if is_periodic:
                    at.set_cell(at.cell * 1.01, scale_atoms=True)
                frames.append((at.positions.copy(), at.cell.cellpar()))
                w.write_frame(at, step=10 * k)
        with DCDWriter.open_for_append(path) as app:
            at.positions = at.positions + 0.1
            frames.append((at.positions.copy(), at.cell.cellpar()))
            app.write_frame(at, step=40)

        reader = mda_dcd.DCDReader(str(path))
        assert reader.n_frames == 4
        assert np.isclose(reader.ts.dt, 10 * 0.5 / 1000.0)                 # ps between stored frames
        for k, ts in enumerate(reader):
            assert np.isclose(ts.time, 10 * (k + 1) * 0.5 / 1000.0)        # frame k was stored at step 10(k+1)
            assert np.allclose(ts.positions, frames[k][0], atol=1e-4)
            if is_periodic:
                assert np.allclose(ts.dimensions, frames[k][1], atol=1e-3)
            else:
                assert ts.dimensions is None
        reader.close()


def test_invariant_16_dcd_append_refuses_header_with_nonzero_namnf(tmp_path):
    """Fail-closed: a header with NAMNF != 0 (fixed-atom DCD, or the pre-fix layout that wrote DELTA there)
    cannot be appended to; guessing its frame layout would corrupt the trajectory."""
    path = tmp_path / "legacy.dcd"
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10], pbc=True)
    with DCDWriter(path, natoms=2, timestep=1.0, is_periodic=True) as w:
        w.write_frame(at, step=1)
    raw = bytearray(path.read_bytes())
    raw[4 + 36:4 + 40] = struct.pack("<f", 1.0 / 48.88821291)
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="NAMNF"):
        DCDWriter.open_for_append(path)


class _StiffDiatomicCalc(Calculator):
    """H2-like fluid: harmonic bonds (~4400 cm^-1) and shifted intermolecular LJ under the minimum image.

    MAPLE unit contract: energy Hartree, forces Hartree/Angstrom, stress eV/Angstrom^3.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]
    K_BOND, R0, EPS, SIG, RC = 36.0, 0.74, 0.0030, 2.80, 5.0  # eV/A^2, A, eV, A, A

    def calculate(self, atoms=None, properties=None, system_changes=None):
        super().calculate(atoms, properties, system_changes)
        pos, box = self.atoms.positions, float(self.atoms.cell[0, 0])
        d = pos[None, :, :] - pos[:, None, :]
        d -= box * np.round(d / box)
        iu = np.triu_indices(len(pos), 1)
        dd, r2 = d[iu], (d[iu] ** 2).sum(-1)
        keep = (iu[0] // 2 != iu[1] // 2) & (r2 < self.RC ** 2)
        dd, r2, i, j = dd[keep], r2[keep], iu[0][keep], iu[1][keep]
        sr6, src6 = (self.SIG ** 2 / r2) ** 3, (self.SIG / self.RC) ** 6
        energy = float(np.sum(4.0 * self.EPS * (sr6 * sr6 - sr6 - src6 * src6 + src6)))
        fv = (24.0 * self.EPS * (2.0 * sr6 * sr6 - sr6) / r2)[:, None] * dd   # force on j from i
        forces = np.zeros_like(pos)
        np.add.at(forces, j, fv)
        np.add.at(forces, i, -fv)
        virial = dd.T @ fv
        b = pos[1::2] - pos[0::2]
        b -= box * np.round(b / box)
        r = np.linalg.norm(b, axis=1)
        energy += float(np.sum(0.5 * self.K_BOND * (r - self.R0) ** 2))
        fb = (-self.K_BOND * (r - self.R0) / r)[:, None] * b
        forces[1::2] += fb
        forces[0::2] -= fb
        virial += b.T @ fb
        s = -virial / box ** 3
        self.results = {"energy": energy * EV2HARTREE, "free_energy": energy * EV2HARTREE, "forces": forces * EV2HARTREE,
                        "stress": np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])}


def _stiff_diatomic_fluid(n_mol=64, density=0.030, seed=3):
    box = (n_mol / density) ** (1.0 / 3.0)
    g = int(np.ceil(n_mol ** (1.0 / 3.0)))
    centers = (np.stack(np.meshgrid(*[np.arange(g)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n_mol] + 0.5) * (box / g)
    u = np.random.default_rng(seed).normal(size=(n_mol, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pos = np.empty((2 * n_mol, 3))
    pos[0::2] = centers - 0.5 * _StiffDiatomicCalc.R0 * u
    pos[1::2] = centers + 0.5 * _StiffDiatomicCalc.R0 * u
    return Atoms(f"H{2 * n_mol}", positions=pos, cell=[box] * 3, pbc=True)


@pytest.mark.parametrize("thermostat,barostat", [("v-rescale", "berendsen"), ("v-rescale", "c-rescale"), ("langevin", "c-rescale")])
def test_invariant_17_npt_pressure_estimator_equals_molecular_pressure(tmp_path, thermostat, barostat):
    """NPT invariant: the logged pressure, and the pressure the barostat couples to, equal the molecular
    pressure (COM kinetic term + intermolecular virial) on average.

    Positions advance with the half-step velocity, so the discrete virial theorem gives 2<KE(v_half)> = -<W>
    for each bond. The half-step atomic pressure therefore equals the molecular pressure. The full-step
    atomic pressure reads low by dP = (2/(3V)) (dt^2/8) sum_i <F_i^2>/m_i, about 40 bar here at dt = 1 fs. A
    barostat fed with it holds the true pressure dP above target and over-compresses the box.
    """
    from maple.function.dispatcher.md import logger as logger_mod
    from maple.function.dispatcher.md.utils import AU_TO_FS

    dt, n_steps = 1.0, 1500
    at = _stiff_diatomic_fluid()
    at.calc = _StiffDiatomicCalc()
    out = tmp_path / f"npt_{thermostat}_{barostat}.out"
    out.write_text("")
    paras = {"thermostat": thermostat, "barostat": barostat, "timestep": dt, "steps": n_steps, "temperature": 300.0,
             "pressure": 3000.0, "tau_p": 300.0, "compressibility": 1.0e-4, "log_every": n_steps, "traj_every": n_steps,
             "rst_every": n_steps, "random_seed": 11, "verbose": 0}
    paras.update({"tau_t": 100.0} if thermostat == "v-rescale" else {"friction": 0.01})
    npt = NPT(str(out), at, paras=paras)
    ke_unit = 0.5 * (BOHR_TO_ANGSTROM / AU_TO_FS) ** 2 * AMU_ANG2_PER_FS2_TO_EV  # sum m v^2 [amu au^2] -> KE [eV]

    p_in, p_log, p_mol, full_step_gap = [], [], [], []
    baro_cls, orig_apply, orig_log = type(npt.barostat), type(npt.barostat).apply, logger_mod.MDLogger.log_step

    def spy_apply(self, velocities, *args, **kwargs):
        p = orig_apply(self, velocities, *args, **kwargs)
        p_in.append(float(p))
        return p

    def spy_log(self, *args, **kwargs):
        atoms, v = kwargs["atoms"], kwargs["velocities"]
        vol, m = atoms.get_volume(), atoms.get_masses()
        f_ev = np.asarray(atoms.calc.results["forces"]) / EV2HARTREE
        w_atomic = -vol * float(np.sum(np.asarray(atoms.calc.results["stress"])[:3]))
        box = float(atoms.cell[0, 0])
        b = atoms.positions[1::2] - atoms.positions[0::2]
        b -= box * np.round(b / box)
        m_tot = m[0::2] + m[1::2]
        # Molecular virial: remove sum_i (r_i - R_mol) . F_i, i.e. the intramolecular part.
        w_mol = w_atomic - float(np.sum((-(m[1::2] / m_tot)[:, None] * b) * f_ev[0::2])
                                 + np.sum(((m[0::2] / m_tot)[:, None] * b) * f_ev[1::2]))
        v_com = (m[0::2, None] * v[0::2] + m[1::2, None] * v[1::2]) / m_tot[:, None]
        ke_com = float(np.sum(m_tot[:, None] * v_com * v_com)) * ke_unit
        p_log.append(float(kwargs["pressure"]))
        p_mol.append((2.0 * ke_com + w_mol) / (3.0 * vol) * EV_PER_ANG3_TO_BAR)
        sum_f2_m = float(np.sum((f_ev ** 2).sum(axis=1) / m))
        full_step_gap.append(2.0 * (dt ** 2 / 8.0) * sum_f2_m / AMU_ANG2_PER_FS2_TO_EV / (3.0 * vol) * EV_PER_ANG3_TO_BAR)
        return orig_log(self, *args, **kwargs)

    with patch.object(baro_cls, "apply", spy_apply), patch.object(logger_mod.MDLogger, "log_step", spy_log):
        npt.run()

    assert len(p_in) == len(p_log) == n_steps
    burn = n_steps // 5
    d_p = float(np.mean(full_step_gap[burn:]))
    mol = float(np.mean(p_mol[burn:]))
    assert d_p > 15.0, "toy system must make the full-step kinetic gap detectable"
    assert abs(float(np.mean(p_log[burn:])) - mol) < 0.2 * d_p, (
        f"logged pressure differs from the molecular pressure by {np.mean(p_log[burn:]) - mol:.2f} bar (full-step gap {d_p:.2f} bar)")
    assert abs(float(np.mean(p_in[burn:])) - mol) < 0.2 * d_p, (
        f"barostat couples to a pressure {np.mean(p_in[burn:]) - mol:.2f} bar off the molecular pressure (full-step gap {d_p:.2f} bar)")


def test_invariant_18_npt_dcd_output_tracks_frames_time_and_box(tmp_path):
    """End-to-end: NPT through MDLogger writes a DCD whose frames, time axis and box match the run."""
    mda_dcd = pytest.importorskip("MDAnalysis.coordinates.DCD")
    from maple.function.dispatcher.md import logger as logger_mod

    at = _stiff_diatomic_fluid()
    at.calc = _StiffDiatomicCalc()
    out = tmp_path / "npt_dcd.out"
    out.write_text("")
    npt = NPT(str(out), at, paras={"thermostat": "v-rescale", "barostat": "c-rescale", "timestep": 0.5, "steps": 20,
                                    "temperature": 300.0, "pressure": 3000.0, "tau_p": 100.0, "compressibility": 1.0e-4,
                                    "tau_t": 100.0, "log_every": 5, "traj_every": 5, "traj_format": "dcd",
                                    "rst_every": 100, "random_seed": 3, "verbose": 0})
    boxes, orig_log = {}, logger_mod.MDLogger.log_step

    def spy_log(self, *args, **kwargs):
        boxes[int(kwargs["step"])] = kwargs["atoms"].get_volume() ** (1.0 / 3.0)
        return orig_log(self, *args, **kwargs)

    with patch.object(logger_mod.MDLogger, "log_step", spy_log):
        npt.run()
    dcd = sorted(tmp_path.glob("*.dcd"))
    assert len(dcd) == 1
    reader = mda_dcd.DCDReader(str(dcd[0]))
    assert reader.n_frames == 4
    assert np.isclose(reader.ts.dt, 5 * 0.5 / 1000.0)
    for k, ts in enumerate(reader):
        step = 5 * (k + 1)
        assert np.isclose(ts.time, step * 0.5 / 1000.0)
        assert np.allclose(ts.dimensions[:3], boxes[step], atol=1e-3)
    reader.close()
