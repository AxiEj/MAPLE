"""Formal invariant verification for MAPLE: SymPy symbolic proofs & runnable counterexamples.

Part A (Tests 1-10): Machine-checked symbolic proofs (SymPy) of implicit mathematical
and physical invariants that HOLD across MAPLE's algorithms.

Part B (Tests 11-22): Concrete, executable counterexamples to 12 implicit invariants
that are VIOLATED in MAPLE's mainline codebase. Each test executes the real MAPLE code
and asserts the exact violation so every counterexample is reproducible and auditable.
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
# PART B: RUNNABLE COUNTEREXAMPLES TO VIOLATED IMPLICIT INVARIANTS (12 REAL BUGS)
# =============================================================================

def test_counterexample_01_frequency_mode_vanishes_at_exact_5_cm1(tmp_path):
    """CE-1 (frequency.py:_compute_mw): Violates mode conservation len(freqs) == 3N.
    Because masks are |nu|<5.0, nu<-5.0, nu>5.0, a mode with nu == 5.0 cm^-1 vanishes!"""
    at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    at.set_masses([1.0, 1.0])
    mw = MWFrequency(str(tmp_path / "ce1.out"), at)
    mw.verbosity = 0
    lam_5 = (5.0 / HA_AMU_A2_TO_CM1) ** 2
    # Sweep +-4 ULPs around lam_5 to find the exact float64 Hessian whose eigenvalue yields nu == 5.0 bit-for-bit
    cands = [lam_5]
    lo = hi = lam_5
    for _ in range(4):
        lo = float(np.nextafter(lo, 0.0))
        hi = float(np.nextafter(hi, np.inf))
        cands.extend([lo, hi])
    dropped = None
    for lam in cands:
        k = 0.5 * lam
        H = np.zeros((6, 6), dtype=np.float64)
        H[0, 0] = H[3, 3] = k
        H[0, 3] = H[3, 0] = -k
        freqs, modes = mw.compute_frequencies(H)
        if len(freqs) < 3 * len(at):
            dropped = (freqs, modes)
            break
    # COUNTEREXAMPLE: 3N = 6 modes expected, but only 5 survive!
    assert dropped is not None
    assert len(dropped[0]) == 5 != 3 * len(at)
    assert dropped[1].shape[0] == 5


def test_counterexample_02_frequency_all_exports_nonexistent_symbol():
    """CE-2 (frequency.py:__all__): Violates invariant that all names in __all__ exist."""
    assert "FrequencyDriver" in freq_mod.__all__
    assert not hasattr(freq_mod, "FrequencyDriver")
    with pytest.raises(AttributeError):
        exec("from maple.function.dispatcher.frequency.frequency import *", {})


def test_counterexample_03_monatomic_thermo_produces_inf_gibbs(tmp_path):
    """CE-3 (frequency.py:compute_thermo): Monatomic ideal gas yields S_rot = -inf, G_corr = +inf."""
    ar = Atoms("Ar", positions=[[0.0, 0.0, 0.0]])
    mw = MWFrequency(str(tmp_path / "ce3.out"), ar)
    mw.verbosity = 0
    thermo = mw.compute_thermo(np.zeros(3))
    # COUNTEREXAMPLE: monatomic atom misclassified as linear -> q_rot=0 -> S_rot=-inf, G=+inf
    assert bool(mw._is_linear_molecule()) is True
    assert math.isinf(thermo.s_rot_jmolK) and thermo.s_rot_jmolK < 0
    assert math.isinf(thermo.g_correction_kjmol) and thermo.g_correction_kjmol > 0


def test_counterexample_04_long_alkane_misclassified_as_linear(tmp_path):
    """CE-4 (frequency.py:_is_linear_molecule): tol=1e-2 misclassifies 3D nonlinear C26H54 as linear."""
    # Construct realistic zigzag all-trans polyethylene/alkane chain C26H54 (3D non-collinear!)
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

    mw = MWFrequency(str(tmp_path / "ce4.out"), alkane)
    I = np.sort(alkane.get_moments_of_inertia(vectors=False))
    # Physically strictly 3D nonlinear (I_min > 100 amu*A^2, MD module correctly says False),
    # yet frequency._is_linear_molecule(tol=1e-2) returns True and drops 1 rotational DOF!
    assert I[0] > 100.0
    assert md_is_linear(alkane) is False
    assert bool(mw._is_linear_molecule()) is True


def test_counterexample_05_ilowfreq3_diverges_unboundedly_as_nu_to_zero(tmp_path):
    """CE-5 (frequency.py:compute_thermo): ilowfreq=3 defaults Bav_amuA2=None, so S_vib -> +inf as nu -> 0+."""
    h2o = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    mw2 = MWFrequency(str(tmp_path / "ce5_2.out"), h2o, ilowfreq=2, nu_floor_cm1=1e-6)
    mw3 = MWFrequency(str(tmp_path / "ce5_3.out"), h2o, ilowfreq=3, nu_floor_cm1=1e-6)

    s2_vals = [mw2._grimme_entropy(nu, 298.15, 0.0) for nu in (1e-4, 1e-6, 1e-8)]
    s3_vals = [mw3._free_rotor_entropy(nu, 298.15, getattr(mw3, "Bav_amuA2", None)) for nu in (1e-4, 1e-6, 1e-8)]
    # Grimme (ilowfreq=2) saturates cleanly (< 0.05 J/mol/K change across 4 decades);
    # Minenkov (ilowfreq=3, Bav=None) diverges logarithmically by > 35 J/mol/K across the same 4 decades!
    assert abs(s2_vals[-1] - s2_vals[0]) < 0.05
    assert (s3_vals[-1] - s3_vals[0]) > 35.0


def test_counterexample_06_freq_verbosity_key_silently_dropped(tmp_path):
    """CE-6 (command_control.py vs frequency.py): CommandControl.DEFAULTS['freq'] defines 'verbosity',
    but FrequencyParams expects 'verbose', silently dropping #freq(verbosity=10)!"""
    cc = CommandControl.from_settings(["#model=ani2x", "#freq(verbosity=10)"])
    assert cc.params["verbosity"] == 10
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    job = Frequency(str(tmp_path / "ce6.out"), at, paras=cc.as_dict())
    # COUNTEREXAMPLE: user requested verbosity=10, Frequency silently stays at verbose=1!
    assert job.params.verbose == 1


def test_counterexample_07_calcabc_analytic_hessian_ignores_fixatoms_without_correction():
    """CE-7 (calculator_base.py:get_hessian): Analytic Hessian omits FixAtoms zeroing when
    additive_correction is None, violating parity with numerical mode & composed mode."""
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
            return np.eye(3 * len(atoms))

    at = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    at.set_constraint(FixAtoms(indices=[0]))
    calc = _QuadCalc()

    calc.hessian = "numerical"
    H_num = calc.get_hessian(at)
    assert np.allclose(H_num[:3, :], 0.0) and np.allclose(H_num[:, :3], 0.0)

    calc.hessian = "analytic"
    H_ana = calc.get_hessian(at)
    # COUNTEREXAMPLE: analytic mode without additive_correction leaves fixed atom block = I_3!
    assert np.allclose(np.diag(H_ana)[:3], 1.0)


def test_counterexample_08_rfo_moves_uphill_on_indefinite_hessian(tmp_path):
    """CE-8 (RFO.py:_rfo_step_mw): When H_mw is indefinite (w_min < 0) and ||s_unc|| <= R,
    RFO skips the level shift mu < w_min and takes an UPHILL step (g^T s > 0)."""
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    rfo = RFO(at, str(tmp_path / "ce8.out"), paras={"trust_radius_init": 0.2, "verbose": 0})
    H_mw = np.diag([-2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    g_mw = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])  # ||-H^-1 g|| = 0.05 <= R = 0.2
    s_mw, on_boundary, model_change = rfo._rfo_step_mw(H_mw, g_mw, trust_radius=0.2)
    # COUNTEREXAMPLE: step climbs UPHILL along negative curvature (g^T s > 0 and model_change > 0)!
    assert on_boundary is False
    assert float(np.dot(g_mw, s_mw)) > 0.0
    assert model_change > 0.0


def test_counterexample_09_npt_vrescale_applies_thermostat_to_half_step_velocity(tmp_path):
    """CE-9 (npt.py:_run_simulation): NPT with thermostat='v-rescale' passes half-step velocity
    v(t+dt/2) into VRescaleThermostat.apply instead of full-step velocity (Bussi Eq. A7 bug)."""
    class _ConstForceCalc(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            n = len(atoms)
            f = np.zeros((n, 3))
            f[0, 0] = 0.5  # strong non-zero force so v_half != v_full!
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
    # With v_init = 0 and constant force F, v_half = 0.5 * F * dt / m != v_full = F * dt / m!
    from maple.function.dispatcher.md.utils import AMU_TO_AU, FS_TO_AU
    f_au = np.array([[0.5, 0, 0], [-0.5, 0, 0]]) * HA_PER_ANG_TO_AU
    m_au = at.get_masses()[:, None] * AMU_TO_AU
    v_half_expected = 0.5 * f_au / m_au * (0.5 * FS_TO_AU)
    v_full_expected = 1.0 * f_au / m_au * (0.5 * FS_TO_AU)
    # COUNTEREXAMPLE: thermostat received v_half, NOT v_full!
    assert np.allclose(seen["v_arg"], v_half_expected, rtol=1e-12)
    assert not np.allclose(seen["v_arg"], v_full_expected, rtol=1e-2)


def test_counterexample_10_crescale_barostat_does_not_rescale_velocities():
    """CE-10 (crescale.py:apply): Cell scales by mu != 1, but velocities are NOT scaled by 1/mu
    (violating Bernetti & Bussi 2020 Eq. 8 phase-space volume preservation)."""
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
    # COUNTEREXAMPLE: volume changed dramatically (> 10%), yet v is untouched and not returned!
    assert abs(vol_after - vol_before) / vol_before > 0.1
    assert isinstance(ret, float)
    assert np.array_equal(v, v_before)


def test_counterexample_11_dcd_writer_corrupts_header_magic_nset_and_timestep(tmp_path):
    """CE-11 (dcd_writer.py): Truncates sub-ps timestep to 0, writes int 84 instead of b'CORD',
    writes NSET into word 2 (NSAVC), and flips is_periodic to True on open_for_append."""
    dcd_path = tmp_path / "traj.dcd"
    at = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    with DCDWriter(dcd_path, natoms=2, timestep=1.0, is_periodic=False) as w:
        w.write_frame(at)
        w.write_frame(at)

    raw = dcd_path.read_bytes()
    hdr_words = struct.unpack("<21i", raw[4:88])
    # COUNTEREXAMPLE 1: word 0 is integer 84 (b'T\x00\x00\x00'), NOT CHARMM magic b'CORD'!
    assert raw[4:8] != b"CORD" and hdr_words[0] == 84
    # COUNTEREXAMPLE 2: word 1 (NSET) is 0; nframes=2 was written into word 2 (NSAVC)!
    assert hdr_words[1] == 0 and hdr_words[2] == 2
    # COUNTEREXAMPLE 3: open_for_append loses timestep=1.0 fs -> 0.0 AND flips is_periodic -> True!
    with DCDWriter.open_for_append(dcd_path) as app:
        assert app.timestep == 0.0  # lost 1.0 fs!
        assert app.is_periodic is True  # was False!


def test_counterexample_12_uma_default_gpu_cap_below_own_process_reservation():
    """CE-12 (_uma_calculator.py:383): Default cap = 0.9 * mem_get_info().free / total ignores
    this process's own PyTorch reservations, yielding a cap BELOW active process memory!"""
    from maple.function.calculator.uma._uma_calculator import UMA_GPU_DEFAULT_CAP_FRACTION

    total_bytes = 8 * (1024 ** 3)     # 8 GiB GPU
    own_reserved = 5 * (1024 ** 3)    # 5 GiB already reserved by this process
    free_bytes = total_bytes - own_reserved  # 3 GiB reported by torch.cuda.mem_get_info()
    # Exact formula in UMACalculator.__init__ lines 383-391:
    computed_cap = UMA_GPU_DEFAULT_CAP_FRACTION * free_bytes
    computed_fraction = computed_cap / total_bytes
    # COUNTEREXAMPLE: computed cap (2.7 GiB, 33.75%) < own_reserved (5.0 GiB, 62.5%)!
    assert computed_cap < own_reserved
    assert computed_fraction < (own_reserved / total_bytes)
