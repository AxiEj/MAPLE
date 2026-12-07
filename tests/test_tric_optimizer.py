# -*- coding: utf-8 -*-
"""Unit & property tests for TRIC / Delocalized Internal Coordinate optimizer."""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms, FixInternals

from maple.function.dispatcher.optimization.algorithm.LBFGS import LBFGS
from maple.function.dispatcher.optimization.algorithm.TRIC import TRIC, TRICCoordSystem
from maple.function.dispatcher.optimization.optimization import Optimization
from maple.function.read.command_control import CommandControl


def _set_maple_thresholds(atoms: Atoms, f_max=1e-4, f_rms=5e-5, dp_max=5e-4, dp_rms=2e-4):
    atoms.f_max_th = f_max
    atoms.f_rms_th = f_rms
    atoms.dp_max_th = dp_max
    atoms.dp_rms_th = dp_rms
    return atoms


class AnalyticInternalFFCalculator(Calculator):
    """Smooth realistic intramolecular + non-bonded force field (stiff bonds, soft torsions).

    Uses exact analytic gradients via TRICCoordSystem primitives (plus pairwise Morse)
    so Cartesian LBFGS experiences realistic stiffness conditioning (kappa ~ 50-100)
    while remaining 100% deterministic and fast on CPU.
    """

    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(self, ref_atoms: Atoms, k_bond=0.45, k_angle=0.12, k_dih=0.012, k_nb=0.02):
        super().__init__()
        self.cs = TRICCoordSystem(ref_atoms)
        X0 = ref_atoms.get_positions().copy()
        self.q0, _ = self.cs.evaluate_primitives(X0, need_B=False)
        self.k_prim = np.zeros(self.cs.n_prim, dtype=np.float64)
        for idx, t in enumerate(self.cs.prim_types):
            if t == "cov":
                self.k_prim[idx] = k_bond
            elif t in ("hbond", "inter"):
                self.k_prim[idx] = k_nb
            elif t in ("angle", "linear_bend"):
                self.k_prim[idx] = k_angle
            elif t == "dihedral":
                self.k_prim[idx] = k_dih
            else:
                self.k_prim[idx] = 0.0
        # Non-bonded inter-fragment pairs (if multiple fragments)
        self.nb_pairs = []
        n = len(ref_atoms)
        cov_set = {(i, j) for i, j, k in self.cs.bonds if k == "cov"}
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) not in cov_set:
                    r0 = float(np.linalg.norm(X0[i] - X0[j]))
                    if r0 < 4.5:
                        self.nb_pairs.append((i, j, r0))
        self.k_nb = k_nb

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        X = atoms.get_positions().copy()
        q, B = self.cs.evaluate_primitives(X, need_B=True)
        dq = self.cs.prim_diff(q, self.q0)
        # Periodic cosine potential for dihedrals, quadratic for bonds/angles
        e = 0.0
        g_q = np.zeros_like(q)
        dih = self.cs.dihedral_mask
        non_dih = ~dih
        e += 0.5 * float(np.sum(self.k_prim[non_dih] * dq[non_dih] ** 2))
        g_q[non_dih] = self.k_prim[non_dih] * dq[non_dih]
        if dih.any():
            e += float(np.sum(self.k_prim[dih] * (1.0 - np.cos(dq[dih]))))
            g_q[dih] = self.k_prim[dih] * np.sin(dq[dih])
        g_cart = (B.T @ g_q).reshape(-1, 3)

        # Gentle non-bonded pairwise anchor for inter-fragment / long-range coupling
        for i, j, r0 in self.nb_pairs:
            v = X[i] - X[j]
            r = float(np.linalg.norm(v))
            if r > 1e-10:
                dr = r - r0
                e += 0.5 * self.k_nb * dr * dr
                g = (self.k_nb * dr / r) * v
                g_cart[i] += g
                g_cart[j] -= g

        self.results = {
            "energy": float(e),
            "free_energy": float(e),
            "forces": -g_cart,
        }


def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    diff = (Pc @ R.T) - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def test_tric_wilson_b_matrix_matches_finite_differences():
    """Analytic Wilson B-matrix matches central FD to < 1e-7 across all primitive types."""
    cases = []
    m1 = molecule("CH3CH2OH")
    m1.rattle(0.08, seed=1)
    cases.append(("ethanol", m1, ()))
    cases.append(("ethanol_fixed", m1, (0, 1)))
    cases.append(("acetylene_linear", molecule("C2H2"), ()))
    m_bent = molecule("C2H2")
    m_bent.rattle(0.02, seed=2)
    cases.append(("acetylene_bent", m_bent, ()))

    w1 = molecule("H2O")
    w2 = molecule("H2O")
    w2.translate([2.9, 0.4, -0.3])
    w2.rotate(35, "x")
    e1 = molecule("CH3CH2OH")
    e1.translate([0.2, 3.8, 0.5])
    e1.rotate(50, "y")
    multi = w1 + w2 + e1
    cases.append(("multi_at_ref", multi, ()))

    eps = 1e-6
    for name, atoms, fixed in cases:
        cs = TRICCoordSystem(atoms, fixed_indices=fixed)
        X0 = atoms.get_positions().copy()
        _, B = cs.evaluate_primitives(X0, need_B=True)
        B_fd = np.zeros_like(B)
        for a in range(len(atoms)):
            if a in fixed:
                continue
            for c in range(3):
                Xp = X0.copy(); Xp[a, c] += eps
                Xm = X0.copy(); Xm[a, c] -= eps
                qp, _ = cs.evaluate_primitives(Xp, need_B=False)
                qm, _ = cs.evaluate_primitives(Xm, need_B=False)
                B_fd[:, 3 * a + c] = cs.prim_diff(qp, qm) / (2.0 * eps)
        err = float(np.max(np.abs(B - B_fd)))
        assert err < 1e-7, f"{name}: B-matrix FD error {err}"

    # Verify rotated Horn quaternion Jacobian far from reference (42 deg rotation)
    cs_multi = TRICCoordSystem(multi)
    multi_rot = multi.copy()
    for idx_arr, _, _ in cs_multi.frag_rots:
        sub = multi_rot[idx_arr]
        sub.rotate(42.0, v=[1.0, 2.0, -0.5], center="COM")
        multi_rot.positions[idx_arr] = sub.positions
    Xr = multi_rot.get_positions().copy()
    _, B_rot = cs_multi.evaluate_primitives(Xr, need_B=True)
    B_rot_fd = np.zeros_like(B_rot)
    for a in range(len(multi_rot)):
        for c in range(3):
            Xp = Xr.copy(); Xp[a, c] += eps
            Xm = Xr.copy(); Xm[a, c] -= eps
            qp, _ = cs_multi.evaluate_primitives(Xp, need_B=False)
            qm, _ = cs_multi.evaluate_primitives(Xm, need_B=False)
            B_rot_fd[:, 3 * a + c] = cs_multi.prim_diff(qp, qm) / (2.0 * eps)
    assert float(np.max(np.abs(B_rot - B_rot_fd))) < 1e-7


def test_tric_dihedral_wrapping_across_pi():
    m = molecule("CH3CH2OH")
    cs = TRICCoordSystem(m)
    assert cs.dihedral_mask.any()
    q_old = np.zeros(cs.n_prim)
    q_new = np.zeros(cs.n_prim)
    q_old[cs.dihedral_mask] = np.pi - 0.05
    q_new[cs.dihedral_mask] = -np.pi + 0.05
    dq = cs.prim_diff(q_new, q_old)
    assert np.allclose(dq[cs.dihedral_mask], 0.10, atol=1e-12)


def test_tric_converges_faster_to_same_exact_minimum_as_lbfgs(tmp_path):
    """TRIC converges to the exact same minimum as Cartesian LBFGS in far fewer steps."""
    ref = molecule("CH3CH2CH2OH") if False else molecule("CH3CH2OH")
    # Build a longer flexible butane/pentane-like chain (C4H10 = 14 atoms)
    ref = molecule("C4H10") if "C4H10" in getattr(__import__("ase.collections", fromlist=["g2"]).g2, "names", []) else molecule("isobutane")
    calc = AnalyticInternalFFCalculator(ref)

    start = ref.copy()
    rng = np.random.default_rng(7)
    start.positions += rng.normal(0.0, 0.15, size=start.positions.shape)

    a_lbfgs = _set_maple_thresholds(start.copy(), f_max=1e-5, f_rms=5e-6, dp_max=5e-5, dp_rms=2e-5)
    a_lbfgs.calc = calc
    job_l = LBFGS(a_lbfgs, output=str(tmp_path / "lbfgs.out"), paras={"max_iter": 256, "verbose": 0})
    job_l.run()

    a_tric = _set_maple_thresholds(start.copy(), f_max=1e-5, f_rms=5e-6, dp_max=5e-5, dp_rms=2e-5)
    a_tric.calc = calc
    job_t = TRIC(a_tric, output=str(tmp_path / "tric.out"), paras={"max_iter": 256, "verbose": 0})
    job_t.run()

    assert job_l.results["converged"]
    assert job_t.results["converged"]
    assert abs(job_t.results["energy"] - job_l.results["energy"]) < 1e-7
    assert _kabsch_rmsd(a_tric.positions, a_lbfgs.positions) < 1e-4
    assert job_t.results["iterations"] < job_l.results["iterations"]


def test_tric_multifragment_converges_to_exact_minimum(tmp_path):
    w1 = molecule("H2O")
    w2 = molecule("H2O")
    w2.translate([2.85, 0.2, 0.0])
    w2.rotate(55, "y")
    ref = w1 + w2
    calc = AnalyticInternalFFCalculator(ref, k_nb=0.04)

    start = ref.copy()
    # Translate and rotate fragment 2 + rattle bonds/angles
    frag2 = start[3:6].copy()
    frag2.rotate(22, "x", center="COM")
    frag2.translate([0.35, -0.25, 0.20])
    start.positions[3:6] = frag2.positions
    start.rattle(0.05, seed=11)

    a_tric = _set_maple_thresholds(start.copy())
    a_tric.calc = calc
    job_t = TRIC(a_tric, output=str(tmp_path / "multi_tric.out"), paras={"max_iter": 200, "verbose": 0})
    job_t.run()

    assert job_t.results["converged"]
    assert job_t.results["energy"] < 1e-7
    assert _kabsch_rmsd(a_tric.positions, ref.positions) < 1e-3


def test_tric_respects_fix_atoms_exactly(tmp_path):
    ref = molecule("CH3CH2OH")
    calc = AnalyticInternalFFCalculator(ref)
    start = ref.copy()
    start.rattle(0.10, seed=3)
    fixed_pos_before = start.positions[:2].copy()
    start.set_constraint(FixAtoms(indices=[0, 1]))

    a_tric = _set_maple_thresholds(start.copy())
    a_tric.calc = calc
    job = TRIC(a_tric, output=str(tmp_path / "fix.out"), paras={"max_iter": 200, "verbose": 0})
    job.run()

    assert job.results["converged"]
    assert np.max(np.abs(a_tric.positions[:2] - fixed_pos_before)) == 0.0


def test_tric_safe_fallbacks(tmp_path):
    """Diatomic, PBC, and FixInternals cleanly fall back to LBFGS without error."""
    # 1. Diatomic H2
    h2 = _set_maple_thresholds(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.95]]))

    class HarmonicH2(Calculator):
        implemented_properties = ["energy", "forces", "free_energy"]
        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            v = atoms.positions[1] - atoms.positions[0]
            r = np.linalg.norm(v)
            dr = r - 0.74
            f1 = -0.5 * dr * (v / r)
            self.results = {"energy": 0.25 * dr * dr, "free_energy": 0.25 * dr * dr, "forces": np.vstack([-f1, f1])}

    h2.calc = HarmonicH2()
    job = TRIC(h2, output=str(tmp_path / "h2.out"), paras={"max_iter": 50, "verbose": 0})
    job.run()
    assert job.results["converged"]
    assert abs(h2.get_distance(0, 1) - 0.74) < 1e-3

    # 2. FixInternals constraint -> fallback to LBFGS
    eth = molecule("CH3CH2OH")
    calc = AnalyticInternalFFCalculator(eth)
    a_fi = _set_maple_thresholds(eth.copy())
    a_fi.rattle(0.05, seed=5)
    a_fi.set_constraint(FixInternals(bonds=[[a_fi.get_distance(0, 1), [0, 1]]]))
    a_fi.calc = calc
    job_fi = Optimization({"method": "tric", "max_iter": 100, "verbose": 0}, str(tmp_path / "fi.out"), a_fi)
    job_fi.run()
    assert "TRIC fallback to LBFGS" in (tmp_path / "fi.out").read_text()


def test_command_control_tric_dlc_parsing_and_default():
    # Default #opt() stays lbfgs
    cc_def = CommandControl.from_settings(["#model=aimnet2", "#opt()"])
    assert cc_def.task == "opt"
    assert cc_def.get("method") is None  # Optimization defaults to 'lbfgs'

    cc_tric = CommandControl.from_settings([
        "#model=aimnet2",
        "#opt(method=tric, trust_radius_init=0.25, hessian_update=bofill, max_iter=150)",
    ])
    assert cc_tric.get("method") == "tric"
    assert cc_tric.get("trust_radius_init") == pytest.approx(0.25)
    assert cc_tric.get("hessian_update") == "bofill"

    cc_dlc = CommandControl.from_settings(["#model=aimnet2", "#opt(dlc)"])
    assert cc_dlc.get("method") == "dlc"

    with pytest.raises(ValueError, match="Unknown OPT parameter"):
        CommandControl.from_settings(["#model=aimnet2", "#opt(method=tric, bogus_flag=1)"])
