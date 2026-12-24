"""Property-based and invariant tests for the parmfit subsystem.

Locks down mathematical and structural invariants across Seminario/mSeminario,
mechanics, TorsionFit (global coupling & Fourier bijection), Scan projected &
batched optimizers, ionparams, readparm/outputparm, QMInterface, and MetalAA/NCAA
report helpers so subsequent refactoring and code pruning remain 100% behavior-safe.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator

from maple.function.dispatcher.parmfit.utils import ionparams
from maple.function.dispatcher.parmfit.utils.MetalAA import report as metal_report
from maple.function.dispatcher.parmfit.utils.NCAA import report as ncaa_report
from maple.function.dispatcher.parmfit.utils.QMInterface.gaussian import build_qm_reference_config
from maple.function.dispatcher.parmfit.utils.Scan.batch_optimizer import BatchCGBS, BatchCGWS, BatchLBFGS
from maple.function.dispatcher.parmfit.utils.Scan.optimizer import (
    CGBS,
    CGWS,
    LBFGS,
    clip_step,
    clip_step_by_atom_norm,
    normalize_constraints,
    project_forces,
)
from maple.function.dispatcher.parmfit.utils.Seminario import apply_seminario
from maple.function.dispatcher.parmfit.utils.TorsionFit.basis import (
    build_global_torsion_problem,
    build_local_torsion_problem,
)
from maple.function.dispatcher.parmfit.utils.TorsionFit.config import TorsionFitParams
from maple.function.dispatcher.parmfit.utils.TorsionFit.fit import run_loss_mode
from maple.function.dispatcher.parmfit.utils.TorsionFit.records import TorsionScanData
from maple.function.dispatcher.parmfit.utils.mSeminario import apply_mseminario
from maple.function.dispatcher.parmfit.utils.mechanics import (
    angle_radians,
    build_mm_topology_cache,
    dihedral_radians,
    distance_angstrom,
    evaluate_mm_energy,
)
from maple.function.dispatcher.parmfit.utils.readparm import (
    Angle,
    Bond,
    Dihedral,
    FourierTerm,
    FrcmodDB,
    Mol2Atom,
    Mol2Bond,
    Mol2Topology,
    Nonbond,
    RefinementParameterSet,
)


def _make_chain_paramset(n_atoms: int, types: list[str], bonds, angles, dihedrals, nonbonds) -> RefinementParameterSet:
    m_atoms = [Mol2Atom(i, f"C{i}", types[i - 1], nonbonds[i - 1].charge) for i in range(1, n_atoms + 1)]
    m_bonds = [Mol2Bond(idx, b.atoms[0], b.atoms[1], "1") for idx, b in enumerate(bonds, start=1)]
    adj = {i: set() for i in range(1, n_atoms + 1)}
    for b in bonds:
        adj[b.atoms[0]].add(b.atoms[1])
        adj[b.atoms[1]].add(b.atoms[0])
    mol2 = Mol2Topology(atoms=m_atoms, bonds=m_bonds, id_to_index={i: i - 1 for i in range(1, n_atoms + 1)}, adjacency=adj)
    return RefinementParameterSet(
        mol2=mol2,
        frcmod=FrcmodDB(),
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        impropers=[],
        nonbonds=nonbonds,
        unmatched_bonds=[],
        unmatched_angles=[],
        unmatched_dihedrals=[],
        unmatched_impropers=[],
        unmatched_nonbonds=[],
    )


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


# ---------------------------------------------------------------------------
# 1. Seminario & mSeminario invariants (SO(3), scaling^2, clamping, zero-guard)
# ---------------------------------------------------------------------------

def test_parmfit_seminario_and_mseminario_invariants():
    rng = np.random.default_rng(2026)
    # Bent water-like triatomic
    pos_bent = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    A = rng.normal(size=(9, 9))
    H_spd = (A.T @ A + 0.4 * np.eye(9)) * 0.01

    for fn in (apply_seminario, apply_mseminario):
        b0 = [Bond((1, 2), ("o", "h")), Bond((1, 3), ("o", "h"))]
        a0 = [Angle((2, 1, 3), ("h", "o", "h"))]
        fn(Atoms("OH2", positions=pos_bent), H_spd, b0, a0, vibrational_scaling=1.0)
        assert all(b.kBond >= 0.0 and math.isfinite(b.kBond) for b in b0)
        assert a0[0].kTheta >= 0.0 and math.isfinite(a0[0].kTheta)

        # Scaling law: k scales strictly as vibrational_scaling**2
        scale = 0.95
        b_sc = [Bond((1, 2), ("o", "h")), Bond((1, 3), ("o", "h"))]
        a_sc = [Angle((2, 1, 3), ("h", "o", "h"))]
        fn(Atoms("OH2", positions=pos_bent), H_spd, b_sc, a_sc, vibrational_scaling=scale)
        assert np.isclose(b_sc[0].kBond, b0[0].kBond * scale ** 2, rtol=1e-10)
        assert np.isclose(a_sc[0].kTheta, a0[0].kTheta * scale ** 2, rtol=1e-10)

        # Exact SE(3) invariance on bent molecule
        for _ in range(10):
            R = _random_so3(rng)
            shift = rng.uniform(-5.0, 5.0, size=3)
            R_blk = np.kron(np.eye(3), R)
            br = [Bond((1, 2), ("o", "h")), Bond((1, 3), ("o", "h"))]
            ar = [Angle((2, 1, 3), ("h", "o", "h"))]
            fn(Atoms("OH2", positions=pos_bent @ R.T + shift), R_blk @ H_spd @ R_blk.T, br, ar)
            assert np.isclose(br[0].rEq, b0[0].rEq, atol=1e-12)
            assert np.isclose(br[0].kBond, b0[0].kBond, rtol=1e-8, atol=1e-10)
            assert np.isclose(ar[0].thetaEq, a0[0].thetaEq, atol=1e-12)
            assert np.isclose(ar[0].kTheta, a0[0].kTheta, rtol=1e-8, atol=1e-10)

        # Negative-definite Hessian clamps to 0.0 (never flipped positive by abs())
        # Note: off-diagonal blocks of -H_neg are negative-definite when H has positive off-diagonals
        H_pos_off = np.zeros((9, 9))
        for i in range(3):
            for j in range(3):
                if i != j:
                    H_pos_off[3 * i:3 * i + 3, 3 * j:3 * j + 3] = 0.05 * np.eye(3)
        b_neg = [Bond((1, 2), ("o", "h")), Bond((1, 3), ("o", "h"))]
        a_neg = [Angle((2, 1, 3), ("h", "o", "h"))]
        fn(Atoms("OH2", positions=pos_bent), H_pos_off, b_neg, a_neg)
        assert b_neg[0].kBond == 0.0 and a_neg[0].kTheta == 0.0

        # Zero Hessian never raises ZeroDivisionError
        b_z = [Bond((1, 2), ("o", "h")), Bond((1, 3), ("o", "h"))]
        a_z = [Angle((2, 1, 3), ("h", "o", "h"))]
        fn(Atoms("OH2", positions=pos_bent), np.zeros((9, 9)), b_z, a_z)
        assert b_z[0].kBond == 0.0 and a_z[0].kTheta == 0.0

        # Wrong Hessian shape fails loudly
        with pytest.raises(ValueError, match="shape"):
            fn(Atoms("OH2", positions=pos_bent), np.zeros((6, 6)), b_z, a_z)


# ---------------------------------------------------------------------------
# 2. Mechanics SE(3) geometry & MM energy decomposition invariants
# ---------------------------------------------------------------------------

def test_parmfit_mechanics_se3_and_energy_invariants():
    rng = np.random.default_rng(123)
    pos = np.array([
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [2.2, 1.3, 0.2],
        [3.5, 1.1, 1.0],
    ])
    d0 = distance_angstrom(pos, 1, 2)
    a0 = angle_radians(pos, 1, 2, 3)
    t0 = dihedral_radians(pos, 1, 2, 3, 4)

    for _ in range(15):
        R = _random_so3(rng)
        sh = rng.uniform(-10.0, 10.0, size=3)
        p_rot = pos @ R.T + sh
        assert np.isclose(distance_angstrom(p_rot, 1, 2), d0, atol=1e-12)
        assert np.isclose(angle_radians(p_rot, 1, 2, 3), a0, atol=1e-12)
        assert np.isclose(dihedral_radians(p_rot, 1, 2, 3, 4), t0, atol=1e-12)

    # Mirror reflection flips dihedral sign while preserving distances & angles
    p_mir = pos.copy()
    p_mir[:, 2] *= -1.0
    assert np.isclose(distance_angstrom(p_mir, 1, 2), d0, atol=1e-12)
    assert np.isclose(angle_radians(p_mir, 1, 2, 3), a0, atol=1e-12)
    assert np.isclose(dihedral_radians(p_mir, 1, 2, 3, 4), -t0, atol=1e-12)

    # MM energy: total == exact sum of components and strictly SE(3)-invariant
    pset = _make_chain_paramset(
        4,
        ["c", "c", "c", "c"],
        bonds=[Bond((1, 2), ("c", "c"), kBond=300.0, rEq=1.52), Bond((2, 3), ("c", "c"), kBond=300.0, rEq=1.52), Bond((3, 4), ("c", "c"), kBond=300.0, rEq=1.52)],
        angles=[Angle((1, 2, 3), ("c", "c", "c"), kTheta=50.0, thetaEq=1.91), Angle((2, 3, 4), ("c", "c", "c"), kTheta=50.0, thetaEq=1.91)],
        dihedrals=[Dihedral((1, 2, 3, 4), ("c", "c", "c", "c"), terms=[FourierTerm(1.2, 3.0, 0.0), FourierTerm(0.4, 1.0, math.pi)])],
        nonbonds=[Nonbond(i, "c", charge=(-0.1 if i % 2 else 0.1), rmin_half=1.9, epsilon=0.1) for i in range(1, 5)],
    )
    cache = build_mm_topology_cache(pset)
    e0 = evaluate_mm_energy(Atoms("C4", positions=pos), pset, topology_cache=cache)
    assert np.isclose(e0.total, e0.bond + e0.angle + e0.proper + e0.improper + e0.vdw + e0.elec, atol=1e-12)
    R = _random_so3(rng)
    e_rot = evaluate_mm_energy(Atoms("C4", positions=pos @ R.T + np.array([3.0, -2.0, 7.0])), pset, topology_cache=cache)
    assert np.isclose(e_rot.total, e0.total, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. TorsionFit global cross-scan coupling & Stage-1 consistency (cfc99fdc)
# ---------------------------------------------------------------------------

def _make_pentane_chain(phi1: float, phi2: float) -> np.ndarray:
    """5-atom chain with controlled central dihedrals (1-2-3-4)=phi1 and (2-3-4-5)=phi2."""
    r = 1.52
    th = math.radians(111.0)
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([r, 0.0, 0.0])
    p3 = p2 + r * np.array([-math.cos(th), math.sin(th), 0.0])

    def _place(a, b, c, dihedral):
        bc = c - b
        bc /= np.linalg.norm(bc)
        n = np.cross(b - a, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        # place d at distance r, angle th with cb, dihedral around bc
        d_vec = -math.cos(th) * bc + math.sin(th) * (math.cos(dihedral) * m + math.sin(dihedral) * n)
        return c + r * d_vec

    p4 = _place(p1, p2, p3, phi1)
    p5 = _place(p2, p3, p4, phi2)
    return np.vstack([p1, p2, p3, p4, p5])


def test_parmfit_torsionfit_global_coupling_and_stage1_report_consistency():
    """Commit cfc99fdc: global TorsionFit couples every group to every scan, and Stage 1 matches export."""
    grid_deg = np.linspace(-180.0, 150.0, 12)
    # Scan A rotates bond (2,3) while bond (3,4) also relaxes subtly with phi1
    coords_a = [_make_pentane_chain(math.radians(a), math.radians(60.0 + 25.0 * math.sin(math.radians(a)))) for a in grid_deg]
    # Scan B rotates bond (3,4) while bond (2,3) also relaxes subtly with phi2
    coords_b = [_make_pentane_chain(math.radians(-60.0 + 25.0 * math.cos(math.radians(b))), math.radians(b)) for b in grid_deg]

    base_atoms = Atoms("C5", positions=coords_a[0])
    bonds = [Bond((i, i + 1), (f"c{i}", f"c{i+1}"), kBond=300.0, rEq=1.52) for i in range(1, 5)]
    angles = [Angle((i, i + 1, i + 2), (f"c{i}", f"c{i+1}", f"c{i+2}"), kTheta=50.0, thetaEq=math.radians(111.0)) for i in range(1, 4)]
    dihedrals = [
        Dihedral((1, 2, 3, 4), ("c1", "c2", "c3", "c4"), terms=[FourierTerm(0.3, 3.0, 0.0)]),
        Dihedral((2, 3, 4, 5), ("c2", "c3", "c4", "c5"), terms=[FourierTerm(0.2, 3.0, 0.0)]),
    ]
    nonbonds = [Nonbond(i, f"c{i}", charge=0.0, rmin_half=1.9, epsilon=0.05) for i in range(1, 6)]
    pset = _make_chain_paramset(5, [f"c{i}" for i in range(1, 6)], bonds=bonds, angles=angles, dihedrals=dihedrals, nonbonds=nonbonds)
    cache = build_mm_topology_cache(pset)

    # Synthetic "QM" target generated from known true torsion parameters on BOTH bonds simultaneously
    pset_true = _make_chain_paramset(
        5,
        [f"c{i}" for i in range(1, 6)],
        bonds=bonds,
        angles=angles,
        dihedrals=[
            Dihedral((1, 2, 3, 4), ("c1", "c2", "c3", "c4"), terms=[FourierTerm(1.1, 1.0, 0.0), FourierTerm(0.6, 3.0, 0.0)]),
            Dihedral((2, 3, 4, 5), ("c2", "c3", "c4", "c5"), terms=[FourierTerm(0.9, 2.0, math.pi), FourierTerm(0.5, 3.0, 0.0)]),
        ],
        nonbonds=nonbonds,
    )
    frames_a = [Atoms("C5", positions=x) for x in coords_a]
    frames_b = [Atoms("C5", positions=x) for x in coords_b]
    qm_a = np.array([evaluate_mm_energy(f, pset_true, topology_cache=cache).total for f in frames_a])
    qm_b = np.array([evaluate_mm_energy(f, pset_true, topology_cache=cache).total for f in frames_b])
    ref_a = int(np.argmin(qm_a))
    ref_b = int(np.argmin(qm_b))

    scan_a = TorsionScanData(
        angles_deg=grid_deg,
        qm_hartree=qm_a / 627.509474,
        qm_kcal=qm_a,
        frames=frames_a,
        source_path="scan_a.xyz",
        ref_idx=ref_a,
        qm_rel=qm_a - qm_a[ref_a],
    )
    scan_b = TorsionScanData(
        angles_deg=grid_deg,
        qm_hartree=qm_b / 627.509474,
        qm_kcal=qm_b,
        frames=frames_b,
        source_path="scan_b.xyz",
        ref_idx=ref_b,
        qm_rel=qm_b - qm_b[ref_b],
    )
    scan_map = {(2, 3): scan_a, (3, 4): scan_b}
    xyz_map = {(2, 3): "scan_a.xyz", (3, 4): "scan_b.xyz"}

    # 1. Global design matrices MUST have non-zero cross-coupling blocks (group B on scan A, group A on scan B)
    prob = build_global_torsion_problem(pset, [(2, 3), (3, 4)], scan_map, topology_cache=cache, typed_shared=True)
    b0_s, b0_e = prob.block_slices[(2, 3)]
    b1_s, b1_e = prob.block_slices[(3, 4)]
    assert np.linalg.norm(prob.centered_cos_basis_map[(2, 3)][:, b1_s:b1_e]) > 1e-3, "Group (3,4) must couple into scan (2,3)!"
    assert np.linalg.norm(prob.centered_cos_basis_map[(3, 4)][:, b0_s:b0_e]) > 1e-3, "Group (2,3) must couple into scan (3,4)!"

    # 2. End-to-end workflow: Stage 1 reported fitted MM curves must match the combined exported Stage 1 paramset!
    wf = run_loss_mode(
        base_paramset=pset,
        torsion_bonds=[(2, 3), (3, 4)],
        scan_data_map=scan_map,
        scan_xyz_map=xyz_map,
        params=TorsionFitParams(refine_rounds=1, refine_max_iter=15),
    )
    s1_cache = build_mm_topology_cache(wf.stage1_paramset)
    for rep in wf.fit_reports:
        sc = scan_map[rep.torsion_bond]
        mm_actual = np.array([evaluate_mm_energy(f, wf.stage1_paramset, topology_cache=s1_cache).total for f in sc.frames])
        mm_actual -= mm_actual[int(sc.ref_idx)]
        assert np.allclose(rep.curves.mm_stage1_rel, mm_actual, atol=1e-8)


# ---------------------------------------------------------------------------
# 4. Scan projected force constraints & batch optimizer equivalence
# ---------------------------------------------------------------------------

def test_parmfit_scan_project_forces_and_batch_optimizer_equivalence(tmp_path):
    rng = np.random.default_rng(77)
    # 1. Force projection orthogonality for bond, angle, and torsion constraints
    for _ in range(15):
        pos = np.array([
            [0.0, 0.0, 0.0],
            [1.5, 0.1, -0.1],
            [2.3, 1.3, 0.2],
            [3.6, 1.0, 1.1],
        ]) + rng.normal(scale=0.1, size=(4, 3))
        f = rng.normal(size=(4, 3))
        # Bond constraint (1, 2) (1-based)
        fb = project_forces(pos, f, normalize_constraints(bond_constraints=[(1, 2)]))
        u01 = (pos[1] - pos[0]) / np.linalg.norm(pos[1] - pos[0])
        assert abs(float(np.dot(fb[1] - fb[0], u01))) < 1e-11
        # Angle constraint (1, 2, 3): finite-difference directional derivative of angle along projected force == 0
        fa = project_forces(pos, f, normalize_constraints(angle_constraints=[(1, 2, 3)]))
        eps = 1e-6
        da = (angle_radians(pos + eps * fa, 1, 2, 3) - angle_radians(pos - eps * fa, 1, 2, 3)) / (2 * eps)
        assert abs(da) < 1e-6
        # Torsion constraint (1, 2, 3, 4)
        ft = project_forces(pos, f, normalize_constraints(torsion_constraints=[(1, 2, 3, 4)]))
        dt = (dihedral_radians(pos + eps * ft, 1, 2, 3, 4) - dihedral_radians(pos - eps * ft, 1, 2, 3, 4)) / (2 * eps)
        assert abs(dt) < 1e-5

    # Step clipping invariants
    step = np.array([[2.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    assert np.isclose(np.max(np.abs(clip_step(step, 0.5))), 0.5)
    assert np.isclose(np.max(np.linalg.norm(clip_step_by_atom_norm(step, 0.5), axis=1)), 0.5)

    # 2. BatchLBFGS / BatchCGBS / BatchCGWS converge to identical energy as serial LBFGS / CGBS / CGWS
    ref_pos = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])

    class _MorseH2(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            d = atoms.positions[1] - atoms.positions[0]
            r = float(np.linalg.norm(d))
            de, a, r0 = 0.17, 1.9, 0.74
            ex = math.exp(-a * (r - r0))
            e = de * (1.0 - ex) ** 2
            dedr = 2.0 * de * a * (1.0 - ex) * ex
            f1 = -dedr * (d / max(r, 1e-12))
            self.results = {"energy": e, "free_energy": e, "forces": np.vstack([-f1, f1])}

    starts = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]]),
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.60, 0.1, 0.0]]),
    ]
    for s in starts:
        s.f_max_th, s.f_rms_th, s.dp_max_th, s.dp_rms_th = 2.85e-3, 1.90e-3, 3.15e-3, 2.10e-3
    for opt_cls, batch_cls in ((LBFGS, BatchLBFGS), (CGBS, BatchCGBS), (CGWS, BatchCGWS)):
        serial_e = []
        for idx, s in enumerate(starts):
            a = s.copy()
            a.f_max_th, a.f_rms_th, a.dp_max_th, a.dp_rms_th = s.f_max_th, s.f_rms_th, s.dp_max_th, s.dp_rms_th
            a.calc = _MorseH2()
            o = opt_cls(a, str(tmp_path / f"s_{opt_cls.__name__}_{idx}.out"), paras={"max_iter": 80, "write_traj": False, "verbose": 0})
            o.run()
            serial_e.append(float(a.get_potential_energy()))
        batch_opts = []
        for idx, s in enumerate(starts):
            a = s.copy()
            a.f_max_th, a.f_rms_th, a.dp_max_th, a.dp_rms_th = s.f_max_th, s.f_rms_th, s.dp_max_th, s.dp_rms_th
            a.calc = _MorseH2()
            batch_opts.append(opt_cls(a, str(tmp_path / f"b_{opt_cls.__name__}_{idx}.out"), paras={"max_iter": 80, "write_traj": False, "verbose": 0}))
        b = batch_cls(batch_opts)
        b.run()
        assert np.allclose(b.energies, serial_e, atol=1e-7)
        if opt_cls is LBFGS:
            assert all(bool(c) for c in b.converged) and np.all(b.energies < 1e-6)
        else:
            assert np.all(b.energies < 1e-2)


# ---------------------------------------------------------------------------
# 5. Ion parameters, QMInterface config, and MetalAA/NCAA report invariants
# ---------------------------------------------------------------------------

def test_parmfit_ionparams_qminterface_and_report_helpers(tmp_path):
    # Ion LJ table completeness across water models
    for wat in ("tip3p", "spce", "tip4pew", "opc"):
        assert wat in ionparams.ION_LJ_BY_WAT_FF
        assert ionparams.ION_LJ_BY_WAT_FF[wat]["Zn2"] > 1.0
        assert ionparams.ION_LJ_BY_WAT_FF[wat]["Fe2"] > 1.0
        assert ionparams.ION_LJ_BY_WAT_FF[wat]["Mg2"] > 1.0

    # QMInterface config validation
    cfg = build_qm_reference_config({"iqm": True, "qm_engine": "orca", "opt_level": "B3LYP/def2-SVP", "qm_mode": 2})
    assert cfg.iqm is True and cfg.qm_engine == "orca" and cfg.qm_mode == 2
    with pytest.raises(ValueError, match="METHOD/BASIS"):
        build_qm_reference_config({"iqm": True, "opt_level": "B3LYP"})
    with pytest.raises(ValueError, match="qm_mode"):
        build_qm_reference_config({"qm_mode": 9})

    # MetalAA & NCAA report parsers agree on tleap summary & formatting helpers
    tleap_log = tmp_path / "tleap.log"
    tleap_log.write_text("Checking Unit.\nExiting LEaP: Errors = 1; Warnings = 3; Notes = 2.\n")
    for mod in (metal_report, ncaa_report):
        parsed = mod._parse_tleap_summary(str(tleap_log))
        assert (parsed.status, parsed.errors, parsed.warnings, parsed.notes) == ("executed", 1, 3, 2)
        assert mod._deduped(["a", "b", "a", "", "c"]) == ["a", "b", "c"]
        assert "m" in mod._duration(125.0) or "s" in mod._duration(125.0)
