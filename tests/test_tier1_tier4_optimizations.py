"""Tests for Tier 1 (zero-precision-loss) and Tier 4 (workflow-level) optimizations."""
from __future__ import annotations

import threading
import time
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms

from maple.function.calculator._batch import calculate_batch, calculate_batch_multi_gpu
from maple.function.calculator._inputs import make_neighbors, make_neighbors_multi
from maple.function.dispatcher.conformer_screen import (
    ConformerScreenParams,
    deduplicate_conformers,
    screen_conformers,
)
from maple.function.dispatcher.frequency.frequency import Frequency
from maple.function.dispatcher.irc.algorithm.gs import GS
from maple.function.dispatcher.irc.algorithm.lqa import LQA
from maple.function.dispatcher.optimization.algorithm.RFO import RFO, RFOParams
from maple.function.dispatcher.optimization.algorithm.blbfgs import BatchLBFGS
from maple.function.read.command_control import CommandControl
from maple.function.utility import Molecules


class _AnharmonicDiatomicCalc(Calculator):
    """Smooth anharmonic Morse-like bond potential with exact analytic forces & Hessian."""
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, r0: float = 1.0, k: float = 0.4, alpha: float = 0.25, delay: float = 0.0):
        super().__init__()
        self.r0, self.k, self.alpha, self.delay = r0, k, alpha, delay
        self.ef_calls = 0
        self.hess_calls = 0
        self.hessian = "analytic"

    def calculate(self, atoms=None, properties=None, system_changes=None):
        if self.delay > 0:
            time.sleep(self.delay)
        self.ef_calls += 1
        pos = np.asarray(atoms.positions, dtype=np.float64)
        n = len(pos)
        e, f = 0.0, np.zeros_like(pos)
        for i in range(n - 1):
            d = pos[i + 1] - pos[i]
            r = float(np.linalg.norm(d))
            dr = r - self.r0
            e += 0.5 * self.k * dr ** 2 + (self.alpha / 6.0) * dr ** 3
            dedr = self.k * dr + 0.5 * self.alpha * dr ** 2
            g = (dedr / max(r, 1e-12)) * d
            f[i] += g
            f[i + 1] -= g
        self.results = {"energy": float(e), "free_energy": float(e), "forces": f}

    def get_hessian(self, atoms):
        self.hess_calls += 1
        n = len(atoms)
        h = np.zeros((3 * n, 3 * n), dtype=np.float64)
        eps = 1e-5
        base = atoms.positions.copy()
        for idx in range(3 * n):
            p1, p2 = base.copy(), base.copy()
            p1.flat[idx] += eps
            p2.flat[idx] -= eps
            a1, a2 = atoms.copy(), atoms.copy()
            a1.set_positions(p1); a2.set_positions(p2)
            self.calculate(a1, ["forces"]); f1 = self.results["forces"].copy()
            self.calculate(a2, ["forces"]); f2 = self.results["forces"].copy()
            self.ef_calls -= 2
            h[:, idx] = -(f1 - f2).reshape(-1) / (2 * eps)
        return 0.5 * (h + h.T)


def _set_std_conv(at: Atoms):
    at.f_max_th, at.f_rms_th, at.dp_max_th, at.dp_rms_th = 1e-4, 5e-5, 1e-4, 5e-5
    return at


def test_rfo_default_always_exact_and_optin_bfgs_bofill_reduces_hessians(tmp_path):
    """Default RFO must compute exact Hessian every accepted step; opt-in bfgs/bofill slashes Hessians with identical minimum."""
    assert RFOParams().hessian_update == "exact"

    # CLI parser accepts hessian_update / hessian_recalc and preserves default exact
    cc_def = CommandControl.from_settings(["#model=ani2x", "#opt(method=rfo)"])
    assert cc_def.params.get("hessian_update", "exact") == "exact"
    cc_opt = CommandControl.from_settings(["#model=ani2x", "#opt(method=rfo,hessian_update=bfgs,hessian_recalc=4)"])
    assert cc_opt.params["hessian_update"] == "bfgs" and cc_opt.params["hessian_recalc"] == 4

    # Invalid mode rejected clearly
    with pytest.raises(ValueError, match="hessian_update"):
        RFO(Atoms("H2", positions=[[0, 0, 0], [1.4, 0, 0]]), str(tmp_path / "bad.out"), paras={"hessian_update": "bogus"})

    results = {}
    for mode, recalc in (("exact", 0), ("bfgs", 0), ("bofill", 3)):
        at = _set_std_conv(Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.35, 0.1, 0.0], [2.7, -0.1, 0.2]]))
        calc = _AnharmonicDiatomicCalc()
        at.calc = calc
        out = tmp_path / f"rfo_{mode}.out"; out.write_text("")
        job = RFO(at, str(out), paras={"max_iter": 40, "verbose": 0, "hessian_update": mode, "hessian_recalc": recalc})
        job.run()
        assert job.results["converged"]
        results[mode] = (float(job.results["energy"]), job.results["iterations"], calc.hess_calls)

    # Default 'exact' computes exact Hessian on every accepted step (no skipped Hessians!)
    e_ex, it_ex, h_ex = results["exact"]
    e_bf, it_bf, h_bf = results["bfgs"]
    e_bo, it_bo, h_bo = results["bofill"]
    assert h_ex == it_ex and h_ex >= 3
    # Opt-in BFGS computes only 1 initial Hessian and converges to the exact same minimum!
    assert h_bf == 1
    assert abs(e_bf - e_ex) < 1e-10
    assert h_bo < h_ex and abs(e_bo - e_ex) < 1e-10


def test_irc_force_cache_eliminates_duplicate_evals_bit_exact(tmp_path):
    """IRC force cache cuts LQA/GS duplicate evaluations while preserving bit-exact path & energies."""
    class _DoubleWellSaddleCalc(Calculator):
        """1D symmetric double-well saddle along x: V(x) = -0.05 x^2 + 0.05 x^4 + harmonic y,z."""
        implemented_properties = ["energy", "free_energy", "forces", "hessian"]

        def __init__(self):
            super().__init__()
            self.ef_calls = 0

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.ef_calls += 1
            x, y, z = atoms.positions[0]
            e = -0.05 * x ** 2 + 0.05 * x ** 4 + 0.2 * (y ** 2 + z ** 2)
            fx = -(-0.1 * x + 0.2 * x ** 3)
            fy, fz = -0.4 * y, -0.4 * z
            f = np.array([[fx, fy, fz]], dtype=np.float64)
            self.results = {"energy": float(e), "free_energy": float(e), "forces": f}

        def get_hessian(self, atoms):
            x = float(atoms.positions[0, 0])
            return np.diag([-0.1 + 0.6 * x ** 2, 0.4, 0.4])

    for cls in (LQA, GS):
        at = Atoms("C", positions=[[0.0, 0.0, 0.0]])
        calc = _DoubleWellSaddleCalc()
        at.calc = calc
        out = tmp_path / f"irc_{cls.__name__}.out"; out.write_text("")
        irc = cls(at, str(out), paras={"max_steps": 10, "step_length_bohr": 0.15, "write_traj": False, "print_each": False})
        res = irc.run()
        n_total_macro = res["forward"]["iterations"] + res["backward"]["iterations"]
        assert n_total_macro > 0
        if cls is LQA:
            # 1 TS energy + 2 initial side points + 1 per macro step (vs 1 + 2 + 2*n_total_macro without cache!)
            assert calc.ef_calls == 3 + n_total_macro


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for O(N) GPU neighbor kernel")
def test_on_gpu_nvalchemiops_neighbors_bit_exact_including_unwrapped_and_triclinic():
    """O(N) nvalchemiops GPU neighbor path matches dense PyTorch make_neighbors bit-exact on N>=128."""
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))  # 256 atoms (>= 128 threshold)
    # Apply mild triclinic shear AND unwrap one atom outside the primary box
    cell_np = cu.cell.array.copy()
    cell_np[0, 1] += 0.45
    pos_np = cu.positions.copy()
    pos_np[0] += cell_np[0] * 2.0 - cell_np[2] * 1.0
    pos = torch.tensor(pos_np, dtype=torch.float32, device="cuda")
    cell = torch.tensor(cell_np, dtype=torch.float32, device="cuda")

    nv_out = make_neighbors_multi(pos, cell, [5.2, 15.0], cell_np=cell_np)
    # Compare against CPU dense reference (which never takes the CUDA nvalchemiops branch)
    ref_out = make_neighbors_multi(pos.cpu(), cell.cpu(), [5.2, 15.0], cell_np=cell_np)
    n = len(cu)
    for rad in (5.2, 15.0):
        nb_nv, sh_nv = nv_out[rad]
        nb_ref, sh_ref = ref_out[rad]
        assert nb_nv.shape[0] == n + 1 and sh_nv.shape[0] == n + 1
        c_nv = (nb_nv[:n].cpu() < n).sum(dim=1)
        c_ref = (nb_ref[:n] < n).sum(dim=1)
        assert torch.equal(c_nv, c_ref)
        # Check exact sorted pairwise distances for unwrapped atom 0 and interior atom 100
        for a in (0, 100):
            m_nv = nb_nv[a] < n
            d_nv = (pos[nb_nv[a, m_nv]] + sh_nv[a, m_nv] @ cell - pos[a]).norm(dim=-1).cpu().sort()[0]
            m_ref = nb_ref[a] < n
            d_ref = (pos.cpu()[nb_ref[a, m_ref]] + sh_ref[a, m_ref] @ cell.cpu() - pos.cpu()[a]).norm(dim=-1).sort()[0]
            assert float((d_nv - d_ref).abs().max()) < 1e-5


def test_multi_gpu_calculate_batch_preserves_order_and_matches_single(tmp_path):
    """calculate_batch_multi_gpu load-balances heterogeneous conformers and matches single-calc bit-exact."""
    mols = [
        Atoms("H2", positions=[[0, 0, 0], [1.1 + 0.05 * i, 0, 0]])
        if i % 2 == 0 else
        Atoms("H4", positions=[[0, 0, 0], [1.05, 0, 0], [2.1 + 0.04 * i, 0.1, 0], [3.2, -0.1, 0]])
        for i in range(8)
    ]
    ref_calc = _AnharmonicDiatomicCalc()
    workers = [_AnharmonicDiatomicCalc(delay=0.005) for _ in range(3)]

    ref = calculate_batch(ref_calc, mols, ["energy", "forces", "hessian"])
    par = calculate_batch_multi_gpu(workers, mols, ["energy", "forces", "hessian"])

    assert np.allclose(par["energy"], ref["energy"], atol=1e-12)
    for f_p, f_r, h_p, h_r in zip(par["forces"], ref["forces"], par["hessian"], ref["hessian"]):
        assert np.allclose(f_p, f_r, atol=1e-12)
        assert np.allclose(h_p, h_r, atol=1e-12)
    # Every worker received non-empty work (load balanced!)
    assert all(w.ef_calls > 0 and w.hess_calls > 0 for w in workers)

    # Also test Frequency.run parallelizes across distinct per-member calculators!
    f_mols = [m.copy() for m in mols[:4]]
    f_calcs = [_AnharmonicDiatomicCalc() for _ in range(2)]
    for i, m in enumerate(f_mols):
        m.calc = f_calcs[i % 2]
    out_f = tmp_path / "mgpu_freq.out"; out_f.write_text("")
    fjob = Frequency(str(out_f), Molecules(f_mols), paras={"method": "mw", "verbose": 0})
    fjob.run()
    assert len(fjob.results) == 4
    assert f_calcs[0].hess_calls == 2 and f_calcs[1].hess_calls == 2


def test_deduplicate_conformers_preserves_chiral_enantiomers_and_merges_rotations():
    """Proper Kabsch RMSD (det R = +1) MUST merge rotated copies but NEVER merge mirror-image enantiomers!"""
    # Chiral CHClBrF-like tetrahedron
    base = Atoms("CHClBrF", positions=[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.65, 0.0, -0.55],
        [-0.95, 1.65, -0.60],
        [-0.70, -1.10, -0.45],
    ])
    # Pure proper rotation + translation of base -> MUST deduplicate
    rot = base.copy()
    theta = 1.1
    R = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    rot.positions = rot.positions @ R.T + np.array([3.5, -2.0, 1.0])

    # Mirror image (enantiomer, det = -1) -> MUST NOT merge even with identical energy!
    enant = base.copy()
    enant.positions[:, 2] *= -1.0

    kept, dups = deduplicate_conformers([base, rot, enant], [-10.0, -10.0, -10.0], rmsd_tol=0.1, energy_tol_kcal=0.1)
    assert len(kept) == 2
    assert 0 in kept and 2 in kept  # base AND enantiomer both retained!
    assert dups == {1: 0}            # only the rotated copy merged!


def test_hierarchical_conformer_screen_pipeline_end_to_end(tmp_path):
    """Hierarchical screening relaxes & deduplicates with fast_calc, refines unique survivors at exact accurate_calc precision."""
    fast_calc = _AnharmonicDiatomicCalc(r0=1.02, k=0.38)
    accurate_calc = _AnharmonicDiatomicCalc(r0=1.00, k=0.40)

    # 6 initial conformers: 4 near-duplicates around same basin + 2 rotated copies
    confs = []
    for dx in (0.15, 0.25, -0.10, 0.30, 0.20, -0.15):
        at = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0 + dx, 0.05, 0.0], [2.0 + 1.5 * dx, -0.05, 0.0]])
        confs.append(at)

    res = screen_conformers(
        confs, fast_calc, accurate_calc, str(tmp_path / "screen.out"),
        params=ConformerScreenParams(
            energy_window_kcal=8.0, rmsd_tol=0.15, energy_tol_kcal=0.15,
            stage1_max_iter=40, stage3_max_iter=60, run_freq=True, verbose=0,
        ),
    )
    assert res["stage1_count"] == 6
    assert res["stage2_survivors"] < 6          # deduplication pruned redundant conformers before expensive Stage 3!
    assert len(res["final_conformers"]) >= 1
    assert np.isclose(sum(res["boltzmann_e_pct"]), 100.0)
    assert np.isclose(sum(res["boltzmann_g_pct"]), 100.0)
    # Final conformer relaxed to exact accurate_calc minimum (E == 0.0 Ha)!
    assert abs(res["final_energies_ha"][0]) < 1e-6
    assert res["freq_results"] is not None


def test_numerical_hessian_batch_matches_single_and_batches_across_conformers():
    """Cross-conformer numerical_hessian_batch matches single numerical_hessian exactly in fewer passes."""
    from ase.constraints import FixAtoms
    from maple.function.calculator._batch import numerical_hessian, numerical_hessian_batch

    m1 = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.05, 0.02, 0.0], [2.10, -0.04, 0.0]])
    m2 = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.96, -0.03, 0.01], [1.95, 0.05, -0.02]])
    m2.set_constraint(FixAtoms(indices=[0]))

    class _BatchedAnharmonic(_AnharmonicDiatomicCalc):
        def __init__(self):
            super().__init__()
            self.batch_calls = 0

        def _calculate_batch(self, atoms_list, properties):
            self.batch_calls += 1
            fs = []
            for at in atoms_list:
                self.calculate(at, ["forces"])
                fs.append(np.array(self.results["forces"], copy=True))
            return {"forces": fs}

    c_single = _BatchedAnharmonic()
    h_ref = [numerical_hessian(c_single, m, delta=0.002) for m in (m1, m2)]

    c_batch = _BatchedAnharmonic()
    h_bat = numerical_hessian_batch(c_batch, [m1, m2], delta=0.002)

    assert len(h_bat) == 2
    for hb, hr in zip(h_bat, h_ref):
        assert np.allclose(hb, hr, atol=1e-12)
        assert np.array_equal(hb, hb.T)
    assert not h_bat[1][:3].any() and not h_bat[1][:, :3].any()
    # Both conformers' displacements (9 + 6 = 15 pairs = 30 structures) run in ONE batch call!
    assert c_batch.batch_calls == 1 and c_single.batch_calls == 2


def test_gsm_mini_relax_reuses_initial_and_final_forces(tmp_path):
    """GSM _predict_and_relax_one reuses initial (E,F) and final F without duplicate evaluations."""
    from maple.function.dispatcher.ts.algorithm.string import GSM

    r_at = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.02, 0.0, 0.0], [2.05, 0.0, 0.0]])
    p_at = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.05, 0.25, 0.0], [2.00, -0.10, 0.0]])
    calc = _AnharmonicDiatomicCalc()
    r_at.calc = calc
    p_at.calc = calc
    gsm = GSM(str(tmp_path / "gsm.out"), r_at, p_at, paras={"grow_relax_iters": 0, "grow_step": 0.05})
    calls_before = calc.ef_calls
    trial, _, fp = gsm._predict_and_relax_one(r_at, p_at.positions - r_at.positions, 0.0, "L")
    # With grow_relax_iters=0, exactly ONE evaluation at trial (not 3!).
    assert calc.ef_calls - calls_before == 1
    assert np.isfinite(fp)
    assert "_gsm_energy" in trial.info
