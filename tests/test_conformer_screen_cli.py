# -*- coding: utf-8 -*-
"""Tests for single-model (UMA / UMA+AnySolv) `#screen(...)` CLI task."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes

from maple.function.dispatcher.conformer_screen import ConformerScreen, ConformerScreenParams, screen_conformers
from maple.function.engine import engine
from maple.function.read.command_control import CommandControl
from maple.function.dispatcher._shared import write_xyz


class HarmonicTestCalc(Calculator):
    """Translation/rotation-invariant pairwise harmonic force field with analytic Hessian."""

    implemented_properties = ["energy", "forces", "free_energy", "hessian"]
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    SUPPORTS_CHARGE_MULT = True
    SUPPORTS_PBC = False
    CHECKPOINT_FILENAME = None
    REQUIRES_LOCAL_MODEL_FILE = False
    OPTION_KEYS = ()

    def __init__(self, ref_pos: np.ndarray, k: float = 0.25):
        super().__init__()
        self.ref_pos = np.asarray(ref_pos, dtype=np.float64).copy()
        diff = self.ref_pos[:, None, :] - self.ref_pos[None, :, :]
        self.r0 = np.linalg.norm(diff, axis=-1)
        self.k = float(k)
        self.device = "cpu"
        self.hessian = "analytic"

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = np.asarray(atoms.positions, dtype=np.float64)
        n = len(pos)
        e = 0.0
        g = np.zeros_like(pos)
        H = np.zeros((3 * n, 3 * n), dtype=np.float64) if "hessian" in properties else None
        for i in range(n):
            for j in range(i + 1, n):
                v = pos[i] - pos[j]
                r = float(np.linalg.norm(v))
                if r < 1e-12:
                    continue
                dr = r - self.r0[i, j]
                u = v / r
                e += 0.5 * self.k * dr * dr
                gi = self.k * dr * u
                g[i] += gi
                g[j] -= gi
                if H is not None:
                    K_ij = self.k * (np.outer(u, u) + (dr / r) * (np.eye(3) - np.outer(u, u)))
                    H[3*i:3*i+3, 3*i:3*i+3] += K_ij
                    H[3*j:3*j+3, 3*j:3*j+3] += K_ij
                    H[3*i:3*i+3, 3*j:3*j+3] -= K_ij
                    H[3*j:3*j+3, 3*i:3*i+3] -= K_ij
        self.results = {"energy": e, "free_energy": e, "forces": -g}
        if H is not None:
            self.results["hessian"] = H

    def get_hessian(self, atoms):
        self.calculate(atoms, properties=("energy", "hessian"))
        return self.results["hessian"]


def test_command_control_parses_screen_task_and_aliases():
    cc = CommandControl.from_settings([
        "#model=uma(task=omol)",
        "#level=tight",
        "#screen(method=tric, window=6.0, rmsd=0.15, coarse_opt=false, freq=true, freq_window=4.0, temp=298.15)",
    ])
    assert cc.task == "screen"
    assert cc.get("method") == "tric"
    assert cc.get("window") == pytest.approx(6.0)
    assert cc.get("coarse_opt") is False
    assert cc.get("freq") is True

    # Flag form `#screen(tric)`
    cc2 = CommandControl.from_settings(["#model=uma(task=omol)", "#screen(tric, window=8.0)"])
    assert cc2.task == "screen"
    assert cc2.get("method") == "tric"

    # Unknown param rejected
    with pytest.raises(ValueError, match="Unknown SCREEN parameter"):
        CommandControl.from_settings(["#model=uma(task=omol)", "#screen(bogus_key=1)"])


def test_single_model_screen_cli_end_to_end_lbfgs_and_tric(tmp_path, monkeypatch):
    """#screen runs purely on the configured calculator (zero AIMNet2) and writes XYZ + CSV."""
    from maple.function.calculator.set_calculator import SetCalculator

    ref = molecule("CH3CH2OH")
    calc = HarmonicTestCalc(ref.positions, k=0.3)

    # Create 3 input conformers: 2 slightly perturbed copies of ethanol (merge to 1),
    # plus 1 chiral CHFClBr enantiomer test below; here all 3 ethanol copies relax to same min.
    c1 = ref.copy(); c1.rattle(0.05, seed=1)
    c2 = ref.copy(); c2.rattle(0.05, seed=2)
    c3 = ref.copy(); c3.rotate(47, "z"); c3.rattle(0.05, seed=3)
    traj_path = tmp_path / "confs.xyz"
    write_xyz(str(traj_path), [c1, c2, c3])

    def fake_set_calc(self):
        return calc

    # Ensure AIMNet2 is NEVER imported/constructed
    import maple.function.calculator.aimnet._aimnet2_calculator as aim_mod
    monkeypatch.setattr(aim_mod.AIMNet2Calculator, "__init__", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("AIMNet2 must not be invoked")))
    monkeypatch.setattr(SetCalculator, "set_calculator", fake_set_calc)

    for method, coarse in (("lbfgs", True), ("tric", False)):
        inp = tmp_path / f"screen_{method}.inp"
        out = tmp_path / f"screen_{method}.out"
        inp.write_text(
            "#model=uma(task=omol)\n"
            "#device=cpu\n"
            "#level=tight\n"
            f"#screen(method={method}, coarse_opt={'true' if coarse else 'false'}, window=8.0, rmsd=0.15, freq=true)\n\n"
            f"XYZTRAJ 0 1 {traj_path.name}\n",
            encoding="utf-8",
        )
        eng = engine()
        eng(str(inp), str(out))

        out_txt = out.read_text(encoding="utf-8")
        assert "Conformer Screening Summary" in out_txt
        xyz_out = tmp_path / f"screen_{method}_screen_opt.xyz"
        csv_out = tmp_path / f"screen_{method}_screen_summary.csv"
        assert xyz_out.is_file()
        assert csv_out.is_file()
        with open(csv_out, newline="", encoding="utf-8") as h:
            rows = list(csv.DictReader(h))
        assert len(rows) == 1  # all 3 relax to the same harmonic minimum -> deduplicated to 1!
        assert rows[0]["converged"] == "True"
        assert rows[0]["n_imag"] == "0"
        assert rows[0]["gibbs_ha"] != ""
        assert float(rows[0]["boltzmann_g_pct"]) == pytest.approx(100.0, abs=1e-2)


_UMA_CKPT = Path("/home/axie/.cache/fairchem/native/uma-s-1p2p1.pt")
_ANYSOLV_SRC = Path("/home/axie/.cache/maple/anysolv-quaternion-fp32/anysolv")
_ANYSOLV_CKPT = Path("/home/axie/MAPLE/MAPLE-fork/maple/function/calculator/model/anysolv/model_moe.pt")


@pytest.mark.skipif(
    not (torch.cuda.is_available() and _UMA_CKPT.is_file() and _ANYSOLV_SRC.is_dir() and _ANYSOLV_CKPT.is_file()),
    reason="CUDA + real UMA and AnySolv checkpoints required",
)
def test_real_uma_anysolv_screen_cli_gpu(tmp_path):
    """Real end-to-end `#screen` `.inp` using strictly UMA + AnySolv (methanol) on GPU."""
    w = molecule("H2O")
    c1 = w.copy(); c1.rattle(0.05, seed=10)
    c2 = w.copy(); c2.rattle(0.05, seed=11)
    c3 = w.copy(); c3.rattle(0.05, seed=12)
    traj = tmp_path / "h2o_confs.xyz"
    write_xyz(str(traj), [c1, c2, c3])

    inp = tmp_path / "uma_screen.inp"
    out = tmp_path / "uma_screen.out"
    inp.write_text(
        f"#model=uma(task=omol,checkpoint_path={_UMA_CKPT})\n"
        "#device=gpu0\n"
        f"#solv(method=anysolv,implicit=methanol,experimental=true,source_root={_ANYSOLV_SRC},model_path={_ANYSOLV_CKPT})\n"
        "#level=medium\n"
        "#screen(method=tric, coarse_opt=true, coarse_max_iter=10, window=8.0, rmsd=0.15, freq=true)\n\n"
        f"XYZTRAJ 0 1 {traj.name}\n",
        encoding="utf-8",
    )
    engine()(str(inp), str(out))

    txt = out.read_text(encoding="utf-8")
    assert "[EXPERIMENTAL] Implicit solvation: gas model + AnySolv (additive)" in txt
    assert "Conformer Screening Summary" in txt
    csv_path = tmp_path / "uma_screen_screen_summary.csv"
    xyz_path = tmp_path / "uma_screen_screen_opt.xyz"
    assert csv_path.is_file() and xyz_path.is_file()
    with open(csv_path, newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    assert len(rows) == 1  # 3 perturbed H2O conformers collapse to 1 unique minimum!
    assert rows[0]["converged"] == "True"
    assert int(rows[0]["n_imag"]) == 0
    assert float(rows[0]["boltzmann_g_pct"]) == pytest.approx(100.0, abs=1e-2)
