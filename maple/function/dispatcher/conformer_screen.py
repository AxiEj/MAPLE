# -*- coding: utf-8 -*-
"""Hierarchical multi-stage conformer screening & full-precision refinement workflow."""
from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms

from maple.function.utility import Molecules
from ._shared import KCAL_PER_EH, kabsch_align
from .frequency.frequency import Frequency, HARTREE_TO_KJ_PER_MOL, R_GAS
from .optimization.algorithm.blbfgs import BatchLBFGS


@dataclass
class ConformerScreenParams:
    """Configuration for two-stage conformer screening with exact target refinement."""
    energy_window_kcal: float = 8.0
    rmsd_tol: float = 0.15
    energy_tol_kcal: float = 0.15
    heavy_only: bool = True
    min_keep: int = 1
    stage1_max_iter: int = 150
    stage1_f_max_th: float = 4e-3
    stage1_f_rms_th: float = 2e-3
    stage3_max_iter: int = 256
    stage3_f_max_th: float = 2e-3
    stage3_f_rms_th: float = 5e-4
    stage3_dp_max_th: float = 5e-3
    stage3_dp_rms_th: float = 2e-3
    run_freq: bool = False
    temperature: float = 298.15
    ilowfreq: int = 2
    batch_size: Optional[int] = None
    verbose: int = 0


def _proper_rmsd(a: Atoms, b: Atoms, heavy_only: bool = True) -> float:
    """Proper-rotation (det R = +1) Kabsch RMSD preserving stereochemistry."""
    pa, pb = np.asarray(a.positions, dtype=np.float64), np.asarray(b.positions, dtype=np.float64)
    if heavy_only:
        mask = np.asarray(a.numbers) > 1
        if np.count_nonzero(mask) >= 3:
            pa, pb = pa[mask], pb[mask]
    _, rmsd, _, _ = kabsch_align(pa, pb)
    return float(rmsd)


def deduplicate_conformers(
    atoms_list: Sequence[Atoms],
    energies_ha: Sequence[float],
    *,
    rmsd_tol: float = 0.15,
    energy_tol_kcal: float = 0.15,
    heavy_only: bool = True,
) -> Tuple[List[int], Dict[int, int]]:
    """Return unique conformer indices (sorted by energy) and duplicate->canonical mapping."""
    energies = np.asarray(energies_ha, dtype=np.float64)
    order = np.argsort(energies).tolist()
    kept: List[int] = []
    dup_map: Dict[int, int] = {}
    for idx in order:
        e_i, at_i = float(energies[idx]), atoms_list[idx]
        matched = None
        for k in kept:
            if abs(e_i - float(energies[k])) * KCAL_PER_EH > energy_tol_kcal:
                continue
            if _proper_rmsd(at_i, atoms_list[k], heavy_only=heavy_only) <= rmsd_tol:
                matched = k
                break
        if matched is None:
            kept.append(idx)
        else:
            dup_map[idx] = matched
    return kept, dup_map


def _set_thresholds(atoms_list: Sequence[Atoms], f_max: float, f_rms: float, dp_max: float, dp_rms: float) -> None:
    for at in atoms_list:
        at.f_max_th, at.f_rms_th, at.dp_max_th, at.dp_rms_th = f_max, f_rms, dp_max, dp_rms


def _boltzmann_weights(energies_ha: Sequence[float], temperature: float) -> np.ndarray:
    e = np.asarray(energies_ha, dtype=np.float64)
    rt_kcal = R_GAS * float(temperature) / 4184.0
    de = (e - np.min(e)) * KCAL_PER_EH
    w = np.exp(-de / rt_kcal)
    return 100.0 * w / np.sum(w)


def screen_conformers(
    atoms_list: Sequence[Atoms],
    fast_calc,
    accurate_calc,
    output: str,
    *,
    params: Optional[ConformerScreenParams] = None,
    accurate_calcs: Optional[Sequence] = None,
) -> Dict[str, object]:
    """Run two-stage conformer workflow: fast batched prescreen + dedup -> exact target refinement.

    Preserves full target-model accuracy on every surviving conformer: Stage 1 uses
    `fast_calc` only to relax and cluster initial conformers within a conservative
    energy window; Stage 3 refines all unique survivors at exact target precision
    (`accurate_calc`) and optionally runs analytic `Frequency` + Boltzmann weighting.
    """
    p = params if params is not None else ConformerScreenParams()
    if not atoms_list:
        raise ValueError("atoms_list must be non-empty")
    base, ext = os.path.splitext(output)
    ext = ext or ".out"
    timings: Dict[str, float] = {}

    # Stage 1: Fast batched pre-optimization across all raw conformers
    t0 = time.perf_counter()
    s1_atoms = [at.copy() for at in atoms_list]
    for at in s1_atoms:
        at.calc = fast_calc
    _set_thresholds(s1_atoms, p.stage1_f_max_th, p.stage1_f_rms_th, p.stage3_dp_max_th * 2.0, p.stage3_dp_rms_th * 2.0)
    opt1 = BatchLBFGS(
        output=f"{base}_stage1{ext}", maxiter=p.stage1_max_iter,
        device=str(getattr(fast_calc, "device", "cpu")), verbose=p.verbose, batch_size=p.batch_size,
    )
    opt1.run(Molecules(s1_atoms))
    s1_energies = np.asarray(opt1.results["energy"], dtype=np.float64)
    timings["stage1_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Exact Kabsch deduplication + conservative energy-window filter
    t0 = time.perf_counter()
    unique_s1, dup_s1 = deduplicate_conformers(
        s1_atoms, s1_energies, rmsd_tol=p.rmsd_tol, energy_tol_kcal=p.energy_tol_kcal, heavy_only=p.heavy_only
    )
    e_min_s1 = float(s1_energies[unique_s1[0]])
    survivors = [i for i in unique_s1 if (float(s1_energies[i]) - e_min_s1) * KCAL_PER_EH <= p.energy_window_kcal]
    if len(survivors) < p.min_keep:
        survivors = unique_s1[:max(1, min(p.min_keep, len(unique_s1)))]
    timings["stage2_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 3: Full-precision target refinement on unique survivors
    t0 = time.perf_counter()
    s3_atoms = [s1_atoms[i].copy() for i in survivors]
    for at in s3_atoms:
        at.calc = accurate_calc
    _set_thresholds(s3_atoms, p.stage3_f_max_th, p.stage3_f_rms_th, p.stage3_dp_max_th, p.stage3_dp_rms_th)
    opt3 = BatchLBFGS(
        output=f"{base}_stage3{ext}", maxiter=p.stage3_max_iter,
        device=str(getattr(accurate_calc, "device", "cpu")), verbose=p.verbose, batch_size=p.batch_size,
        calcs=list(accurate_calcs) if accurate_calcs and len(accurate_calcs) > 1 else None,
    )
    opt3.run(Molecules(s3_atoms))
    s3_energies = np.asarray(opt3.results["energy"], dtype=np.float64)
    unique_s3, dup_s3 = deduplicate_conformers(
        s3_atoms, s3_energies, rmsd_tol=p.rmsd_tol, energy_tol_kcal=p.energy_tol_kcal, heavy_only=p.heavy_only
    )
    final_atoms = [s3_atoms[i] for i in unique_s3]
    final_energies = [float(s3_energies[i]) for i in unique_s3]
    timings["stage3_opt_ms"] = (time.perf_counter() - t0) * 1000.0

    # Optional Stage 3b: Exact analytic Frequency + Gibbs Boltzmann weights (auto multi-GPU if accurate_calcs provided)
    freq_results, g_tot = None, None
    if p.run_freq and final_atoms:
        t0 = time.perf_counter()
        calcs_pool = list(accurate_calcs) if accurate_calcs else [accurate_calc]
        for idx, at in enumerate(final_atoms):
            at.calc = calcs_pool[idx % len(calcs_pool)]
        fjob = Frequency(
            f"{base}_freq{ext}", Molecules(final_atoms),
            paras={"method": "mw", "temperature": p.temperature, "ilowfreq": p.ilowfreq,
                   "verbose": p.verbose, "batch_size": p.batch_size},
        )
        fjob.run()
        freq_results = fjob.results
        g_tot = [e + r["thermo"].g_correction_kjmol / HARTREE_TO_KJ_PER_MOL for e, r in zip(final_energies, freq_results)]
        timings["stage3_freq_ms"] = (time.perf_counter() - t0) * 1000.0

    return {
        "stage1_count": len(atoms_list),
        "stage1_unique": len(unique_s1),
        "stage2_survivors": len(survivors),
        "final_conformers": final_atoms,
        "final_energies_ha": final_energies,
        "final_gibbs_ha": g_tot,
        "boltzmann_e_pct": _boltzmann_weights(final_energies, p.temperature).tolist(),
        "boltzmann_g_pct": _boltzmann_weights(g_tot, p.temperature).tolist() if g_tot is not None else None,
        "freq_results": freq_results,
        "stage1_duplicates": dup_s1,
        "stage3_duplicates": dup_s3,
        "timings_ms": timings,
    }
