# -*- coding: utf-8 -*-
"""Single-model (e.g., UMA / UMA+AnySolv) & hierarchical conformer screening workflow."""
from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from ase import Atoms

from maple.function.calculator._batch import calculate_batch
from maple.function.timer import timer
from maple.function.utility import Molecules
from ._shared import KCAL_PER_EH, kabsch_align, write_xyz
from .frequency.frequency import Frequency, HARTREE_TO_KJ_PER_MOL, R_GAS
from .jobABC import JobABC
from .optimization.algorithm.TRIC import TRIC
from .optimization.algorithm.blbfgs import BatchLBFGS


@dataclass
class ConformerScreenParams:
    """Configuration for conformer screening, chiral-safe deduplication, refinement & qRRHO."""
    energy_window_kcal: float = 8.0
    rmsd_tol: float = 0.15
    energy_tol_kcal: float = 0.15
    heavy_only: bool = True
    min_keep: int = 1
    opt_method: str = "lbfgs"  # "lbfgs" (GPU batched) or "tric"/"dlc" (internal coords)
    coarse_opt: bool = True
    stage1_max_iter: int = 50
    stage1_f_max_th: float = 1e-2
    stage1_f_rms_th: float = 5e-3
    stage3_max_iter: int = 256
    stage3_f_max_th: Optional[float] = None
    stage3_f_rms_th: Optional[float] = None
    stage3_dp_max_th: Optional[float] = None
    stage3_dp_rms_th: Optional[float] = None
    run_freq: bool = False
    freq_window_kcal: Optional[float] = None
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


def _resolve_stage3_thresholds(atoms_list: Sequence[Atoms], p: ConformerScreenParams) -> Tuple[float, float, float, float]:
    ref = atoms_list[0]
    f_max = p.stage3_f_max_th if p.stage3_f_max_th is not None else float(getattr(ref, "f_max_th", 2.85e-3))
    f_rms = p.stage3_f_rms_th if p.stage3_f_rms_th is not None else float(getattr(ref, "f_rms_th", 1.90e-3))
    dp_max = p.stage3_dp_max_th if p.stage3_dp_max_th is not None else float(getattr(ref, "dp_max_th", 3.15e-3))
    dp_rms = p.stage3_dp_rms_th if p.stage3_dp_rms_th is not None else float(getattr(ref, "dp_rms_th", 2.10e-3))
    return f_max, f_rms, dp_max, dp_rms


def _boltzmann_weights(energies_ha: Sequence[float], temperature: float) -> np.ndarray:
    e = np.asarray(energies_ha, dtype=np.float64)
    rt_kcal = R_GAS * float(temperature) / 4184.0
    de = (e - np.min(e)) * KCAL_PER_EH
    w = np.exp(-de / rt_kcal)
    return 100.0 * w / np.sum(w)


def _copy_atoms_with_info(atoms: Atoms) -> Atoms:
    cp = atoms.copy()
    cp.info = dict(atoms.info)
    for attr in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
        if hasattr(atoms, attr):
            setattr(cp, attr, getattr(atoms, attr))
    return cp


def _write_screen_artifacts(
    base: str,
    final_atoms: Sequence[Atoms],
    orig_indices: Sequence[int],
    final_energies: Sequence[float],
    converged_flags: Sequence[bool],
    boltz_e: Sequence[float],
    freq_results: Optional[Sequence[dict]],
    g_tot: Optional[Sequence[Optional[float]]],
    boltz_g: Optional[Sequence[Optional[float]]],
) -> Tuple[str, str]:
    xyz_path = f"{base}_screen_opt.xyz"
    csv_path = f"{base}_screen_summary.csv"
    e_min = min(final_energies) if final_energies else 0.0
    valid_g = [g for g in (g_tot or []) if g is not None]
    g_min = min(valid_g) if valid_g else None

    comments = []
    for rank, (orig_idx, e_ha, w_e) in enumerate(zip(orig_indices, final_energies, boltz_e), start=1):
        de_kcal = (e_ha - e_min) * KCAL_PER_EH
        note = f"conf={rank} orig={orig_idx + 1} E={e_ha:.8f} Ha dE={de_kcal:.3f} kcal/mol wE={w_e:.2f}%"
        if g_tot is not None and g_tot[rank - 1] is not None and g_min is not None:
            dg = (g_tot[rank - 1] - g_min) * KCAL_PER_EH
            wg = boltz_g[rank - 1] if (boltz_g is not None and boltz_g[rank - 1] is not None) else 0.0
            note += f" G={g_tot[rank - 1]:.8f} Ha dG={dg:.3f} kcal/mol wG={wg:.2f}%"
        comments.append(note)

    if final_atoms:
        write_xyz(xyz_path, list(final_atoms), energies=list(final_energies), comments=comments)

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "rank", "orig_index", "energy_ha", "rel_e_kcal", "boltzmann_e_pct",
            "converged", "n_imag", "g_corr_ha", "gibbs_ha", "rel_g_kcal", "boltzmann_g_pct",
        ])
        for rank, (orig_idx, e_ha, w_e, conv) in enumerate(
            zip(orig_indices, final_energies, boltz_e, converged_flags), start=1
        ):
            de_kcal = (e_ha - e_min) * KCAL_PER_EH
            n_imag = ""
            g_corr_s = ""
            g_ha_s = ""
            dg_s = ""
            wg_s = ""
            if freq_results is not None and freq_results[rank - 1] is not None:
                fr = freq_results[rank - 1]
                freqs_arr = np.asarray(fr.get("freqs_cm1", []), dtype=np.float64)
                n_imag = int(np.sum(freqs_arr <= -5.0)) if freqs_arr.size else 0
                gc_ha = float(fr["thermo"].g_correction_kjmol) / HARTREE_TO_KJ_PER_MOL
                g_corr_s = f"{gc_ha:.8f}"
            if g_tot is not None and g_tot[rank - 1] is not None and g_min is not None:
                g_ha_s = f"{g_tot[rank - 1]:.8f}"
                dg_s = f"{(g_tot[rank - 1] - g_min) * KCAL_PER_EH:.4f}"
                if boltz_g is not None and boltz_g[rank - 1] is not None:
                    wg_s = f"{boltz_g[rank - 1]:.4f}"
            writer.writerow([
                rank, orig_idx + 1, f"{e_ha:.8f}", f"{de_kcal:.4f}", f"{w_e:.4f}",
                bool(conv), n_imag, g_corr_s, g_ha_s, dg_s, wg_s,
            ])

    return xyz_path, csv_path


def screen_conformers(
    atoms_list: Sequence[Atoms],
    fast_calc=None,
    accurate_calc=None,
    output: str = "screen.out",
    *,
    calc=None,
    params: Optional[ConformerScreenParams] = None,
    accurate_calcs: Optional[Sequence] = None,
) -> Dict[str, object]:
    """Run conformer screening, chiral-safe deduplication, refinement, and optional qRRHO FREQ.

    Supports both pure single-model operation (pass `calc=uma_calc`, or pass only
    `accurate_calc`, with zero surrogate model involvement) and optional two-model
    screening (`fast_calc` + `accurate_calc`).
    """
    p = params if params is not None else ConformerScreenParams()
    if not atoms_list:
        raise ValueError("atoms_list must be non-empty")

    target_calc = calc if calc is not None else accurate_calc
    if target_calc is None:
        target_calc = getattr(atoms_list[0], "calc", None)
    if target_calc is None:
        raise ValueError("screen_conformers requires a calculator (calc or accurate_calc).")
    stage1_calc = fast_calc if fast_calc is not None else target_calc

    opt_method = str(p.opt_method or "lbfgs").strip().lower()
    if opt_method not in ("lbfgs", "tric", "dlc"):
        raise ValueError(f"Unsupported screen opt_method={opt_method!r}; expected 'lbfgs', 'tric', or 'dlc'.")

    base, ext = os.path.splitext(output)
    ext = ext or ".out"
    f_max3, f_rms3, dp_max3, dp_rms3 = _resolve_stage3_thresholds(atoms_list, p)
    timings: Dict[str, float] = {}

    # Stage 1: Coarse batched relaxation (or energy-only batched SP if coarse_opt=False / max_iter<=0)
    t0 = time.perf_counter()
    s1_atoms = [_copy_atoms_with_info(at) for at in atoms_list]
    for at in s1_atoms:
        at.calc = stage1_calc

    if p.coarse_opt and p.stage1_max_iter > 0:
        _set_thresholds(s1_atoms, p.stage1_f_max_th, p.stage1_f_rms_th, dp_max3 * 2.0, dp_rms3 * 2.0)
        opt1 = BatchLBFGS(
            output=f"{base}_stage1{ext}",
            maxiter=p.stage1_max_iter,
            device=str(getattr(stage1_calc, "device", "cpu")),
            verbose=p.verbose,
            batch_size=p.batch_size,
        )
        opt1.run(Molecules(s1_atoms))
        s1_energies = np.asarray(opt1.results["energy"], dtype=np.float64)
    else:
        sp_res = calculate_batch(stage1_calc, s1_atoms, ["energy"], p.batch_size)
        s1_energies = np.asarray(sp_res["energy"], dtype=np.float64)
    timings["stage1_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Proper-rotation (det R = +1) Kabsch deduplication + energy-window filter
    t0 = time.perf_counter()
    unique_s1, dup_s1 = deduplicate_conformers(
        s1_atoms, s1_energies, rmsd_tol=p.rmsd_tol, energy_tol_kcal=p.energy_tol_kcal, heavy_only=p.heavy_only
    )
    e_min_s1 = float(s1_energies[unique_s1[0]])
    survivors = [i for i in unique_s1 if (float(s1_energies[i]) - e_min_s1) * KCAL_PER_EH <= p.energy_window_kcal]
    if len(survivors) < p.min_keep:
        survivors = unique_s1[:max(1, min(p.min_keep, len(unique_s1)))]
    timings["stage2_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 3: Full-precision tight refinement on unique survivors (BatchLBFGS or TRIC)
    t0 = time.perf_counter()
    s3_atoms = [_copy_atoms_with_info(s1_atoms[i]) for i in survivors]
    for at in s3_atoms:
        at.calc = target_calc
    _set_thresholds(s3_atoms, f_max3, f_rms3, dp_max3, dp_rms3)

    if opt_method == "lbfgs":
        opt3 = BatchLBFGS(
            output=f"{base}_stage3{ext}",
            maxiter=p.stage3_max_iter,
            device=str(getattr(target_calc, "device", "cpu")),
            verbose=p.verbose,
            batch_size=p.batch_size,
            calcs=list(accurate_calcs) if accurate_calcs and len(accurate_calcs) > 1 else None,
        )
        opt3.run(Molecules(s3_atoms))
        s3_energies = np.asarray(opt3.results["energy"], dtype=np.float64)
        s3_conv = [bool(c) for c in opt3.results["converged"]]
    else:
        s3_energies = np.empty(len(s3_atoms), dtype=np.float64)
        s3_conv = []
        calcs_pool = list(accurate_calcs) if accurate_calcs else [target_calc]
        for idx, at in enumerate(s3_atoms):
            at.calc = calcs_pool[idx % len(calcs_pool)]
            job_t = TRIC(
                at,
                output=f"{base}_stage3_{idx + 1:04d}{ext}",
                paras={"max_iter": p.stage3_max_iter, "verbose": p.verbose, "log_final_paths": False},
            )
            job_t.run()
            s3_energies[idx] = float(job_t.results["energy"])
            s3_conv.append(bool(job_t.results["converged"]))

    unique_s3, dup_s3 = deduplicate_conformers(
        s3_atoms, s3_energies, rmsd_tol=p.rmsd_tol, energy_tol_kcal=p.energy_tol_kcal, heavy_only=p.heavy_only
    )
    final_atoms = [s3_atoms[i] for i in unique_s3]
    final_orig_indices = [survivors[i] for i in unique_s3]
    final_energies = [float(s3_energies[i]) for i in unique_s3]
    final_conv = [s3_conv[i] for i in unique_s3]
    timings["stage3_opt_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 4 (Optional): Exact analytic Frequency + qRRHO Gibbs Boltzmann weights
    freq_results: Optional[List[Optional[dict]]] = None
    g_tot: Optional[List[Optional[float]]] = None
    boltz_g: Optional[List[Optional[float]]] = None
    if p.run_freq and final_atoms:
        t0 = time.perf_counter()
        f_win = p.energy_window_kcal if p.freq_window_kcal is None else float(p.freq_window_kcal)
        e_min_f = min(final_energies)
        freq_indices = [
            idx for idx, e_val in enumerate(final_energies)
            if (e_val - e_min_f) * KCAL_PER_EH <= f_win
        ]
        if not freq_indices:
            freq_indices = [0]
        calcs_pool = list(accurate_calcs) if accurate_calcs else [target_calc]
        freq_atoms = []
        for slot, idx in enumerate(freq_indices):
            at = final_atoms[idx]
            at.calc = calcs_pool[slot % len(calcs_pool)]
            freq_atoms.append(at)
        fjob = Frequency(
            f"{base}_freq{ext}",
            Molecules(freq_atoms),
            paras={
                "method": "mw",
                "temperature": p.temperature,
                "ilowfreq": p.ilowfreq,
                "verbose": p.verbose,
                "batch_size": p.batch_size,
            },
        )
        fjob.run()
        raw_fres = fjob.results if isinstance(fjob.results, list) else [fjob.results]
        freq_results = [None] * len(final_atoms)
        g_tot = [None] * len(final_atoms)
        valid_g_vals, valid_g_pos = [], []
        for idx, fr in zip(freq_indices, raw_fres):
            freq_results[idx] = fr
            g_val = final_energies[idx] + float(fr["thermo"].g_correction_kjmol) / HARTREE_TO_KJ_PER_MOL
            g_tot[idx] = g_val
            valid_g_vals.append(g_val)
            valid_g_pos.append(idx)
        boltz_g = [None] * len(final_atoms)
        if valid_g_vals:
            wg_arr = _boltzmann_weights(valid_g_vals, p.temperature).tolist()
            for idx, w in zip(valid_g_pos, wg_arr):
                boltz_g[idx] = w
        timings["stage3_freq_ms"] = (time.perf_counter() - t0) * 1000.0

    boltz_e = _boltzmann_weights(final_energies, p.temperature).tolist() if final_energies else []
    xyz_path, csv_path = _write_screen_artifacts(
        base, final_atoms, final_orig_indices, final_energies, final_conv,
        boltz_e, freq_results, g_tot, boltz_g,
    )

    return {
        "stage1_count": len(atoms_list),
        "stage1_unique": len(unique_s1),
        "stage2_survivors": len(survivors),
        "final_conformers": final_atoms,
        "final_orig_indices": final_orig_indices,
        "final_energies_ha": final_energies,
        "final_converged": final_conv,
        "final_gibbs_ha": g_tot,
        "boltzmann_e_pct": boltz_e,
        "boltzmann_g_pct": boltz_g,
        "freq_results": freq_results,
        "stage1_duplicates": dup_s1,
        "stage3_duplicates": dup_s3,
        "opt_xyz_path": xyz_path,
        "summary_csv_path": csv_path,
        "timings_ms": timings,
    }


class ConformerScreen(JobABC):
    """CLI / `.inp` dispatcher for `#screen(...)` using strictly the configured `#model`."""

    def __init__(self, output: str, atoms: Union[Atoms, Molecules, List[Atoms]], params: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.raw_params = dict(params or {})
        self.params = self._build_params(self.raw_params)

    @staticmethod
    def _build_params(raw: dict) -> ConformerScreenParams:
        # Map concise CLI aliases onto ConformerScreenParams fields
        mapped = dict(raw)
        alias_map = {
            "window": "energy_window_kcal",
            "rmsd": "rmsd_tol",
            "energy_tol": "energy_tol_kcal",
            "freq": "run_freq",
            "freq_window": "freq_window_kcal",
            "method": "opt_method",
            "temp": "temperature",
            "max_iter": "stage3_max_iter",
            "coarse_max_iter": "stage1_max_iter",
        }
        for short, canonical in alias_map.items():
            if short in mapped and canonical not in mapped:
                mapped[canonical] = mapped[short]
        valid_fields = set(ConformerScreenParams.__dataclass_fields__)
        filtered = {k: v for k, v in mapped.items() if k in valid_fields}
        return ConformerScreenParams(**filtered)

    def run(self) -> Dict[str, object]:
        with timer("Conformer Screening"):
            if isinstance(self.atoms, Molecules):
                atoms_list = list(self.atoms.multiatoms)
            elif isinstance(self.atoms, list):
                atoms_list = list(self.atoms)
            else:
                atoms_list = [self.atoms]
            if not atoms_list:
                raise ValueError("Conformer screening requires at least one structure.")
            target_calc = atoms_list[0].calc
            if target_calc is None:
                raise ValueError("No calculator attached to atoms for #screen job.")

            p = self.params
            self.log_info([
                "\n" + "=" * 70 + "\n",
                "Conformer Screening Parameters (Single-Model Full Precision)\n",
                "=" * 70 + "\n",
                f"Input conformers : {len(atoms_list)}\n",
                f"Coarse stage     : {'BatchLBFGS (max_iter=' + str(p.stage1_max_iter) + ')' if (p.coarse_opt and p.stage1_max_iter > 0) else 'Batched SP only (skipped coarse opt)'}\n",
                f"Refine optimizer : {p.opt_method}\n",
                f"Energy window    : {p.energy_window_kcal:.2f} kcal/mol (min_keep={p.min_keep})\n",
                f"Dedup tolerances : rmsd={p.rmsd_tol:.3f} A (det R = +1, heavy_only={p.heavy_only}), dE={p.energy_tol_kcal:.3f} kcal/mol\n",
                f"Run frequency    : {p.run_freq} (T={p.temperature:.2f} K, ilowfreq={p.ilowfreq})\n",
                "=" * 70 + "\n",
            ])

            res = screen_conformers(
                atoms_list,
                calc=target_calc,
                output=self.output,
                params=p,
            )
            self.results = res

            e_list = res["final_energies_ha"]
            e_min = min(e_list) if e_list else 0.0
            g_list = res["final_gibbs_ha"]
            valid_g = [g for g in (g_list or []) if g is not None]
            g_min = min(valid_g) if valid_g else None
            lines = [
                "\n" + "=" * 70 + "\n",
                f"Conformer Screening Summary ({res['stage1_count']} raw -> {res['stage1_unique']} unique -> {res['stage2_survivors']} in window -> {len(e_list)} final unique)\n",
                "-" * 70 + "\n",
                f"{'Rank':<5} {'Orig':<5} {'E (Ha)':>16} {'dE(kcal)':>9} {'wE(%)':>7} {'Conv':<5}"
                + ("  {'G (Ha)':>15} {'dG(kcal)':>9} {'wG(%)':>7}" if g_min is not None else "") + "\n",
            ]
            # Fix header formatting cleanly when Gibbs is present
            if g_min is not None:
                lines[-1] = (
                    f"{'Rank':<5} {'Orig':<5} {'E (Ha)':>16} {'dE(kcal)':>9} {'wE(%)':>7} {'Conv':<5} "
                    f"{'G (Ha)':>16} {'dG(kcal)':>9} {'wG(%)':>7}\n"
                )
            for idx, (orig_i, e_ha, w_e, conv) in enumerate(
                zip(res["final_orig_indices"], e_list, res["boltzmann_e_pct"], res["final_converged"])
            ):
                de = (e_ha - e_min) * KCAL_PER_EH
                row = f"{idx + 1:<5} {orig_i + 1:<5} {e_ha:>16.8f} {de:>9.3f} {w_e:>7.2f} {'Yes' if conv else 'No':<5}"
                if g_min is not None and g_list[idx] is not None:
                    dg = (g_list[idx] - g_min) * KCAL_PER_EH
                    wg = res["boltzmann_g_pct"][idx] or 0.0
                    row += f" {g_list[idx]:>16.8f} {dg:>9.3f} {wg:>7.2f}"
                lines.append(row + "\n")
            lines.extend([
                "-" * 70 + "\n",
                f"Unique optimized conformers written to: {res['opt_xyz_path']}\n",
                f"Summary CSV written to:                 {res['summary_csv_path']}\n",
                "=" * 70 + "\n",
            ])
            self.log_info(lines)
            return res
