# -*- coding: utf-8 -*-
"""Shared utilities for OPT algorithms."""
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

from maple.function.calculator._batch import calculate_batch, calculate_batch_multi_gpu, _apply_constraints
from maple.function.calculator._inputs import _state
from ..._shared import to_numpy_f64, vec1d, write_xyz

__all__ = [
    "member_outputs", "batch_tensors", "batch_results", "store_batch_results",
    "write_xyz", "to_numpy_f64", "vec1d", "compute_metrics", "is_converged",
    "opt_path", "format_opt_iter", "finalize_opt_run",
]


def opt_path(output: str, atoms, suffix: str) -> str:
    base, _ = os.path.splitext(output)
    return base + suffix + (".pdb" if atoms.info.get("pdb_template") else ".xyz")


def member_outputs(output, atoms_list, suffixes):
    """Prepare stable member filenames once, using MAPLE's existing backups."""
    from maple.function.dispatcher.md.logger import _backup_file
    base, ext = os.path.splitext(output)
    outputs = [f"{base}_{i + 1:04d}{ext}" for i in range(len(atoms_list))]
    for i, (path, atoms) in enumerate(zip(outputs, atoms_list), start=1):
        stem = os.path.splitext(path)[0]
        sext = ".pdb" if atoms.info.get("pdb_template") else ".xyz"
        for fn in [path] + [stem + s if "." in s else stem + s + sext for s in suffixes]:
            p = Path(fn)
            if "*" in p.name:
                for ex in p.parent.glob(p.name):
                    _backup_file(ex)
            else:
                _backup_file(p)
        charge, mult = _state(atoms)
        Path(path).write_text(f"Member {i}\nCharge: {charge:.17g}, Multiplicity: {int(mult)}\n")
    return outputs


def batch_tensors(calc, atoms_list, nmax, device, batch_size=None, hessian=False):
    """Adapt calculator results to the batch optimizers' fixed padded space."""
    import torch
    props = ["free_energy", "forces"] + (["hessian"] if hessian else [])
    res = (calculate_batch_multi_gpu(calc, atoms_list, props, batch_size)
           if isinstance(calc, (list, tuple)) else calculate_batch(calc, atoms_list, props, batch_size))
    E = np.asarray(res["free_energy"], dtype=np.float64).copy()
    F = np.zeros((len(atoms_list), nmax))
    H = np.zeros((len(atoms_list), nmax, nmax)) if hessian else None
    for b, atoms in enumerate(atoms_list):
        E[b], forces = _apply_constraints(atoms, float(E[b]), res["forces"][b])
        n = 3 * len(atoms)
        F[b, :n] = forces.reshape(-1)
        if hessian:
            H[b, :n, :n] = res["hessian"][b]
    vals = (E, F, H) if hessian else (E, F)
    return tuple(torch.as_tensor(v, dtype=torch.float64, device=device) for v in vals)


def batch_results(atoms_list):
    n = len(atoms_list)
    return {"atoms": atoms_list, "energy": np.empty(n), "forces": [None] * n,
            "iterations": np.zeros(n, dtype=int), "converged": np.zeros(n, dtype=bool)}


def store_batch_results(results, indices, atoms_list, E, F, iteration, done):
    energies, forces, done_np = to_numpy_f64(E), to_numpy_f64(F), done.detach().cpu().numpy()
    for b, idx in enumerate(indices.detach().cpu().tolist()):
        results["energy"][idx] = energies[b]
        results["forces"][idx] = forces[b, :3 * len(atoms_list[b])].reshape(-1, 3).copy()
        results["iterations"][idx] = iteration
        results["converged"][idx] = bool(done_np[b])


DEFAULT_F_MAX_TH = 2.85e-3
DEFAULT_F_RMS_TH = 1.90e-3
DEFAULT_DP_MAX_TH = 3.15e-3
DEFAULT_DP_RMS_TH = 2.10e-3


def get_opt_thresholds(atoms):
    """Return (f_max_th, f_rms_th, dp_max_th, dp_rms_th), defaulting cleanly on plain ASE Atoms."""
    return (
        float(getattr(atoms, "f_max_th", DEFAULT_F_MAX_TH)),
        float(getattr(atoms, "f_rms_th", DEFAULT_F_RMS_TH)),
        float(getattr(atoms, "dp_max_th", DEFAULT_DP_MAX_TH)),
        float(getattr(atoms, "dp_rms_th", DEFAULT_DP_RMS_TH)),
    )


def compute_metrics(atoms, step_cart, forces) -> None:
    atoms.max_dp = np.abs(step_cart).max()
    atoms.rms_dp = np.sqrt((step_cart ** 2).sum() / step_cart.size)
    atoms.max_f = np.abs(forces).max()
    atoms.rms_f = np.sqrt((forces ** 2).sum() / forces.size)


def is_converged(atoms) -> bool:
    f_max_th, f_rms_th, dp_max_th, dp_rms_th = get_opt_thresholds(atoms)
    return (atoms.max_f <= f_max_th and atoms.rms_f <= f_rms_th
            and atoms.max_dp <= dp_max_th and atoms.rms_dp <= dp_rms_th)


def format_opt_iter(atoms, title: str, energy: float, verbose: int, pad: int = 2) -> List[str]:
    info = ["\n" + "-" * 70 + "\n", f"{title.center(70)}\n\n"] if verbose == 1 else []
    info.extend([f'\n{"Coordinates".center(70)}\n', "-" * 70 + "\n"])
    for idx, (sym, pos) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
        info.append(f"{idx:<4} {sym:<2} {pos[0]:>20.4f} {pos[1]:>20.4f} {pos[2]:>20.4f}\n")
    sp = " " * pad
    f_max_th, f_rms_th, dp_max_th, dp_rms_th = get_opt_thresholds(atoms)
    rows = [
        ("Maximum Force:", atoms.max_f, f_max_th),
        ("RMS Force:", atoms.rms_f, f_rms_th),
        ("Maximum Displacement:", atoms.max_dp, dp_max_th),
        ("RMS Displacement:", atoms.rms_dp, dp_rms_th),
    ]
    info.append(f"\n\nEnergy:                {energy:>12.6f} Convergence criteria  Is converged \n")
    for label, val, th in rows:
        info.append(f"{label:<23}{val:>12.6f} {th:>12.6f}{sp}{'Yes' if val <= th else 'No'}\n")
    return info


def finalize_opt_run(
    job, energy: float, summary: str, opt_traj_file: str, forces=None,
    opt_label: str = "Final frame written to", traj_label: str = "Optimization trajectory written to",
    extra_nl: bool = False,
) -> None:
    opt_file = opt_path(job.output, job.atoms, "_opt")
    write_xyz(opt_file, [job.atoms], energies=[energy], forces=[forces] if forces is not None else None)
    if job.params.verbose != 1 and job._last_iter_info is not None:
        job.log_info(job._last_iter_info)
    info = [f"\n{summary}\n"]
    if job.params.log_final_paths:
        lead = "\n" if extra_nl else ""
        info.extend([f"{lead}{opt_label} {opt_file}\n", f"{traj_label} {opt_traj_file}\n"])
    job.log_info(info)
