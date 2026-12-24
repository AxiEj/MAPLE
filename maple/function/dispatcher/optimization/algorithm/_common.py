# -*- coding: utf-8 -*-
"""Shared utilities for geometry optimization algorithms."""
import os
from typing import List, Optional
import numpy as np
from ase import Atoms


def write_xyz(
    filename: str,
    atoms_list: List[Atoms],
    energies: Optional[List[float]] = None,
    mode: str = "w",
    start_index: int = 0,
) -> None:
    """Write one or more structures in XYZ format with fsync durability."""
    blocks = []
    for i, at in enumerate(atoms_list):
        pos = at.get_positions()
        symbols = at.get_chemical_symbols()
        idx = start_index + i
        header = f"Image {idx}  Energy = {energies[i]:.10f}\n" if energies is not None else f"Image {idx}\n"
        lines = [f"{len(symbols)}\n", header]
        lines.extend(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n" for s, (x, y, z) in zip(symbols, pos))
        blocks.append("".join(lines))
    with open(filename, mode) as f:
        f.writelines(blocks)
        f.flush()
        os.fsync(f.fileno())


def to_numpy_f64(x):
    """Convert input to float64 numpy array or float."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64, copy=False)
    except Exception:
        pass
    if np.isscalar(x):
        return float(x)
    return np.asarray(x, dtype=np.float64)


def vec1d(x, n_expected: Optional[int] = None) -> np.ndarray:
    """Convert to float64 1D vector and optionally check length."""
    v = to_numpy_f64(x).reshape(-1)
    if n_expected is not None and v.size != n_expected:
        raise ValueError(f"Expected size {n_expected}, got {v.size}")
    return v


def compute_metrics(atoms, step_cart, forces) -> None:
    """Set max_dp, rms_dp, max_f, rms_f on atoms from step and force arrays."""
    atoms.max_dp = np.abs(step_cart).max()
    atoms.rms_dp = np.sqrt((step_cart ** 2).sum() / step_cart.size)
    atoms.max_f = np.abs(forces).max()
    atoms.rms_f = np.sqrt((forces ** 2).sum() / forces.size)


def is_converged(atoms) -> bool:
    """Test geometry-optimization convergence against atoms.*_th thresholds."""
    return (
        atoms.max_f <= atoms.f_max_th
        and atoms.rms_f <= atoms.f_rms_th
        and atoms.max_dp <= atoms.dp_max_th
        and atoms.rms_dp <= atoms.dp_rms_th
    )


def format_iter_message(
    atoms: Atoms,
    energy: float,
    title: str,
    verbose: int,
    *,
    wide_pad: bool = False,
    extra_lines: Optional[List[str]] = None,
) -> List[str]:
    """Build standard geometry-optimization iteration log block."""
    info = (["\n" + "-" * 70 + "\n", f"{title.center(70)}\n\n"] if verbose == 1 else [])
    info += [f'\n{"Coordinates".center(70)}\n', "-" * 70 + "\n"]
    for idx, atom in enumerate(atoms):
        x, y, z = atom.position
        info.append(f"{idx:<4} {atom.symbol:<2} {x:>20.4f} {y:>20.4f} {z:>20.4f}\n")
    pad = "                " if wide_pad else "  "
    info += [
        f"\n\nEnergy:                {energy:>12.6f} Convergence criteria  Is converged \n",
        f"Maximum Force:         {atoms.max_f:>12.6f} {atoms.f_max_th:>12.6f}{pad}{'Yes' if atoms.max_f <= atoms.f_max_th else 'No'}\n",
        f"RMS Force:             {atoms.rms_f:>12.6f} {atoms.f_rms_th:>12.6f}{pad}{'Yes' if atoms.rms_f <= atoms.f_rms_th else 'No'}\n",
        f"Maximum Displacement:  {atoms.max_dp:>12.6f} {atoms.dp_max_th:>12.6f}{pad}{'Yes' if atoms.max_dp <= atoms.dp_max_th else 'No'}\n",
        f"RMS Displacement:      {atoms.rms_dp:>12.6f} {atoms.dp_rms_th:>12.6f}{pad}{'Yes' if atoms.rms_dp <= atoms.dp_rms_th else 'No'}\n",
    ]
    if extra_lines:
        info.extend(extra_lines)
    return info


def finalize_opt_run(
    job,
    energy: float,
    summary: str,
    opt_traj_file: str,
    *,
    final_path_label: str = "Final frame written to",
    traj_label: str = "Optimization trajectory written to",
    leading_blank: bool = False,
) -> None:
    """Write final _opt.xyz and log closing summary for geometry optimizers."""
    base, _ = os.path.splitext(job.output)
    opt_file = base + "_opt.xyz"
    write_xyz(opt_file, [job.atoms], energies=[energy])
    if job.params.verbose != 1 and job._last_iter_info is not None:
        job.log_info(job._last_iter_info)
    info = [f"\n{summary}\n"]
    if job.params.log_final_paths:
        prefix = "\n" if leading_blank else ""
        info.extend([
            f"{prefix}{final_path_label} {opt_file}\n",
            f"{traj_label} {opt_traj_file}\n",
        ])
    job.log_info(info)
