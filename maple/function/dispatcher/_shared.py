# -*- coding: utf-8 -*-
"""Shared math, logging, alignment, L-BFGS, Hessian-update, and XYZ utilities for dispatchers."""
from contextlib import nullcontext
import os
from typing import List, Optional, Tuple

import numpy as np
from ase import Atoms

from maple.function.calculator._inputs import _state
from maple.function.read.filereader.pdb_reader import write_pdb, write_pdb_model, write_pdb_trajectory

BOHR_TO_ANG = 0.529177210903
KCAL_PER_EH = 627.509474


def log_error(error_message, output: str) -> None:
    with open(output, "a") as f:
        f.write(f"ERROR: {error_message}\n")


def log_info(info_message, output: str) -> None:
    with open(output, "a") as f:
        f.write(info_message if isinstance(info_message, str) else "".join(str(x) for x in info_message))


def to_numpy_f64(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64, copy=False)
    except Exception:
        pass
    return float(x) if np.isscalar(x) else np.asarray(x, dtype=np.float64)


to_f64 = to_numpy_f64


def vec1d(x, n_expected: Optional[int] = None) -> np.ndarray:
    v = to_numpy_f64(x).reshape(-1)
    if n_expected is not None and v.size != n_expected:
        raise ValueError(f"Expected size {n_expected}, got {v.size}")
    return v


v1 = vec1d


def masses_D(atoms: Atoms) -> np.ndarray:
    """Diagonal scaling D = 1/sqrt(m_i) (3N): q_mw = q_cart/D, g_mw = D*g_cart, H_mw = D H_cart D."""
    m = to_numpy_f64(atoms.get_masses())
    return vec1d(1.0 / np.sqrt(np.repeat(np.where(m > 0.0, m, 1.0), 3)))


def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def unit(v: np.ndarray, eps: float = 1e-16) -> np.ndarray:
    n = norm(v)
    return np.zeros_like(v) if n < eps else v / n


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Align Q onto P (both (N, 3)) with a proper rotation (det(R) = +1). Returns (Q_aligned, rmsd, R, t)."""
    P, Q = np.asarray(P, dtype=np.float64), np.asarray(Q, dtype=np.float64)
    if P.shape != Q.shape or P.shape[1] != 3:
        raise ValueError("P and Q must have shape (N,3)")
    Pc, Qc = P.mean(axis=0), Q.mean(axis=0)
    V, _, Wt = np.linalg.svd((Q - Qc).T @ (P - Pc))
    if np.linalg.det(V @ Wt) < 0.0:
        V[:, -1] *= -1.0
    R = V @ Wt
    t = Pc - Qc @ R
    Q_aligned = Q @ R + t
    diff = P - Q_aligned
    return Q_aligned, float(np.sqrt((diff * diff).sum() / P.shape[0])), R, t


def bfgs_update(H: np.ndarray, s: np.ndarray, y: np.ndarray, symmetrize: bool = False) -> np.ndarray:
    H = to_numpy_f64(H)
    s, y = vec1d(s), vec1d(y, vec1d(s).size)
    ys = float(np.dot(y, s))
    if ys <= 1e-12:
        return H
    Hs = H @ s
    sHs = float(np.dot(s, Hs))
    if sHs <= 1e-12:
        return H
    H_new = H + np.outer(y, y) / ys - np.outer(Hs, Hs) / sHs
    return 0.5 * (H_new + H_new.T) if symmetrize else H_new


def bofill_update(H: np.ndarray, s: np.ndarray, y: np.ndarray, symmetrize: bool = False) -> np.ndarray:
    H = to_numpy_f64(H)
    s, y = vec1d(s), vec1d(y, vec1d(s).size)
    s2, y2 = float(np.dot(s, s)), float(np.dot(y, y))
    if s2 <= 1e-16 or y2 <= 1e-16:
        return H
    z = y - H @ s
    z2, sz = float(np.dot(z, z)), float(np.dot(s, z))
    psb = (np.outer(z, s) + np.outer(s, z)) / s2 - (sz / (s2 * s2)) * np.outer(s, s)
    if abs(sz) > 1e-8 and z2 > 1e-16:
        ms = np.outer(z, z) / sz
        phi = float(np.clip(1.0 - (sz * sz) / (s2 * z2), 0.0, 1.0))
        H_new = H + (1.0 - phi) * ms + phi * psb
    else:
        H_new = H + psb
    return 0.5 * (H_new + H_new.T) if symmetrize else H_new


def newton_1d(fn, lambda_0: float, maxiter: int = 50, tol: float = 1e-10) -> float:
    lam = float(lambda_0)
    for _ in range(maxiter):
        f = float(fn(lam))
        if abs(f) < tol:
            break
        h = 1e-4 * max(1.0, abs(lam))
        df = (float(fn(lam + h)) - f) / h
        if abs(df) < 1e-16:
            lam *= 0.5
            continue
        lam -= f / df
    return lam


class LBFGSDriver:
    """Lightweight L-BFGS driver (two-loop recursion, max-component clipping, no line search)."""

    def __init__(self, m=5, curvature=70.0, maxstep=0.2):
        self.m, self.H0, self.maxstep = m, 1.0 / curvature, maxstep
        self.S, self.Y, self.rhos = [], [], []

    def two_loop(self, grad: np.ndarray) -> np.ndarray:
        q = grad.copy()
        alpha = []
        for s, y, rho in reversed(list(zip(self.S, self.Y, self.rhos))):
            a = rho * np.dot(s, q)
            alpha.append(a)
            q -= a * y
        gamma = self.H0 if not self.Y else np.dot(self.Y[-1], self.S[-1]) / (np.dot(self.Y[-1], self.Y[-1]) + 1e-20)
        z = gamma * q
        for (s, y, rho), a in zip(zip(self.S, self.Y, self.rhos), reversed(alpha)):
            z += s * (a - rho * np.dot(y, z))
        return -z

    def update(self, s: np.ndarray, y: np.ndarray):
        self.S.append(s.copy())
        self.Y.append(y.copy())
        self.rhos.append(1.0 / (np.dot(y, s) + 1e-20))
        if len(self.S) > self.m:
            self.S.pop(0); self.Y.pop(0); self.rhos.pop(0)

    def step_limit(self, step: np.ndarray) -> np.ndarray:
        m = np.max(np.abs(step))
        return step * (self.maxstep / m) if m > self.maxstep else step

    def should_stop(self, grad, fmax_th=1e-3, frms_th=5e-4) -> bool:
        return bool(np.max(np.abs(grad)) < fmax_th and np.sqrt(np.mean(grad ** 2)) < frms_th)

    def ci_should_stop(self, regular_Fp, ci_F) -> bool:
        maxFp = float(np.max(np.abs(regular_Fp))) if regular_Fp.size else 0.0
        rmsFp = float(np.sqrt(np.mean(regular_Fp ** 2))) if regular_Fp.size else 0.0
        maxF = float(np.max(np.abs(ci_F))) if ci_F.size else 0.0
        rmsF = float(np.sqrt(np.mean(ci_F ** 2))) if ci_F.size else 0.0
        return maxFp < self.fmax_reg and rmsFp < self.frms_reg and maxF < self.fmax_ci and rmsF < self.frms_ci


def atoms_to_xyz(atoms: Atoms) -> str:
    return "\n".join(f"{s:<2} {x:14.6f} {y:14.6f} {z:14.6f}" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions())) + "\n"


def _format_xyz_frame(at: Atoms, comment: str, energy: Optional[float] = None, force: Optional[np.ndarray] = None) -> str:
    pos, symbols = at.get_positions(), at.get_chemical_symbols()
    parts = [comment]
    if energy is not None:
        parts.extend((f"Energy = {energy:.10f}", "energy_unit=Hartree"))
    charge, mult = _state(at)
    parts.append(f"charge={charge:.17g} mult={int(mult)}")
    if at.cell.rank:
        lat = " ".join(f"{v:.12g}" for v in at.cell.array.reshape(-1))
        pbc = " ".join("T" if fl else "F" for fl in at.pbc)
        parts.append(f'Lattice="{lat}" pbc="{pbc}"')
    if force is not None:
        kind = "constraint_adjusted" if at.constraints else "raw"
        parts.extend(("Properties=species:S:1:pos:R:3:forces:R:3", f"force_unit=Hartree/Angstrom force_kind={kind}"))
    lines = [f"{len(symbols)}\n", "  ".join(parts) + "\n"]
    if force is None:
        lines.extend(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n" for s, (x, y, z) in zip(symbols, pos))
    else:
        lines.extend(f"{s:2s} {x: .10f} {y: .10f} {z: .10f} {fx: .10f} {fy: .10f} {fz: .10f}\n" for s, (x, y, z), (fx, fy, fz) in zip(symbols, pos, force))
    return "".join(lines)


def write_xyz(
    filename,
    atoms_list: List[Atoms],
    energies: Optional[List[float]] = None,
    mode: str = "w",
    start_index: int = 0,
    forces: Optional[List[np.ndarray]] = None,
    comments: Optional[List[str]] = None,
) -> None:
    if atoms_list and atoms_list[0].info.get("pdb_template"):
        write_pdb_trajectory(filename, atoms_list, energies=energies, mode=mode, start_index=start_index)
        return
    blocks = [
        _format_xyz_frame(
            at,
            comments[i] if comments is not None else f"Image {start_index + i}",
            None if energies is None else energies[i],
            None if forces is None else forces[i],
        )
        for i, at in enumerate(atoms_list)
    ]
    with (nullcontext(filename) if hasattr(filename, "write") else open(filename, mode)) as f:
        f.writelines(blocks)
        f.flush()


def write_single_xyz(filename: str, atoms: Atoms, energy: Optional[float] = None, iteration: Optional[int] = None, forces=None) -> None:
    if atoms.info.get("pdb_template"):
        write_pdb(filename, atoms, atoms.info["pdb_template"])
        return
    comment = f"Iteration {iteration}" if iteration is not None else "Image 0"
    write_xyz(filename, [atoms], energies=None if energy is None else [energy], forces=None if forces is None else [forces], comments=[comment])


def append_xyz_frame(filename: str, atoms: Atoms, energy: Optional[float] = None, iteration: int = 0, forces=None, label: str = "Iteration", overwrite_le: int = 0) -> None:
    mode = "w" if iteration <= overwrite_le else "a"
    if atoms.info.get("pdb_template"):
        remark = f"{label} {iteration}" + (f"  Energy = {energy:.10f}" if energy is not None else "")
        with open(filename, mode, encoding="utf-8") as f:
            write_pdb_model(f, atoms, atoms.info["pdb_template"], model_index=iteration + 1, remark=remark)
        return
    write_xyz(filename, [atoms], energies=None if energy is None else [energy], mode=mode,
              forces=None if forces is None else [forces], comments=[f"{label} {iteration}"])


def write_all_images_xyz(filename: str, images: List[Atoms], energies: Optional[List[float]] = None, iteration: int = 0, forces=None) -> None:
    if iteration == 0 and os.path.exists(filename):
        os.remove(filename)
    if images and images[0].info.get("pdb_template"):
        with open(filename, "a", encoding="utf-8") as f:
            for i, at in enumerate(images):
                tpl = at.info.get("pdb_template") or images[0].info["pdb_template"]
                E = None if energies is None else energies[i]
                remark = f"Iter {iteration} Image {i}" + (f"  Energy = {E:.10f}" if E is not None else "")
                write_pdb_model(f, at, tpl, model_index=iteration * len(images) + i + 1, remark=remark)
        return
    comments = [f"Iter {iteration} Image {i}" for i in range(len(images))]
    write_xyz(filename, images, energies=energies, mode="a", forces=forces, comments=comments)
