"""Shared geometry, path interpolation, IDPP, L-BFGS, and batched evaluation utilities for TS methods."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from ase import Atoms


def to_numpy_f64(x):
    """Convert numpy/torch/list/scalar to float64 numpy array or float."""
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


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Align Q onto P via Kabsch SVD; returns (Q_aligned, rmsd, R, t)."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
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


def write_xyz(filename: str, images: List[Atoms], energies: Optional[List[float]] = None) -> None:
    """Write a multi-frame XYZ trajectory."""
    with open(filename, "w") as f:
        for i, at in enumerate(images):
            pos = to_numpy_f64(at.get_positions())
            symbols = at.get_chemical_symbols()
            f.write(f"{len(symbols)}\n")
            f.write(f"Image {i}  Energy = {energies[i]:.8f}\n" if energies is not None else f"Image {i}\n")
            for s, (x, y, z) in zip(symbols, pos):
                f.write(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n")


def write_all_images_xyz(
    filename: str, images: List[Atoms], energies: Optional[List[float]] = None, iteration: int = 0
) -> None:
    """Append all current images to an XYZ trajectory file."""
    if iteration == 0 and os.path.exists(filename):
        os.remove(filename)
    with open(filename, "a") as f:
        for i, at in enumerate(images):
            pos = to_numpy_f64(at.get_positions())
            symbols = at.get_chemical_symbols()
            f.write(f"{len(symbols)}\n")
            if energies is not None:
                f.write(f"Iter {iteration} Image {i}  Energy = {energies[i]:.10f}\n")
            else:
                f.write(f"Iter {iteration} Image {i}\n")
            for s, (x, y, z) in zip(symbols, pos):
                f.write(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n")


def atoms_to_xyz_block(atoms: Atoms) -> str:
    """Format atomic coordinates for log output."""
    return "\n".join(
        f"{s:<2} {x:14.6f} {y:14.6f} {z:14.6f}"
        for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions())
    ) + "\n"


def inherit_attrs(src: Atoms, dst: Atoms) -> None:
    """Copy calculator reference and threshold attributes from src to dst."""
    if getattr(src, "calc", None) is not None:
        dst.calc = src.calc
    for name in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))


def copy_atoms_with_calc(src: Atoms) -> Atoms:
    dst = src.copy()
    inherit_attrs(src, dst)
    return dst


def pack_internal(images: List[Atoms]) -> np.ndarray:
    """Flatten internal images (1..N-2) Cartesian coordinates into a 1D vector."""
    arrs = [to_numpy_f64(images[i].get_positions()).reshape(-1) for i in range(1, len(images) - 1)]
    return np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.float64)


def unpack_internal(x: np.ndarray, images: List[Atoms]) -> None:
    """Write flattened internal coordinate vector back into images[1:-1]."""
    offset = 0
    for i in range(1, len(images) - 1):
        n = len(images[i]) * 3
        images[i].set_positions(x[offset:offset + n].reshape(-1, 3))
        offset += n


def rms_force(forces_list: List[np.ndarray]) -> float:
    """RMS of projected forces over all DOFs of internal images."""
    arrs = [F.reshape(-1) for i, F in enumerate(forces_list) if 0 < i < len(forces_list) - 1]
    if not arrs:
        return 0.0
    v = np.concatenate(arrs)
    return float(np.sqrt(np.mean(v * v)))


def compute_distances(images: List[Atoms]) -> List[float]:
    """Straight-line Euclidean distances between consecutive images."""
    return [
        float(np.linalg.norm(to_numpy_f64(images[i + 1].get_positions()) - to_numpy_f64(images[i].get_positions())))
        for i in range(len(images) - 1)
    ]


def determine_insertion_plan(distances: List[float], n_to_insert: int) -> List[Tuple[int, int]]:
    """Distribute n_to_insert images into largest-gap segments proportionally."""
    counts = [0] * len(distances)
    for _ in range(n_to_insert):
        max_idx = max(range(len(distances)), key=lambda i: distances[i] / (counts[i] + 1))
        counts[max_idx] += 1
    return [(i, c) for i, c in enumerate(counts) if c > 0]


def insert_images_by_plan(images: List[Atoms], plan: List[Tuple[int, int]]) -> List[Atoms]:
    """Insert linearly interpolated images according to plan."""
    new_images = list(images)
    for seg_idx, count in sorted(plan, key=lambda x: x[0], reverse=True):
        pos1 = to_numpy_f64(new_images[seg_idx].get_positions())
        pos2 = to_numpy_f64(new_images[seg_idx + 1].get_positions())
        inserted = []
        for k in range(1, count + 1):
            lam = k / (count + 1)
            atom = copy_atoms_with_calc(new_images[seg_idx])
            atom.set_positions((1.0 - lam) * pos1 + lam * pos2)
            inserted.append(atom)
        for idx, img in enumerate(inserted):
            new_images.insert(seg_idx + 1 + idx, img)
    return new_images


def eval_images_ef(
    images: List[Atoms],
    *,
    endpoint_e0: Optional[float] = None,
    endpoint_e1: Optional[float] = None,
) -> Tuple[List[float], List[Optional[np.ndarray]]]:
    """Evaluate energies and forces for internal images, batching via calculate_many when supported."""
    e0 = float(images[0].get_potential_energy(force_consistent=True)) if endpoint_e0 is None else endpoint_e0
    e1 = float(images[-1].get_potential_energy(force_consistent=True)) if endpoint_e1 is None else endpoint_e1
    inner = images[1:-1]
    calc = inner[0].calc if inner else None
    can_batch = (
        len(inner) > 1
        and calc is not None
        and bool(getattr(calc, "supports_batch_energy_forces", False))
        and callable(getattr(calc, "calculate_many", None))
        and all(at.calc is calc and not at.constraints for at in inner)
    )
    if can_batch:
        batch = calc.calculate_many(inner, properties=("energy", "forces"))
        Es = [e0] + [float(v) for v in batch.energies] + [e1]
        raw_f: List[Optional[np.ndarray]] = [None] + [to_numpy_f64(f) for f in batch.forces] + [None]
        return Es, raw_f
    Es = [e0] + [float(at.get_potential_energy(force_consistent=True)) for at in inner] + [e1]
    raw_f = [None] + [to_numpy_f64(at.get_forces()) for at in inner] + [None]
    return Es, raw_f


def check_endpoint_updates_3pt(energies: List[float], ep_e_drop: float) -> Tuple[Optional[int], Optional[int]]:
    """3-point monotonic endpoint trim check used by AutoNEB."""
    n = len(energies)
    if n < 4:
        return None, None
    new_start = None
    if energies[1] < energies[0] - ep_e_drop:
        new_start = 2 if energies[2] < energies[1] - ep_e_drop else 1
    new_end = None
    if energies[-2] < energies[-1] - ep_e_drop:
        new_end = n - 3 if energies[-3] < energies[-2] - ep_e_drop else n - 2
    return new_start, new_end


def align_path_inplace(images: List[Atoms], mode: str = "chain") -> List[float]:
    """Align internal images via Kabsch ('first'/'reactant', 'chain', or 'centroid')."""
    if mode == "centroid":
        ref = np.mean([to_numpy_f64(img.get_positions()) for img in images], axis=0)
    else:
        ref = to_numpy_f64(images[0].get_positions())
    rmsds = []
    for i in range(1, len(images) - 1):
        Q = to_numpy_f64(images[i].get_positions())
        aligned, rmsd, _, _ = kabsch_align(ref, Q)
        images[i].set_positions(aligned)
        rmsds.append(rmsd)
        if mode == "chain":
            ref = aligned
    return rmsds


def linear_reparam(images: List[Atoms]) -> None:
    """Reparameterize a path to equal arclength by piecewise-linear resampling (endpoints fixed)."""
    M = len(images)
    if M <= 2:
        return
    X = [img.get_positions().copy() for img in images]
    s = np.zeros(M, dtype=np.float64)
    for i in range(1, M):
        s[i] = s[i - 1] + np.linalg.norm(X[i] - X[i - 1])
    if s[-1] <= 1e-15:
        return
    for k, sk in enumerate(np.linspace(0.0, s[-1], M)[1:-1], start=1):
        j = int(np.clip(np.searchsorted(s, sk) - 1, 0, M - 2))
        ds = s[j + 1] - s[j]
        lam = 0.0 if ds < 1e-16 else (sk - s[j]) / ds
        images[k].set_positions((1.0 - lam) * X[j] + lam * X[j + 1])


def project_out_rigidbody_forces(
    forces: np.ndarray, positions: np.ndarray, masses: np.ndarray, tol: float = 1e-10
) -> np.ndarray:
    """Remove rigid translation and rotation modes from forces via mass-weighted SVD."""
    N = positions.shape[0]
    sqrtm = np.sqrt(masses).reshape(-1, 1)
    r = positions - (positions * masses.reshape(-1, 1)).sum(axis=0) / masses.sum()
    B = np.zeros((3 * N, 6), dtype=np.float64)
    for a in range(N):
        s = float(sqrtm[a, 0])
        x, y, z = r[a]
        i3 = 3 * a
        B[i3:i3 + 3, 0:3] = s * np.eye(3)
        B[i3:i3 + 3, 3:6] = s * np.array([[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]])
    Fmw = (forces * sqrtm).reshape(-1)
    U, S, _ = np.linalg.svd(B, full_matrices=False)
    if S.size == 0 or S.max() <= 0.0:
        return forces.copy()
    Q = U[:, :int(np.sum(S > tol * S.max()))]
    return ((Fmw - Q @ (Q.T @ Fmw)).reshape(-1, 3) / sqrtm)


class LBFGSDriver:
    """Simple L-BFGS optimizer for projected NEB/GSM gradients (no line search)."""

    def __init__(self, m: int = 5, curvature: float = 70.0, maxstep: float = 0.2):
        self.m = m
        self.H0 = 1.0 / curvature
        self.maxstep = maxstep
        self.S: List[np.ndarray] = []
        self.Y: List[np.ndarray] = []
        self.rhos: List[float] = []

    def two_loop(self, grad: np.ndarray) -> np.ndarray:
        q = grad.copy()
        alpha = []
        for s, y, rho in reversed(list(zip(self.S, self.Y, self.rhos))):
            a = rho * np.dot(s, q)
            alpha.append(a)
            q -= a * y
        gamma = (
            self.H0
            if not self.Y
            else np.dot(self.Y[-1], self.S[-1]) / (np.dot(self.Y[-1], self.Y[-1]) + 1e-20)
        )
        z = gamma * q
        for (s, y, rho), a in zip(zip(self.S, self.Y, self.rhos), reversed(alpha)):
            z += s * (a - rho * np.dot(y, z))
        return -z

    def update(self, s: np.ndarray, y: np.ndarray, min_sy: Optional[float] = None) -> None:
        sy = float(np.dot(y, s))
        if min_sy is not None and sy <= min_sy:
            return
        rho = 1.0 / (sy + (0.0 if min_sy is not None else 1e-20))
        self.S.append(s.copy())
        self.Y.append(y.copy())
        self.rhos.append(rho)
        if len(self.S) > self.m:
            self.S.pop(0)
            self.Y.pop(0)
            self.rhos.pop(0)

    def step_limit(self, step: np.ndarray) -> np.ndarray:
        max_disp = float(np.max(np.abs(step))) if step.size else 0.0
        if max_disp > self.maxstep:
            step = step * (self.maxstep / max_disp)
        return step

    def should_stop(self, grad: np.ndarray, fmax_th: float = 1e-3, frms_th: float = 5e-4) -> bool:
        return (float(np.max(np.abs(grad))) < fmax_th) and (float(np.sqrt(np.mean(grad ** 2))) < frms_th)

    def ci_should_stop(self, regular_Fp: np.ndarray, ci_F: np.ndarray) -> bool:
        maxFp = float(np.max(np.abs(regular_Fp))) if regular_Fp.size else 0.0
        rmsFp = float(np.sqrt(np.mean(regular_Fp ** 2))) if regular_Fp.size else 0.0
        maxF = float(np.max(np.abs(ci_F))) if ci_F.size else 0.0
        rmsF = float(np.sqrt(np.mean(ci_F ** 2))) if ci_F.size else 0.0
        return (maxFp < self.fmax_reg) and (rmsFp < self.frms_reg) and (maxF < self.fmax_ci) and (rmsF < self.frms_ci)


# =============================================================================
# IDPP Interpolation Smoothing (vectorized with np.add.at)
# =============================================================================

@dataclass
class IDPPParams:
    max_steps: int = 300
    step_size: float = 0.01
    r_cut: float = 12.0
    eps: float = 1e-8
    w_power: float = 2.0


def _pair_indices(n_atoms: int) -> np.ndarray:
    """Return upper-triangular (i<j) index pairs as (M, 2)."""
    ii, jj = np.triu_indices(n_atoms, k=1)
    return np.stack([ii, jj], axis=1).astype(np.int32)


def _idpp_targets(P0: np.ndarray, P1: np.ndarray, n_inner: int) -> List[np.ndarray]:
    """Interpolate target inverse pair distances for internal images."""
    pairs = _pair_indices(P0.shape[0])
    inv0 = 1.0 / np.maximum(np.linalg.norm(P0[pairs[:, 0]] - P0[pairs[:, 1]], axis=1), 1e-8)
    inv1 = 1.0 / np.maximum(np.linalg.norm(P1[pairs[:, 0]] - P1[pairs[:, 1]], axis=1), 1e-8)
    return [(1.0 - k / (n_inner + 1)) * inv0 + (k / (n_inner + 1)) * inv1 for k in range(1, n_inner + 1)]


def run_idpp_smoothing(images: List[Atoms], idpp_params: Optional[IDPPParams] = None) -> List[Atoms]:
    """L-BFGS IDPP smoothing on internal images with vectorized pair-gradient scatter."""
    n_img = len(images)
    n_inner = n_img - 2
    if n_inner <= 0:
        return images
    params = idpp_params or IDPPParams()
    coords = [to_numpy_f64(img.get_positions()) for img in images]
    n_atoms = coords[0].shape[0]
    pairs = _pair_indices(n_atoms)
    targets = _idpp_targets(coords[0], coords[-1], n_inner)
    x = np.concatenate([coords[i].reshape(-1) for i in range(1, n_img - 1)])

    def compute_grad(vec: np.ndarray) -> np.ndarray:
        grad = np.zeros_like(vec)
        stride = n_atoms * 3
        for k in range(n_inner):
            Xi = vec[k * stride:(k + 1) * stride].reshape(n_atoms, 3)
            Rij = Xi[pairs[:, 0]] - Xi[pairs[:, 1]]
            dij = np.linalg.norm(Rij, axis=1) + 1e-12
            dE_dd = -2.0 * (1.0 / dij - targets[k]) / (dij * dij)
            g_pair = dE_dd[:, None] * (Rij / dij[:, None])
            g_atoms = np.zeros_like(Xi)
            np.add.at(g_atoms, pairs[:, 0], g_pair)
            np.add.at(g_atoms, pairs[:, 1], -g_pair)
            grad[k * stride:(k + 1) * stride] = g_atoms.reshape(-1)
        return grad

    driver = LBFGSDriver(m=7, curvature=1.0, maxstep=0.1)
    grad = compute_grad(x)
    for _ in range(params.max_steps):
        step = driver.step_limit(driver.two_loop(grad))
        x_new = x + step
        grad_new = compute_grad(x_new)
        driver.update(x_new - x, grad_new - grad, min_sy=1e-12)
        x, grad = x_new, grad_new
        if float(np.sqrt(np.mean(grad * grad))) < params.eps:
            break

    unpack_internal(x, images)
    return images
