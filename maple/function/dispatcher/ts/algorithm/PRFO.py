# -*- coding: utf-8 -*-
"""PRFO (Partitioned Rational Function Optimization) for TS search (RS-PRFO in MW coordinates)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from ._common import atoms_to_xyz_block, to_numpy_f64, vec1d
from .logger import log_info


def _mass_weighted_optimization_basis(atoms: Atoms, *, project_rigid_modes: bool) -> tuple[np.ndarray, int]:
    """Return an orthonormal optimization basis in mass-weighted coordinates (opt-in rigid removal)."""
    n3 = 3 * len(atoms)
    if not project_rigid_modes:
        return np.eye(n3, dtype=np.float64), 0
    if np.any(atoms.get_pbc()) or bool(getattr(atoms, "constraints", None)):
        raise ValueError(
            "PRFO rigid-mode projection is implemented only for isolated "
            "unconstrained molecules. Disable project_rigid_modes for periodic, "
            "constrained, or laboratory-frame-dependent potentials."
        )
    masses = to_numpy_f64(atoms.get_masses())
    if masses.shape != (len(atoms),) or not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("PRFO rigid-mode projection requires finite positive atomic masses.")
    positions = to_numpy_f64(atoms.get_positions())
    if positions.shape != (len(atoms), 3) or not np.all(np.isfinite(positions)):
        raise ValueError("PRFO rigid-mode projection requires finite positions.")
    com = np.sum(positions * masses[:, None], axis=0) / np.sum(masses)

    rigid = np.zeros((n3, 6), dtype=np.float64)
    for idx, (mass, pos) in enumerate(zip(masses, positions)):
        rm = np.sqrt(mass)
        rel = pos - com
        blk = slice(3 * idx, 3 * idx + 3)
        rigid[blk, :3] = rm * np.eye(3)
        rigid[blk, 3:] = rm * np.asarray(
            [[0.0, -rel[2], rel[1]], [rel[2], 0.0, -rel[0]], [-rel[1], rel[0], 0.0]],
            dtype=np.float64,
        )

    left_vectors, svals, _ = np.linalg.svd(rigid, full_matrices=True)
    rank = int(np.count_nonzero(svals > np.finfo(np.float64).eps * max(rigid.shape) * svals[0])) if svals.size else 0
    return left_vectors[:, rank:], rank


def _write_single_xyz(filename: str, atoms: Atoms, comment: str, mode: str = "w") -> None:
    pos = to_numpy_f64(atoms.get_positions())
    symbols = atoms.get_chemical_symbols()
    with open(filename, mode) as f:
        f.write(f"{len(symbols)}\n{comment}\n")
        for s, (x, y, z) in zip(symbols, pos):
            f.write(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n")


def write_xyz(filename: str, atoms: Atoms, energy: Optional[float] = None, iteration: Optional[int] = None):
    parts = ([f"Iteration {iteration}"] if iteration is not None else []) + (
        [f"Energy = {energy:.10f}"] if energy is not None else []
    )
    _write_single_xyz(filename, atoms, "  ".join(parts) if parts else "TS optimization", mode="w")


def append_xyz_trajectory(filename: str, atoms: Atoms, energy: Optional[float] = None, iteration: int = 0):
    if iteration == 0 and os.path.exists(filename):
        os.remove(filename)
    comment = f"Iteration {iteration}  Energy = {energy:.10f}" if energy is not None else f"Iteration {iteration}"
    _write_single_xyz(filename, atoms, comment, mode="a")


def prfo_step(
    H, g, is_ts=False, target_mode=None, trust_radius=0.2,
    evals_eps=1e-10, mu_margin=1e-8, max_bisect_it=60, pre_eig=None,
):
    """Dual-shift PRFO trust-region step in the same coordinates as (H, g)."""
    H = to_numpy_f64(H)
    if H.ndim == 3 and H.shape[0] == 1:
        H = H[0]
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"H must be square 2D, got shape={H.shape}")
    n = H.shape[0]
    g = vec1d(g, n)

    if pre_eig is not None:
        w, V, gp = vec1d(pre_eig[0], n), to_numpy_f64(pre_eig[1]), vec1d(pre_eig[2], n)
        if V.shape != (n, n):
            raise ValueError("pre_eig V has wrong shape.")
    else:
        w, V = np.linalg.eigh(H)
        gp = V.T @ g

    tiny = np.abs(w) < evals_eps
    w = np.where(tiny & (w == 0.0), evals_eps, np.where(tiny & (w != 0.0), np.sign(w) * evals_eps, w))

    if is_ts:
        if target_mode is None:
            neg_idx = int(np.argmin(w))
            j = neg_idx if w[neg_idx] < -1e-6 else int(np.argmax(np.abs(gp)))
        else:
            j = int(target_mode)
        minus_idx = np.array([j], dtype=int)
        plus_mask = np.ones(n, dtype=bool)
        plus_mask[minus_idx] = False
        plus_idx = np.where(plus_mask)[0]
    else:
        minus_idx, plus_idx = np.array([], dtype=int), np.arange(n, dtype=int)

    def _safe_denom(d):
        return np.where(np.abs(d) < evals_eps, np.sign(d) * evals_eps, d)

    def unconstrained_component(idx, sigma_sign):
        if idx.size == 0:
            return np.zeros(0, dtype=np.float64), 0.0, np.zeros(0), np.zeros(0)
        w_tilde, num = sigma_sign * w[idx], sigma_sign * gp[idx]
        s_unc = -num / _safe_denom(w_tilde)
        return s_unc, float(np.dot(s_unc, s_unc)), w_tilde, num

    s_unc_m, n2_m, wt_m, num_m = unconstrained_component(minus_idx, -1.0)
    s_unc_p, n2_p, wt_p, num_p = unconstrained_component(plus_idx, +1.0)
    total_unc, R2 = n2_m + n2_p, trust_radius * trust_radius

    if total_unc <= R2:
        s_p = np.zeros(n, dtype=np.float64)
        if minus_idx.size:
            s_p[minus_idx] = s_unc_m
        if plus_idx.size:
            s_p[plus_idx] = s_unc_p
        return V @ s_p

    alpha = float(np.clip(n2_m / total_unc if total_unc > 0.0 else 0.5, 0.05, 0.95))

    def solve_mu_for_norm2(target_norm2, w_tilde, num):
        if num.size == 0:
            return 0.0, np.zeros(0, dtype=np.float64)
        s_unc = -num / _safe_denom(w_tilde)
        if float(np.dot(s_unc, s_unc)) <= target_norm2:
            return 0.0, s_unc

        def F(mu):
            return np.sum((num / _safe_denom(w_tilde - mu)) ** 2)

        wt_min = float(np.min(w_tilde))
        b = wt_min - mu_margin
        Fb = F(b)
        if not np.isfinite(Fb) or Fb > 1e300:
            b = wt_min - 1e-4
        a = b - 1.0
        for _ in range(60):
            if F(a) <= target_norm2:
                break
            a -= max(1.0, abs(a) * 0.5)
        lo, hi = a, b
        for _ in range(max_bisect_it):
            mid = 0.5 * (lo + hi)
            Fm = F(mid)
            if Fm > target_norm2:
                hi = mid
            else:
                lo = mid
            if abs(Fm - target_norm2) <= 1e-12 * max(1.0, target_norm2) or abs(hi - lo) < 1e-12:
                break
        mu_star = 0.5 * (lo + hi)
        return mu_star, -num / _safe_denom(w_tilde - mu_star)

    _, s_part_m = solve_mu_for_norm2(alpha * R2, wt_m, num_m)
    _, s_part_p = solve_mu_for_norm2((1.0 - alpha) * R2, wt_p, num_p)
    s_p = np.zeros(n, dtype=np.float64)
    if minus_idx.size:
        s_p[minus_idx] = s_part_m
    if plus_idx.size:
        s_p[plus_idx] = s_part_p
    return V @ s_p


def calculate_Hessian(atoms: Atoms):
    return to_numpy_f64(atoms.calc.get_hessian(atoms))


def _bfgs_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    H, s = to_numpy_f64(H), vec1d(s)
    y = vec1d(y, s.size)
    ys = float(y.dot(s))
    if ys <= 1e-12:
        return H
    Hs = H.dot(s)
    sHs = float(s.dot(Hs))
    if sHs <= 1e-12:
        return H
    H_new = H + np.outer(y, y) / ys - np.outer(Hs, Hs) / sHs
    return 0.5 * (H_new + H_new.T)


def _bofill_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    H, s = to_numpy_f64(H), vec1d(s)
    y = vec1d(y, s.size)
    s2, y2 = float(np.dot(s, s)), float(np.dot(y, y))
    if s2 <= 1e-16 or y2 <= 1e-16:
        return H
    z = y - H.dot(s)
    z2, sz = float(np.dot(z, z)), float(np.dot(s, z))
    psb = (np.outer(z, s) + np.outer(s, z)) / s2 - (sz / (s2 * s2)) * np.outer(s, s)
    if abs(sz) > 1e-8 and z2 > 1e-16:
        ms = np.outer(z, z) / sz
        phi = float(np.clip(1.0 - (sz * sz) / (s2 * z2), 0.0, 1.0))
    else:
        ms, phi = np.zeros_like(H), 1.0
    H_new = H + (1.0 - phi) * ms + phi * psb
    return 0.5 * (H_new + H_new.T)


@dataclass
class PRFOParams:
    max_iter: int = 256
    trust_radius: float = 0.2
    trust_min: float = 1e-3
    trust_max: float = 1.0
    eta_shrink: float = 0.75
    eta_expand: float = 1.75
    evals_eps: float = 1e-10
    mu_margin: float = 1e-8
    max_bisect_it: int = 60
    recalc: int = 1
    hessian_update: str = "bofill"
    project_rigid_modes: bool = False
    f_max_th: float = 9.5e-3
    f_rms_th: float = 5e-3
    dp_max_th: float = 1.8e-3
    dp_rms_th: float = 1.2e-3


class PRFO(JobABC):
    """Transition state search using Dual-Shift PRFO with trust region adaptation."""

    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = self._init_params(PRFOParams, paras, ("prfo", "PRFO", "ts"))
        self.params.recalc = max(1, int(self.params.recalc))
        self.params.hessian_update = str(self.params.hessian_update).lower()
        if self.params.hessian_update not in {"bofill", "bfgs"}:
            raise ValueError("Hessian update method must be 'bofill' or 'bfgs'.")
        if not isinstance(self.params.project_rigid_modes, (bool, np.bool_)):
            raise TypeError("project_rigid_modes must be a boolean.")
        for attr in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
            if hasattr(atoms, attr):
                setattr(self.params, attr, getattr(atoms, attr))
        self.tracked_mode_vec_mw = None
        self.tracked_mode_idx = None

    def atoms_to_xyz(self, atoms: Atoms) -> str:
        return atoms_to_xyz_block(atoms)

    def check_convergence(self, atoms: Atoms) -> bool:
        p = self.params
        return (
            atoms.max_f <= p.f_max_th
            and atoms.rms_f <= p.f_rms_th
            and atoms.max_dp <= p.dp_max_th
            and atoms.rms_dp <= p.dp_rms_th
        )

    def check_saddle_curvature(self, atoms: Atoms) -> bool:
        """Require a fresh index-one Hessian before reporting TS convergence."""
        from ...frequency.frequency import HARTREE_AMU_ANGSTROM2_TO_CM1

        self.last_saddle_curvature = None
        if bool(getattr(atoms, "constraints", None)):
            raise ValueError("PRFO saddle certification does not support constraints.")
        hessian_fn = getattr(atoms.calc, "get_hessian", None)
        if not callable(hessian_fn):
            raise ValueError("PRFO saddle certification requires get_hessian.")
        hessian = np.asarray(hessian_fn(atoms), dtype=np.float64)
        self.log_numerical_hessian_diagnostics(atoms.calc)
        n3 = 3 * len(atoms)
        if hessian.shape != (n3, n3) or not np.isfinite(hessian).all():
            raise ValueError("Final PRFO Hessian must be finite and have shape (3N,3N).")
        if np.max(np.abs(hessian - hessian.T)) > 1e-8 * max(1.0, float(np.max(np.abs(hessian)))):
            raise ValueError("Final PRFO Hessian has unresolved asymmetry.")
        masses = np.repeat(np.asarray(atoms.get_masses(), dtype=np.float64), 3)
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("PRFO saddle certification requires finite positive masses.")
        basis, rigid_rank = _mass_weighted_optimization_basis(atoms, project_rigid_modes=self.params.project_rigid_modes)
        inv_m = 1.0 / np.sqrt(masses)
        reduced = basis.T @ (inv_m[:, None] * hessian * inv_m[None, :]) @ basis
        eigenvalues = np.linalg.eigvalsh(0.5 * (reduced + reduced.T))
        frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * HARTREE_AMU_ANGSTROM2_TO_CM1
        neg_count = int(np.count_nonzero(frequencies < -10.0))
        self.last_saddle_curvature = {
            "source": "fresh-final-hessian",
            "positions_angstrom": atoms.get_positions().tolist(),
            "project_rigid_modes": bool(self.params.project_rigid_modes),
            "rigid_rank": rigid_rank,
            "frequencies_cm1": frequencies.tolist(),
            "material_negative_threshold_cm1": -10.0,
            "negative_mode_count": neg_count,
        }
        log_info(
            [f"\nFinal saddle curvature: {neg_count} material negative modes (required: exactly one below -10 cm^-1).\n"],
            self.output,
        )
        return neg_count == 1

    def log_iteration(
        self, iteration: int, atoms: Atoms, E: float, model_change: float, actual_change: float,
        rho: Optional[float], trust_radius: float, norm_mw: float, on_boundary: bool,
    ):
        p = self.params
        msg = [
            "\n" + "-" * 70 + "\n", f"{f'Iteration: {iteration}'.center(70)}\n\n",
            f"\n{'Coordinates'.center(70)}\n", "-" * 70 + "\n",
        ]
        for idx, atom in enumerate(atoms):
            x, y, z = atom.position
            msg.append(f"{idx:<4} {atom.symbol:<2} {x:>20.4f} {y:>20.4f} {z:>20.4f}\n")
        msg.append(f"\n\nEnergy:                {E:>12.6f} Convergence criteria  Is converged \n")
        for label, val, th in (
            ("Maximum Force:        ", atoms.max_f, p.f_max_th),
            ("RMS Force:            ", atoms.rms_f, p.f_rms_th),
            ("Maximum Displacement: ", atoms.max_dp, p.dp_max_th),
            ("RMS Displacement:     ", atoms.rms_dp, p.dp_rms_th),
        ):
            msg.append(f"{label} {val:>12.6f} {th:>12.6f}                {'No' if val > th else 'Yes'}\n")
        rho_str = f"{rho:.3f}" if rho is not None else "nan"
        msg.append(f"\nModel change: {model_change: .6e}  Actual change: {actual_change: .6e}  rho: {rho_str}\n")
        msg.append(f"Trust radius (MW): {trust_radius: .6f}  Step norm (MW): {norm_mw: .6f}  On boundary: {on_boundary}\n")
        log_info(msg, self.output)

    def update_mode_tracking(
        self, w_mw: np.ndarray, V_mw: np.ndarray, gp_mw: np.ndarray, mode_basis_mw: np.ndarray | None = None,
    ) -> int:
        if mode_basis_mw is None:
            ambient = V_mw
        else:
            mode_basis_mw = to_numpy_f64(mode_basis_mw)
            if mode_basis_mw.ndim != 2 or mode_basis_mw.shape[1] != V_mw.shape[0]:
                raise ValueError("mode_basis_mw is incompatible with eigenvectors.")
            ambient = mode_basis_mw @ V_mw

        if self.tracked_mode_vec_mw is None:
            neg_idx = int(np.argmin(w_mw))
            self.tracked_mode_idx = neg_idx if w_mw[neg_idx] < -1e-6 else int(np.argmax(np.abs(gp_mw)))
            self.tracked_mode_vec_mw = ambient[:, self.tracked_mode_idx].copy()
        else:
            self.tracked_mode_idx = int(np.argmax(np.abs(ambient.T @ self.tracked_mode_vec_mw)))
            selected = ambient[:, self.tracked_mode_idx]
            sign = np.sign(np.dot(selected, self.tracked_mode_vec_mw)) or 1.0
            self.tracked_mode_vec_mw = selected * sign
        return self.tracked_mode_idx

    def run(self) -> Atoms:
        sys.setrecursionlimit(1000)
        atoms, calc, p = self.atoms, self.atoms.calc, self.params
        if getattr(calc, "hessian", None) == "numerical":
            prepare = getattr(calc, "prepare_numerical_derivatives", None)
            if callable(prepare):
                prepare()
        trust_radius = p.trust_radius
        base, _ = os.path.splitext(self.output)
        traj_file, ts_file = base + "_prfo_traj.xyz", base + "_prfo_ts.xyz"

        log_info(
            [
                "\nStarting Transition State Search (TS) with RS-PRFO...\n",
                f"Hessian recalc interval: {p.recalc}; update method: {p.hessian_update}\n",
                f"Trust radius adaptation: eta_shrink={p.eta_shrink}, eta_expand={p.eta_expand}\n",
                f"Rigid-mode projection: {'enabled (explicit isolated-molecule mode)' if p.project_rigid_modes else 'disabled'}\n",
                f"Convergence thresholds: f_max={p.f_max_th:.6f}, f_rms={p.f_rms_th:.6f}, dp_max={p.dp_max_th:.6f}, dp_rms={p.dp_rms_th:.6f}\n",
            ],
            self.output,
        )

        H_work = None
        iteration = 0
        while iteration < p.max_iter:
            X = atoms.get_positions().reshape(-1, 3)
            E_old = to_numpy_f64(atoms.get_potential_energy(force_consistent=True))
            g_cart = vec1d(-to_numpy_f64(atoms.get_forces()))

            need_recalc = H_work is None or (iteration % p.recalc == 0)
            if need_recalc:
                H_cart = to_numpy_f64(calculate_Hessian(atoms))
                self.log_numerical_hessian_diagnostics(calc)
                if H_cart.ndim == 3 and H_cart.shape[0] == 1:
                    H_cart = H_cart[0]
                if H_cart.ndim != 2 or H_cart.shape[0] != H_cart.shape[1]:
                    raise ValueError(f"Hessian must be square, got {H_cart.shape}")
                H_work = H_cart.copy()
            else:
                H_cart = H_work

            n3 = H_cart.shape[0]
            if g_cart.size != n3:
                raise ValueError(f"Gradient size {g_cart.size} != Hessian dim {n3}")

            masses = to_numpy_f64(atoms.get_masses())
            D = vec1d(1.0 / np.sqrt(np.repeat(np.where(masses > 0.0, masses, 1.0), 3)), n3)
            g_mw = vec1d(D * g_cart, n3)
            H_mw = (D[:, None] * H_cart) * D[None, :]

            opt_basis = None
            if p.project_rigid_modes:
                opt_basis, _ = _mass_weighted_optimization_basis(atoms, project_rigid_modes=True)
                if opt_basis.shape[1] == 0:
                    raise ValueError("PRFO rigid-mode projection left no internal optimization coordinates.")
                g_opt_mw = vec1d(opt_basis.T @ g_mw)
                H_opt_mw = opt_basis.T @ H_mw @ opt_basis
                H_opt_mw = 0.5 * (H_opt_mw + H_opt_mw.T)
            else:
                g_opt_mw, H_opt_mw = g_mw, H_mw

            w_mw, V_mw = np.linalg.eigh(H_opt_mw)
            gp_mw = vec1d(V_mw.T @ g_opt_mw, H_opt_mw.shape[0])
            tiny = np.abs(w_mw) < 1e-10
            w_mw = np.where(tiny & (w_mw == 0.0), 1e-10, np.where(tiny & (w_mw != 0.0), np.sign(w_mw) * 1e-10, w_mw))
            tracked_mode_idx = self.update_mode_tracking(w_mw, V_mw, gp_mw, mode_basis_mw=opt_basis)

            accepted = False
            for _ in range(8):
                s_opt_mw = prfo_step(
                    H=H_opt_mw, g=g_opt_mw, is_ts=True, target_mode=tracked_mode_idx,
                    trust_radius=trust_radius, evals_eps=p.evals_eps, mu_margin=p.mu_margin,
                    max_bisect_it=p.max_bisect_it, pre_eig=(w_mw, V_mw, gp_mw),
                )
                s_mw = vec1d(s_opt_mw if opt_basis is None else opt_basis @ s_opt_mw, n3)
                norm_mw = float(np.linalg.norm(s_mw))
                on_boundary = abs(norm_mw - trust_radius) <= 1e-6 * max(1.0, trust_radius)
                s_cart = vec1d(D * s_mw, n3)
                model_change = float(g_cart.dot(s_cart) + 0.5 * s_cart.dot(H_cart @ s_cart))

                atoms.set_positions(X + s_cart.reshape(-1, 3))
                E_new = to_numpy_f64(atoms.get_potential_energy(force_consistent=True))
                actual_change = float(E_new - E_old)
                rho = actual_change / model_change if abs(model_change) > 1e-16 else None
                bad_model = rho is None or rho < p.eta_shrink or not np.isfinite(rho)

                if bad_model and trust_radius > p.trust_min * (1.0 + 1e-12):
                    atoms.set_positions(X)
                    trust_radius = max(p.trust_min, 0.5 * trust_radius)
                    continue

                accepted = True
                if rho is not None and rho > p.eta_expand and on_boundary:
                    trust_radius = min(p.trust_max, 2.0 * trust_radius)
                F_new = to_numpy_f64(atoms.get_forces())
                if not need_recalc:
                    y_cart = vec1d(-F_new, n3) - g_cart
                    H_work = (_bfgs_update if p.hessian_update == "bfgs" else _bofill_update)(H_work, s_cart, y_cart)

                dof = s_cart.size
                atoms.max_dp = abs(s_cart).max()
                atoms.rms_dp = np.sqrt((s_cart ** 2).sum() / dof)
                atoms.max_f = abs(F_new).max()
                atoms.rms_f = np.sqrt((F_new ** 2).sum() / dof)
                self.log_iteration(iteration + 1, atoms, E_new, model_change, actual_change, rho, trust_radius, norm_mw, on_boundary)
                append_xyz_trajectory(traj_file, atoms, energy=E_new, iteration=iteration + 1)

                if self.check_convergence(atoms) and self.check_saddle_curvature(atoms):
                    log_info(["\n\n" + "-" * 70 + "\n", f"{'Normal Termination'.center(70)}\n\n"], self.output)
                    write_xyz(ts_file, atoms, energy=E_new, iteration=iteration + 1)
                    return atoms
                break
            iteration += 1

        log_info([f"\n\n{'Maximum Iterations Reached'.center(70)}\n\n"], self.output)
        write_xyz(ts_file, atoms, energy=atoms.get_potential_energy(force_consistent=True), iteration=iteration)
        log_info([f"\nWrote trajectory to: {traj_file}\n", f"Wrote final TS structure to: {ts_file}\n"], self.output)
        return atoms
