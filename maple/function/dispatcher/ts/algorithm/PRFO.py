# -*- coding: utf-8 -*-
"""Dual-shift RS-PRFO (Partitioned Rational Function Optimization) TS search in mass-weighted coordinates."""
from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from typing import Optional

import numpy as np
from ase import Atoms

from maple.function.calculator._batch import energy_forces_single
from ..._shared import (
    append_xyz_frame,
    atoms_to_xyz,
    bfgs_update,
    bofill_update,
    log_info,
    masses_D,
    to_numpy_f64,
    vec1d,
    write_single_xyz as write_xyz,
)
from ...jobABC import JobABC


def append_xyz_trajectory(filename: str, atoms: Atoms, energy: Optional[float] = None, iteration: int = 0, forces=None):
    append_xyz_frame(filename, atoms, energy=energy, iteration=iteration, forces=forces, label="Iteration", overwrite_le=0)


def _bfgs_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    return bfgs_update(H, s, y, symmetrize=True)


def _bofill_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    return bofill_update(H, s, y, symmetrize=True)


def calculate_Hessian(atoms: Atoms):
    return to_numpy_f64(atoms.calc.get_hessian(atoms))


def _reg_denom(d: np.ndarray, eps: float) -> np.ndarray:
    return np.where(np.abs(d) < eps, np.where(d == 0.0, eps, np.sign(d) * eps), d)


def prfo_step(H, g, is_ts=False, target_mode=None, trust_radius=0.2,
              evals_eps=1e-10, mu_margin=1e-8, max_bisect_it=60, pre_eig=None):
    """Dual-shift PRFO trust-region step in the coordinate basis of H and g."""
    H = to_numpy_f64(H)
    if H.ndim == 3 and H.shape[0] == 1:
        H = H[0]
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"H must be square 2D, got shape={H.shape}")
    n = H.shape[0]
    g = vec1d(g, n)

    if pre_eig is not None:
        w, V, gp = pre_eig
        w, V, gp = vec1d(w, n), to_numpy_f64(V), vec1d(gp, n)
        if V.shape != (n, n):
            raise ValueError("pre_eig V has wrong shape.")
    else:
        w, V = np.linalg.eigh(H)
        gp = V.T @ g
    w = _reg_denom(w, evals_eps)

    if is_ts:
        if target_mode is None:
            neg = int(np.argmin(w))
            j = neg if w[neg] < -1e-6 else int(np.argmax(np.abs(gp)))
        else:
            j = int(target_mode)
        minus_idx = np.array([j], dtype=int)
        mask = np.ones(n, dtype=bool); mask[minus_idx] = False
        plus_idx = np.where(mask)[0]
    else:
        minus_idx, plus_idx = np.array([], dtype=int), np.arange(n, dtype=int)

    def unc(idx, sigma):
        if idx.size == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, 0.0, z, z
        wt, num = sigma * w[idx], sigma * gp[idx]
        s0 = -num / _reg_denom(wt, evals_eps)
        return s0, float(np.dot(s0, s0)), wt, num

    sm0, n2m, wtm, nm = unc(minus_idx, -1.0)
    sp0, n2p, wtp, np_ = unc(plus_idx, +1.0)
    tot_unc, R2 = n2m + n2p, trust_radius * trust_radius

    if tot_unc <= R2:
        sp = np.zeros(n, dtype=np.float64)
        if minus_idx.size: sp[minus_idx] = sm0
        if plus_idx.size: sp[plus_idx] = sp0
        return V @ sp

    alpha = float(np.clip(n2m / tot_unc if tot_unc > 0.0 else 0.5, 0.05, 0.95))

    def solve_mu(target_r2, wt, num):
        if num.size == 0:
            return 0.0, np.zeros(0, dtype=np.float64)
        s0 = -num / _reg_denom(wt, evals_eps)
        if float(np.dot(s0, s0)) <= target_r2:
            return 0.0, s0
        F = lambda mu: float(np.sum((num / _reg_denom(wt - mu, evals_eps)) ** 2))
        wt_min = float(np.min(wt))
        hi = wt_min - mu_margin
        if not np.isfinite(F(hi)) or F(hi) > 1e300:
            hi = wt_min - 1e-4
        lo = hi - 1.0
        for _ in range(60):
            if F(lo) <= target_r2:
                break
            lo -= max(1.0, abs(lo) * 0.5)
        for _ in range(max_bisect_it):
            mid = 0.5 * (lo + hi)
            Fm = F(mid)
            if Fm > target_r2: hi = mid
            else: lo = mid
            if abs(Fm - target_r2) <= 1e-12 * max(1.0, target_r2) or abs(hi - lo) < 1e-12:
                break
        mu_star = 0.5 * (lo + hi)
        return mu_star, -num / _reg_denom(wt - mu_star, evals_eps)

    _, sm = solve_mu(alpha * R2, wtm, nm)
    _, sp_ = solve_mu((1.0 - alpha) * R2, wtp, np_)
    sp = np.zeros(n, dtype=np.float64)
    if minus_idx.size: sp[minus_idx] = sm
    if plus_idx.size: sp[plus_idx] = sp_
    return V @ sp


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
    f_max_th: float = 9.5e-3
    f_rms_th: float = 5e-3
    dp_max_th: float = 1.8e-3
    dp_rms_th: float = 1.2e-3


class PRFO(JobABC):
    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = self._init_params(PRFOParams, paras, ("prfo", "PRFO", "ts"))
        self.params.recalc = max(1, int(self.params.recalc))
        self.params.hessian_update = str(self.params.hessian_update).lower()
        if self.params.hessian_update not in {"bofill", "bfgs"}:
            raise ValueError("Hessian update method must be 'bofill' or 'bfgs'.")
        for attr in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
            if hasattr(atoms, attr):
                setattr(self.params, attr, getattr(atoms, attr))
        self.tracked_mode_vec_mw = None
        self.tracked_mode_idx = None

    def atoms_to_xyz(self, atoms: Atoms) -> str:
        return atoms_to_xyz(atoms)

    def check_convergence(self, atoms: Atoms) -> bool:
        p = self.params
        return atoms.max_f <= p.f_max_th and atoms.rms_f <= p.f_rms_th and atoms.max_dp <= p.dp_max_th and atoms.rms_dp <= p.dp_rms_th

    def log_iteration(self, iteration: int, atoms: Atoms, E: float, model_change: float, actual_change: float,
                      rho: Optional[float], trust_radius: float, norm_mw: float, on_boundary: bool):
        p = self.params
        msg = [
            "\n" + "-" * 70 + "\n", f"{f'Iteration: {iteration}'.center(70)}\n\n",
            f"\n{'Coordinates'.center(70)}\n", "-" * 70 + "\n",
            *(f"{i:<4} {a.symbol:<2} {a.position[0]:>20.4f} {a.position[1]:>20.4f} {a.position[2]:>20.4f}\n" for i, a in enumerate(atoms)),
            f"\n\nEnergy:                {E:>12.6f} Convergence criteria  Is converged \n",
            f"Maximum Force:         {atoms.max_f:>12.6f} {p.f_max_th:>12.6f}                {'Yes' if atoms.max_f <= p.f_max_th else 'No'}\n",
            f"RMS Force:             {atoms.rms_f:>12.6f} {p.f_rms_th:>12.6f}                {'Yes' if atoms.rms_f <= p.f_rms_th else 'No'}\n",
            f"Maximum Displacement:  {atoms.max_dp:>12.6f} {p.dp_max_th:>12.6f}                {'Yes' if atoms.max_dp <= p.dp_max_th else 'No'}\n",
            f"RMS Displacement:      {atoms.rms_dp:>12.6f} {p.dp_rms_th:>12.6f}                {'Yes' if atoms.rms_dp <= p.dp_rms_th else 'No'}\n",
            f"\nModel change: {model_change: .6e}  Actual change: {actual_change: .6e}  rho: {f'{rho:.3f}' if rho is not None else 'nan'}\n",
            f"Trust radius (MW): {trust_radius: .6f}  Step norm (MW): {norm_mw: .6f}  On boundary: {on_boundary}\n",
        ]
        log_info(msg, self.output)

    def update_mode_tracking(self, w_mw: np.ndarray, V_mw: np.ndarray, gp_mw: np.ndarray) -> int:
        if self.tracked_mode_vec_mw is None:
            neg = int(np.argmin(w_mw))
            self.tracked_mode_idx = neg if w_mw[neg] < -1e-6 else int(np.argmax(np.abs(gp_mw)))
            self.tracked_mode_vec_mw = V_mw[:, self.tracked_mode_idx].copy()
        else:
            self.tracked_mode_idx = int(np.argmax(np.abs(V_mw.T @ self.tracked_mode_vec_mw)))
            s = np.sign(np.dot(V_mw[:, self.tracked_mode_idx], self.tracked_mode_vec_mw)) or 1.0
            self.tracked_mode_vec_mw = V_mw[:, self.tracked_mode_idx] * s
        return self.tracked_mode_idx

    def run(self) -> Atoms:
        sys.setrecursionlimit(1000)
        atoms, p = self.atoms, self.params
        trust_radius, iteration, H_work = p.trust_radius, 0, None
        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if atoms.info.get("pdb_template") else ".xyz"
        traj_file, ts_file = base + "_prfo_traj" + ext, base + "_prfo_ts" + ext

        log_info([
            "\nStarting Transition State Search (TS) with RS-PRFO...\n",
            f"Hessian recalc interval: {p.recalc}; update method: {p.hessian_update}\n",
            f"Trust radius adaptation: eta_shrink={p.eta_shrink}, eta_expand={p.eta_expand}\n",
            f"Convergence thresholds: f_max={p.f_max_th:.6f}, f_rms={p.f_rms_th:.6f}, dp_max={p.dp_max_th:.6f}, dp_rms={p.dp_rms_th:.6f}\n",
        ], self.output)

        E_old, F_cart = energy_forces_single(atoms.calc, atoms)
        self.results = {"atoms": atoms, "energy": E_old, "forces": F_cart, "iterations": 0, "converged": False}

        while iteration < p.max_iter:
            X = atoms.get_positions().reshape(-1, 3)
            E_old, F_cart = self.results["energy"], self.results["forces"]
            g_cart = vec1d(-F_cart)
            need_recalc = H_work is None or (iteration % p.recalc == 0)
            if need_recalc:
                H_cart = to_numpy_f64(calculate_Hessian(atoms))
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
            D = masses_D(atoms)
            g_mw = vec1d(D * g_cart, n3)
            H_mw = (D[:, None] * H_cart) * D[None, :]
            w_mw, V_mw = np.linalg.eigh(H_mw)
            gp_mw = vec1d(V_mw.T @ g_mw, n3)
            w_mw = _reg_denom(w_mw, 1e-10)
            tracked = self.update_mode_tracking(w_mw, V_mw, gp_mw)

            accepted = False
            for _ in range(8):
                s_mw = prfo_step(H=H_mw, g=g_mw, is_ts=True, target_mode=tracked, trust_radius=trust_radius,
                                 evals_eps=p.evals_eps, mu_margin=p.mu_margin, max_bisect_it=p.max_bisect_it, pre_eig=(w_mw, V_mw, gp_mw))
                norm_mw = float(np.linalg.norm(s_mw))
                on_boundary = abs(norm_mw - trust_radius) <= 1e-6 * max(1.0, trust_radius)
                s_cart = vec1d(D * s_mw, n3)
                atoms.set_positions(X + s_cart.reshape(-1, 3))
                try:
                    E_new, F_new = energy_forces_single(atoms.calc, atoms)
                except Exception:
                    atoms.set_positions(X)
                    raise
                s_cart = (atoms.positions - X).reshape(-1)
                model_change = float(g_cart.dot(s_cart) + 0.5 * s_cart.dot(H_cart @ s_cart))
                actual_change = float(E_new - E_old)
                rho = (actual_change / model_change) if abs(model_change) > 1e-16 else None
                bad = rho is None or rho < p.eta_shrink or not np.isfinite(rho)
                if bad and trust_radius > p.trust_min * (1.0 + 1e-12):
                    atoms.set_positions(X)
                    trust_radius = max(p.trust_min, 0.5 * trust_radius)
                    continue
                accepted = True
                if rho is not None and rho > p.eta_expand and on_boundary:
                    trust_radius = min(p.trust_max, 2.0 * trust_radius)
                if not need_recalc:
                    y_cart = vec1d(-F_new, n3) - g_cart
                    H_work = (_bfgs_update if p.hessian_update == "bfgs" else _bofill_update)(H_work, s_cart, y_cart)
                dof = s_cart.size
                atoms.max_dp, atoms.rms_dp = abs(s_cart).max(), np.sqrt((s_cart ** 2).sum() / dof)
                atoms.max_f, atoms.rms_f = abs(F_new).max(), np.sqrt((F_new ** 2).sum() / dof)
                self.log_iteration(iteration + 1, atoms, E_new, model_change, actual_change, rho, trust_radius, norm_mw, on_boundary)
                converged = self.check_convergence(atoms)
                self.results.update(energy=E_new, forces=F_new, iterations=iteration + 1, converged=converged)
                append_xyz_trajectory(traj_file, atoms, energy=E_new, iteration=iteration + 1, forces=F_new)
                if converged:
                    log_info(["\n\n" + "-" * 70 + "\n", f"{'Normal Termination'.center(70)}\n\n"], self.output)
                    write_xyz(ts_file, atoms, energy=E_new, iteration=iteration + 1, forces=F_new)
                    return atoms
                break
            iteration += 1

        log_info([f"\n\n{'Maximum Iterations Reached'.center(70)}\n\n"], self.output)
        self.results["iterations"] = iteration
        write_xyz(ts_file, atoms, energy=self.results["energy"], iteration=iteration, forces=self.results["forces"])
        log_info([f"\nWrote trajectory to: {traj_file}\n", f"Wrote final TS structure to: {ts_file}\n"], self.output)
        return atoms
