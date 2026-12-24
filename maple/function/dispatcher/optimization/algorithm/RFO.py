# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from ase import Atoms
from maple.function.calculator._batch import energy_forces_single

from ._common import (
    compute_metrics, finalize_opt_run, format_opt_iter, is_converged,
    opt_path, to_numpy_f64, vec1d, write_xyz,
)
from ..._shared import bfgs_update, bofill_update
from ...jobABC import JobABC


@dataclass
class RFOParams:
    max_iter: int = 256
    trust_radius_init: float = 0.2
    trust_radius_min: float = 1e-3
    trust_radius_max: float = 1.0
    eta_shrink: float = 0.75
    eta_expand: float = 1.75
    evals_eps: float = 1e-10
    mu_margin: float = 1e-8
    max_bisect_it: int = 60
    hessian_update: str = "exact"
    hessian_recalc: int = 0
    verbose: int = 1
    log_final_paths: bool = True


class RFO(JobABC):
    """Rational Function Optimization (RFO) for local minimization with trust region in MW coords."""

    def __init__(self, atoms: Atoms, output: str, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = self._init_params(RFOParams, paras, ("rfo", "RFO", "opt"))
        self.params.hessian_update = str(self.params.hessian_update or "exact").strip().lower()
        if self.params.hessian_update not in ("exact", "bfgs", "bofill"):
            raise ValueError(f"Unknown RFO hessian_update={self.params.hessian_update!r}; expected 'exact', 'bfgs', or 'bofill'.")
        self.params.hessian_recalc = int(self.params.hessian_recalc or 0)
        self.trust_radius = float(self.params.trust_radius_init)
        self._last_iter_info = None

    def run(self) -> Atoms:
        atoms = self.atoms
        opt_traj_file = opt_path(self.output, atoms, "_opt_traj")
        iteration = 0
        E, F = energy_forces_single(atoms.calc, atoms)
        write_xyz(opt_traj_file, [atoms.copy()], energies=[float(E)], forces=[F])
        self.results = {"atoms": atoms, "energy": E, "forces": F, "iterations": 0, "converged": False}

        cached_H = cached_X = None
        reject_streak = 0
        min_rad_rejects = 0
        while iteration < self.params.max_iter:
            X = atoms.get_positions().reshape(-1, 3)
            E_old, F_cart = float(E), to_numpy_f64(F)
            g_cart = vec1d(-F_cart)

            if cached_H is not None and cached_X is not None and np.array_equal(X, cached_X):
                H_cart = cached_H
            else:
                H_cart = self._calculate_hessian(atoms)
                cached_H, cached_X = H_cart, X.copy()
            n3 = H_cart.shape[0]
            if g_cart.size != n3:
                raise ValueError(f"Gradient size {g_cart.size} != Hessian dim {n3}")

            D, g_mw, H_mw = self._mass_weight(H_cart, g_cart, atoms)
            s_mw, on_boundary, model_change = self._rfo_step_mw(H_mw, g_mw, self.trust_radius)
            s_cart = vec1d(D * s_mw, n3)
            atoms.set_positions(X + s_cart.reshape(-1, 3))

            try:
                E_new, F_new = energy_forces_single(atoms.calc, atoms)
            except Exception:
                atoms.set_positions(X)
                raise
            s_cart = (atoms.positions - X).reshape(-1)
            actual_change = float(E_new - E_old)
            rho = actual_change / model_change if abs(model_change) > 1e-16 and np.isfinite(model_change) else None

            if self._accept_or_reject(rho, on_boundary, actual_change=actual_change):
                if rho is not None and rho > self.params.eta_expand and on_boundary:
                    self.trust_radius = min(self.params.trust_radius_max, 2.0 * self.trust_radius)
                compute_metrics(atoms, s_cart, F_new)
                self._log_iteration(iteration + 1, float(E_new), s_cart, F_new, rho,
                                    model_change, actual_change, float(np.linalg.norm(s_mw)), on_boundary)
                converged = is_converged(atoms)
                self.results.update(energy=E_new, forces=F_new, iterations=iteration + 1, converged=converged)
                write_xyz(opt_traj_file, [atoms.copy()], energies=[float(E_new)],
                          mode="a", start_index=iteration + 1, forces=[F_new])
                if converged:
                    self._finalize_run(float(E_new), f"RFO optimization converged at iteration {iteration + 1}.",
                                       opt_traj_file, final_path_label="Final optimized structure written to:", forces=F_new)
                    return atoms
                E, F = E_new, F_new
                iteration += 1
                reject_streak = 0
                min_rad_rejects = 0
                if self.params.hessian_update != "exact":
                    recalc = self.params.hessian_recalc > 0 and (iteration % self.params.hessian_recalc == 0)
                    if recalc:
                        cached_H = cached_X = None
                    else:
                        g_new = vec1d(-to_numpy_f64(F_new))
                        upd = bfgs_update if self.params.hessian_update == "bfgs" else bofill_update
                        cached_H = upd(H_cart, s_cart, g_new - g_cart)
                        cached_X = atoms.get_positions().copy()
            else:
                atoms.set_positions(X)
                at_min = self.trust_radius <= self.params.trust_radius_min * (1.0 + 1e-12)
                self.trust_radius = max(self.params.trust_radius_min, 0.5 * self.trust_radius)
                E, F = E_old, F_cart
                reject_streak += 1
                if self.params.hessian_update != "exact" and reject_streak >= 2:
                    # Updated Hessian drifted on curved surface: refresh exact Hessian cleanly
                    cached_H = cached_X = None
                    reject_streak = 0
                if at_min:
                    min_rad_rejects += 1
                    if min_rad_rejects >= 2:
                        self.log_info([
                            f"\nRFO rejected uphill step (dE = {actual_change:+.6e} Ha) at minimum trust radius "
                            f"{self.trust_radius:.3e}; stopping at best geometry.\n"
                        ])
                        break

        self._finalize_run(float(E), f"RFO optimization reached max iterations ({self.params.max_iter}).",
                           opt_traj_file, final_path_label="Last optimized structure written to:", forces=F)
        return atoms

    def _calculate_hessian(self, atoms: Atoms) -> np.ndarray:
        H = to_numpy_f64(atoms.calc.get_hessian(atoms))
        if H.ndim == 3 and H.shape[0] == 1:
            H = H[0]
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError(f"Hessian must be square, got shape={H.shape}")
        return H

    def _mass_weight(self, H_cart: np.ndarray, g_cart: np.ndarray, atoms: Atoms) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n3 = H_cart.shape[0]
        m = to_numpy_f64(atoms.get_masses())
        D = vec1d(1.0 / np.sqrt(np.repeat(np.where(m > 0.0, m, 1.0), 3)), n3)
        return D, vec1d(D * g_cart, n3), (D[:, None] * H_cart) * D[None, :]

    def _rfo_step_mw(self, H_mw: np.ndarray, g_mw: np.ndarray, trust_radius: float) -> Tuple[np.ndarray, bool, float]:
        p = self.params
        w, V = np.linalg.eigh(H_mw)
        g_proj = V.T @ g_mw
        R2 = trust_radius * trust_radius
        w_min = float(w[0])

        if w_min >= -p.evals_eps:
            # Positive (semi-)definite up to rigid-body nullspace: operate on positive eigenspace
            pos = w > p.evals_eps
            if not np.any(pos):
                gn = float(np.linalg.norm(g_mw))
                s = (-trust_radius / gn) * g_mw if gn > 0.0 else np.zeros_like(g_mw)
                return s, gn > 0.0, float(g_mw.dot(s) + 0.5 * s.dot(H_mw @ s))
            w_act, V_act, g_act = w[pos], V[:, pos], g_proj[pos]
            s_unc = V_act @ (-g_act / w_act)
            if float(np.dot(s_unc, s_unc)) <= R2:
                return s_unc, False, float(g_mw.dot(s_unc) + 0.5 * s_unc.dot(H_mw @ s_unc))
            mu_upper = 0.0
        else:
            w_act, V_act, g_act = w, V, g_proj
            mu_upper = w_min

        def F(mu):
            return float(np.sum((g_act / (w_act - mu)) ** 2) - R2)

        min_margin = max(1e-14, 1e-12 * max(1.0, abs(mu_upper)))
        margin = max(p.mu_margin, min_margin)
        b = mu_upper - margin
        while F(b) <= 0.0 and margin > min_margin:
            margin = max(margin * 0.1, min_margin)
            b = mu_upper - margin

        if F(b) <= 0.0:
            # Hard case (genuinely indefinite Hessian with gradient orthogonal to minimum eigenspace)
            keep = (w - w_min) > p.evals_eps
            coeffs = np.zeros_like(g_proj)
            coeffs[keep] = -g_proj[keep] / (w[keep] - w_min)
            s_par = V @ coeffs
            rem = max(R2 - float(np.dot(s_par, s_par)), 0.0)
            sign = -1.0 if g_proj[0] >= 0.0 else 1.0
            s = s_par + sign * np.sqrt(rem) * V[:, 0]
            return s, True, float(g_mw.dot(s) + 0.5 * s.dot(H_mw @ s))

        a = b - 1.0
        for _ in range(p.max_bisect_it):
            if F(a) <= 0.0:
                break
            a -= max(1.0, abs(a) * 0.5)
        lo, hi = a, b
        for _ in range(p.max_bisect_it):
            mid = 0.5 * (lo + hi)
            if F(mid) > 0.0:
                hi = mid
            else:
                lo = mid
            if abs(hi - lo) < 1e-12:
                break
        s = V_act @ (-g_act / (w_act - 0.5 * (lo + hi)))
        nrm = float(np.linalg.norm(s))
        if nrm > 0.0:
            s *= trust_radius / nrm
        return s, True, float(g_mw.dot(s) + 0.5 * s.dot(H_mw @ s))

    def _accept_or_reject(self, rho: Optional[float], on_boundary: bool, actual_change: Optional[float] = None) -> bool:
        p = self.params
        if actual_change is not None:
            if not np.isfinite(actual_change):
                return False
            if actual_change > 1e-4 and (rho is None or not np.isfinite(rho) or rho < p.eta_shrink):
                return False
        elif rho is not None and (not np.isfinite(rho) or rho < 0.0):
            return False
        bad = rho is None or not np.isfinite(rho) or rho < p.eta_shrink
        return not (bad and self.trust_radius > p.trust_radius_min * (1.0 + 1e-12))

    def _finalize_run(self, energy: float, summary: str, opt_traj_file: str,
                      final_path_label: str, forces=None) -> None:
        finalize_opt_run(self, energy, summary, opt_traj_file, forces=forces,
                         opt_label=final_path_label, traj_label="Optimization trajectory written to:", extra_nl=True)

    def _log_iteration(self, iteration: int, energy: float, s_cart: np.ndarray, forces: np.ndarray,
                       rho: Optional[float], model_change: float, actual_change: float,
                       step_norm_mw: float, on_boundary: bool):
        info = format_opt_iter(self.atoms, f"Iteration: {iteration}", energy, self.params.verbose, pad=16)
        if self.params.verbose == 1:
            r = rho if rho is not None else float("nan")
            info.append(f"\nModel change: {model_change: .6e}  Actual change: {actual_change: .6e}  rho: {r: .3f}\n")
            info.append(f"Trust radius (MW): {self.trust_radius: .6f}  Step norm (MW): {step_norm_mw: .6f}  On boundary: {on_boundary}\n")
        self._last_iter_info = info
        if self.params.verbose == 1:
            self.log_info(info)

    def _log_rejection(self, iteration: int, rho: Optional[float]):
        r = rho if rho is not None else float("nan")
        self.log_info(["\n" + "-" * 70 + "\n", f'{"Step Rejected".center(70)}\n\n',
                       f"Iteration: {iteration}\nrho: {r: .3f}\nNew trust radius: {self.trust_radius: .6f}\n"])
