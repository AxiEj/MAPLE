# -*- coding: utf-8 -*-
"""Rational Function Optimization (RFO) minimizer with mass-weighted trust region."""
import os
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from ._common import (
    compute_metrics,
    finalize_opt_run,
    format_iter_message,
    is_converged,
    to_numpy_f64,
    vec1d,
    write_xyz,
)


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
    verbose: int = 1
    log_final_paths: bool = True


class RFO(JobABC):
    """Trust-region Rational Function Optimization for local minimization."""

    def __init__(self, atoms: Atoms, output: str, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = self._init_params(RFOParams, paras, ("rfo", "RFO", "opt"))
        self.trust_radius = float(self.params.trust_radius_init)
        self._last_iter_info = None

    def run(self) -> Atoms:
        atoms = self.atoms
        base, _ = os.path.splitext(self.output)
        opt_traj_file = base + "_opt_traj.xyz"
        iteration = 0
        E = to_numpy_f64(atoms.get_potential_energy(force_consistent=True))
        write_xyz(opt_traj_file, [atoms.copy()], energies=[float(E)])
        F = to_numpy_f64(atoms.get_forces())

        while iteration < self.params.max_iter:
            X = atoms.get_positions().reshape(-1, 3)
            E_old = float(E)
            g_cart = vec1d(-to_numpy_f64(F))
            H_cart = self._calculate_hessian(atoms)
            n3 = H_cart.shape[0]
            if g_cart.size != n3:
                raise ValueError(f"Gradient size {g_cart.size} != Hessian dim {n3}")

            D, g_mw, H_mw = self._mass_weight(H_cart, g_cart, atoms)
            s_mw, on_boundary, model_change = self._rfo_step_mw(H_mw, g_mw, self.trust_radius)
            s_cart = vec1d(D * s_mw, n3)

            atoms.set_positions(X + s_cart.reshape(-1, 3))
            E_new = to_numpy_f64(atoms.get_potential_energy(force_consistent=True))
            F_new = to_numpy_f64(atoms.get_forces())

            actual_change = float(E_new - E_old)
            rho = (actual_change / model_change) if (abs(model_change) > 1e-16 and np.isfinite(model_change)) else None

            if self._accept_or_reject(rho, on_boundary):
                if rho is not None and rho > self.params.eta_expand and on_boundary:
                    self.trust_radius = min(self.params.trust_radius_max, 2.0 * self.trust_radius)
                compute_metrics(atoms, s_cart, F_new)
                extra = ([
                    f"\nModel change: {model_change: .6e}  Actual change: {actual_change: .6e}  "
                    f"rho: {rho if rho is not None else float('nan'): .3f}\n",
                    f"Trust radius (MW): {self.trust_radius: .6f}  Step norm (MW): {float(np.linalg.norm(s_mw)): .6f}  "
                    f"On boundary: {on_boundary}\n",
                ] if self.params.verbose == 1 else None)
                info = format_iter_message(
                    atoms, float(E_new), f"Iteration: {iteration + 1}", self.params.verbose, wide_pad=True, extra_lines=extra
                )
                self._last_iter_info = info
                if self.params.verbose == 1:
                    self.log_info(info)
                converged = is_converged(atoms)
                write_xyz(opt_traj_file, [atoms.copy()], energies=[float(E_new)], mode="a", start_index=iteration + 1)
                if converged:
                    finalize_opt_run(
                        self, float(E_new), f"RFO optimization converged at iteration {iteration + 1}.",
                        opt_traj_file, final_path_label="Final optimized structure written to:",
                        traj_label="Optimization trajectory written to:", leading_blank=True,
                    )
                    return atoms
                E, F = E_new, F_new
                iteration += 1
            else:
                atoms.set_positions(X)
                self.trust_radius = max(self.params.trust_radius_min, 0.5 * self.trust_radius)
                E = to_numpy_f64(atoms.get_potential_energy(force_consistent=True))
                F = to_numpy_f64(atoms.get_forces())

        e_final = float(to_numpy_f64(atoms.get_potential_energy(force_consistent=True)))
        finalize_opt_run(
            self, e_final, f"RFO optimization reached max iterations ({self.params.max_iter}).",
            opt_traj_file, final_path_label="Last optimized structure written to:",
            traj_label="Optimization trajectory written to:", leading_blank=True,
        )
        return atoms

    def _calculate_hessian(self, atoms: Atoms) -> np.ndarray:
        H = to_numpy_f64(atoms.calc.get_hessian(atoms))
        self.log_numerical_hessian_diagnostics(atoms.calc)
        if H.ndim == 3 and H.shape[0] == 1:
            H = H[0]
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError(f"Hessian must be square, got shape={H.shape}")
        return H

    def _mass_weight(self, H_cart: np.ndarray, g_cart: np.ndarray, atoms: Atoms) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n3 = H_cart.shape[0]
        masses = np.where(to_numpy_f64(atoms.get_masses()) > 0.0, to_numpy_f64(atoms.get_masses()), 1.0)
        D = vec1d(1.0 / np.sqrt(np.repeat(masses, 3)), n3)
        return D, vec1d(D * g_cart, n3), (D[:, None] * H_cart) * D[None, :]

    def _rfo_step_mw(self, H_mw: np.ndarray, g_mw: np.ndarray, trust_radius: float) -> Tuple[np.ndarray, bool, float]:
        p = self.params
        w, V = np.linalg.eigh(H_mw)
        g_proj = V.T @ g_mw
        tiny = np.abs(w) < p.evals_eps
        w = np.where(tiny & (w == 0.0), p.evals_eps, np.where(tiny, np.sign(w) * p.evals_eps, w))

        s_unc = V @ (-g_proj / w)
        R2 = trust_radius * trust_radius
        if float(np.dot(s_unc, s_unc)) <= R2:
            return s_unc, False, float(g_mw.dot(s_unc) + 0.5 * s_unc.dot(H_mw @ s_unc))

        b = float(np.min(w)) - p.mu_margin
        def F(mu: float) -> float:
            d = w - mu
            d = np.where(np.abs(d) < p.evals_eps, np.sign(d) * p.evals_eps, d)
            return float(np.sum((g_proj / d) ** 2) - R2)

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
        mu_star = 0.5 * (lo + hi)
        d = w - mu_star
        d = np.where(np.abs(d) < p.evals_eps, np.sign(d) * p.evals_eps, d)
        s = V @ (-g_proj / d)
        nrm = float(np.linalg.norm(s))
        if nrm > 0.0:
            s *= trust_radius / nrm
        return s, True, float(g_mw.dot(s) + 0.5 * s.dot(H_mw @ s))

    def _accept_or_reject(self, rho: Optional[float], on_boundary: bool) -> bool:
        bad = rho is None or not np.isfinite(rho) or rho < self.params.eta_shrink
        return not (bad and self.trust_radius > self.params.trust_radius_min * (1.0 + 1e-12))
