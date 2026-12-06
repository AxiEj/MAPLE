# -*- coding: utf-8 -*-
"""Gonzalez–Schlegel (GS) IRC integrator."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from ._base import (
    BOHR_TO_ANG, KCAL_PER_EH, IRCBase, IRCBaseParams,
    _norm, _unit, masses_D, to_f64, v1, write_xyz,
)
from .logger import log_info


@dataclass
class GSParams(IRCBaseParams):
    max_micro_cycles: int = 20
    micro_step_thresh: float = 1e-3


class GS(IRCBase):
    METHOD_NAME = "GS"
    PARAM_KEYS = ("gs", "irc")

    def __init__(self, atoms, output: str, params: Optional[GSParams] = None, paras: Optional[dict] = None):
        super().__init__(atoms, output, params=params, paras=paras)
        self.displacement: Optional[np.ndarray] = None
        self.pivot_coords: List[np.ndarray] = []
        self.micro_coords: List[np.ndarray] = []

    def _default_params(self):
        return GSParams()

    def _micro_step(self) -> Tuple[np.ndarray, np.ndarray]:
        _, F_cart = self._energy_forces_from_mw(self.mw_coords)
        gradient = self._gradient_mw_from_forces(F_cart)
        coords_diff, grad_diff = self.mw_coords - self.prev_coords, gradient - self.prev_grad
        self.prev_coords, self.prev_grad = self.mw_coords.copy(), gradient.copy()

        recalc = self.p.hessian_recalc and self.p.hessian_recalc > 0 and (self.micro_counter % self.p.hessian_recalc == 0)
        if recalc and self.micro_counter > 0:
            H_cart = self._get_hessian_cart()
            self.mw_hessian = (self._D[:, None] * H_cart) * self._D[None, :]
        else:
            self._update_hessian(coords_diff, grad_diff)

        eigvals, eigvecs = np.linalg.eigh(self.mw_hessian)
        mask = np.abs(eigvals) > 1e-8
        if not np.any(mask):
            return np.zeros_like(self.mw_coords), np.zeros_like(self.mw_coords)
        big_w, big_v = eigvals[mask], eigvecs[:, mask]
        grad_star, displ_star = big_v.T @ gradient, big_v.T @ self.displacement
        constraint = (0.5 * self._step_len_mw) ** 2

        get_dx = lambda lam: -(grad_star - lam * displ_star) / (big_w - lam)
        on_sphere = lambda lam: float(np.dot(displ_star + get_dx(lam), displ_star + get_dx(lam))) - constraint
        lam0 = float(big_w[0]) * (1.5 if big_w[0] < 0.0 else 0.5)
        dx = big_v @ get_dx(self._newton_1d(on_sphere, lam0, maxiter=50, tol=1e-10))

        self.displacement += dx
        self.mw_coords += dx
        self.micro_counter += 1
        return dx, self._perp_component(gradient, self.displacement)

    def _one_side(self, forward: bool, sign: float, q_ts_cart: np.ndarray, v_neg_mw: np.ndarray,
                  E_ts: float, H_cart_ts=None, F_ts_cart=None) -> Dict[str, any]:
        p = self.p
        title = "FORWARD GS-IRC" if forward else "BACKWARD GS-IRC"
        self._print_header(title)
        self._print_conv_thresholds(p.f_max_th, p.f_rms_th)

        q0_mw = self._mw_from_cart(q_ts_cart) + 0.5 * self._step_len_mw * (_unit(v_neg_mw) * sign)
        E0, F0 = self._energy_forces_from_mw(q0_mw)
        g0 = self._gradient_mw_from_forces(F0)
        H0 = self._get_hessian_cart()

        self.mw_coords, self.mw_hessian = q0_mw.copy(), (self._D[:, None] * H0) * self._D[None, :]
        self.prev_coords, self.prev_grad = q0_mw.copy(), g0.copy()
        self.displacement = np.zeros_like(q0_mw)
        self.micro_counter, self.pivot_coords, self.micro_coords = 0, [], []

        rec0, maxF0, rmsF0 = self._record(E0, F0)
        if p.print_each:
            self._print_iter_line(0, E0, (E0 - E_ts) * KCAL_PER_EH, maxF0, rmsF0)
        records, converged = [rec0], False

        for it in range(1, p.max_steps + 1):
            _, F_anchor = self._energy_forces_from_mw(self.mw_coords)
            g_anchor = self._gradient_mw_from_forces(F_anchor)
            gn = _norm(g_anchor)
            if gn < 1e-12:
                log_info([f"[INFO] {title}: gradient norm ~ 0 at step {it}, stopping.\n"], self.output)
                break
            self.prev_coords, self.prev_grad = self.mw_coords.copy(), g_anchor.copy()
            pivot_step = -0.5 * self._step_len_mw * g_anchor / gn
            pivot = self.mw_coords + pivot_step
            self.pivot_coords.append(pivot.copy())
            self.mw_coords, self.displacement = pivot + pivot_step, pivot_step.copy()

            micro_side = []
            for _ in range(p.max_micro_cycles):
                dx, _ = self._micro_step()
                micro_side.append(self.mw_coords.copy())
                if _norm(dx) <= p.micro_step_thresh:
                    break
            else:
                log_info([f"[WARNING] {title}: max micro cycles exceeded at macro step {it}.\n"], self.output)
            self.micro_coords.append(np.array(micro_side))

            E_new, F_new = self._energy_forces_from_mw(self.mw_coords)
            rec, maxF, rmsF = self._record(E_new, F_new)
            if p.print_each:
                self._print_iter_line(it, E_new, (E_new - E_ts) * KCAL_PER_EH, maxF, rmsF)
            records.append(rec)
            if maxF <= p.f_max_th and rmsF <= p.f_rms_th:
                converged = True
                self._print_hurray()
                break
        return {"title": title, "records": records, "E_ts": E_ts, "iterations": len(records) - 1, "converged": converged}
