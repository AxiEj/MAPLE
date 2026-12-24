# -*- coding: utf-8 -*-
"""Gonzalez-Schlegel (GS) IRC integrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms

from ._base import (
    BOHR_TO_ANG,
    KCAL_PER_EH,
    _IRCBase,
    _IRCBaseParams,
    _norm,
    _unit,
    masses_D,
    to_f64,
    v1,
    write_xyz,
)
from .logger import log_error, log_info


@dataclass
class GSParams(_IRCBaseParams):
    max_micro_cycles: int = 20
    micro_step_thresh: float = 1e-3


class GS(_IRCBase):
    """Gonzalez-Schlegel hypersphere-constrained IRC integrator."""

    _METHOD_LABEL = "GS-IRC"
    _PARAMS_KEYS = ("gs", "irc")
    _PARAMS_CLS = GSParams

    def __init__(self, atoms: Atoms, output: str,
                 params: Optional[GSParams] = None,
                 paras: Optional[dict] = None):
        super().__init__(atoms, output, params=params, paras=paras)
        self.displacement: Optional[np.ndarray] = None
        self.pivot_coords: List[np.ndarray] = []
        self.micro_coords: List[np.ndarray] = []

    def _micro_step(self) -> Tuple[np.ndarray, np.ndarray]:
        _, F_cart = self._energy_forces_from_mw(self.mw_coords)
        gradient = self._gradient_mw_from_forces(F_cart)
        coords_diff = self.mw_coords - self.prev_coords
        gradient_diff = gradient - self.prev_grad
        self.prev_coords = self.mw_coords.copy()
        self.prev_grad = gradient.copy()

        recalc = (
            self.p.hessian_recalc is not None
            and self.p.hessian_recalc > 0
            and (self.micro_counter % self.p.hessian_recalc == 0)
        )
        if recalc and self.micro_counter > 0:
            H_cart = self._get_hessian_cart()
            self.mw_hessian = (self._D[:, None] * H_cart) * self._D[None, :]
        else:
            self._update_hessian(coords_diff, gradient_diff)

        eigvals, eigvecs = np.linalg.eigh(self.mw_hessian)
        constraint = (0.5 * self._step_len_mw) ** 2
        mask = np.abs(eigvals) > 1e-8
        big_eigvals, big_eigvecs = eigvals[mask], eigvecs[:, mask]
        if big_eigvals.size == 0:
            return np.zeros_like(self.mw_coords), np.zeros_like(self.mw_coords)

        grad_star = big_eigvecs.T.dot(gradient)
        displ_star = big_eigvecs.T.dot(self.displacement)

        def get_dx(lam):
            return -(grad_star - lam * displ_star) / (big_eigvals - lam)

        def on_sphere(lam):
            p = displ_star + get_dx(lam)
            return p.dot(p) - constraint

        lam0 = float(big_eigvals[0]) * (1.5 if big_eigvals[0] < 0.0 else 0.5)
        lam_opt = self._newton_1d(on_sphere, lam0, maxiter=50, tol=1e-10)
        dx = big_eigvecs.dot(get_dx(lam_opt))
        self.displacement += dx
        self.mw_coords += dx
        self.micro_counter += 1
        return dx, self._perp_component(gradient, self.displacement)

    def _one_side(self, forward: bool, sign: float, q_ts_cart: np.ndarray,
                  v_neg_mw: np.ndarray, E_ts: float) -> Dict[str, any]:
        p = self.p
        title = "FORWARD GS-IRC" if forward else "BACKWARD GS-IRC"
        self._print_header(title)
        self._print_conv_thresholds(p.f_max_th, p.f_rms_th)

        q0_mw = self._mw_from_cart(q_ts_cart) + 0.5 * self._step_len_mw * (_unit(v_neg_mw) * sign)
        E0, F0_cart = self._energy_forces_from_mw(q0_mw)
        g0_mw = self._gradient_mw_from_forces(F0_cart)
        maxF0, rmsF0 = float(np.max(np.abs(F0_cart))), float(np.sqrt(np.mean(F0_cart ** 2)))
        H0_mw = (self._D[:, None] * self._get_hessian_cart()) * self._D[None, :]

        self.mw_coords = q0_mw.copy()
        self.mw_hessian = H0_mw.copy()
        self.prev_coords, self.prev_grad = q0_mw.copy(), g0_mw.copy()
        self.displacement = np.zeros_like(q0_mw)
        self.micro_counter = 0
        self.pivot_coords, self.micro_coords = [], []

        if p.print_each:
            self._print_iter_line(0, E0, (E0 - E_ts) * KCAL_PER_EH, maxF0, rmsF0)
        records: List[Dict] = [{"E": E0, "maxG": maxF0, "rmsG": rmsF0, "x": self.atoms.get_positions().copy()}]

        for it in range(1, p.max_steps + 1):
            _, F_anchor = self._energy_forces_from_mw(self.mw_coords)
            g_anchor_mw = self._gradient_mw_from_forces(F_anchor)
            gn = _norm(g_anchor_mw)
            if gn < 1e-12:
                log_info([f"[INFO] {title}: gradient norm ~ 0 at step {it}, stopping.\n"], self.output)
                break
            self.prev_coords, self.prev_grad = self.mw_coords.copy(), g_anchor_mw.copy()
            pivot_step = -0.5 * self._step_len_mw * g_anchor_mw / gn
            pivot_coords = self.mw_coords + pivot_step
            self.pivot_coords.append(pivot_coords.copy())
            self.mw_coords = pivot_coords + pivot_step
            self.displacement = pivot_step.copy()

            micro_side: List[np.ndarray] = []
            for _ in range(p.max_micro_cycles):
                dx, _ = self._micro_step()
                micro_side.append(self.mw_coords.copy())
                if _norm(dx) <= p.micro_step_thresh:
                    break
            else:
                log_info([f"[WARNING] {title}: max micro cycles exceeded at macro step {it}.\n"], self.output)
            self.micro_coords.append(np.array(micro_side))

            E_new, F_new = self._energy_forces_from_mw(self.mw_coords)
            maxF, rmsF = float(np.max(np.abs(F_new))), float(np.sqrt(np.mean(F_new ** 2)))
            if p.print_each:
                self._print_iter_line(it, E_new, (E_new - E_ts) * KCAL_PER_EH, maxF, rmsF)
            records.append({"E": E_new, "maxG": maxF, "rmsG": rmsF, "x": self.atoms.get_positions().copy()})
            if (maxF <= p.f_max_th) and (rmsF <= p.f_rms_th):
                self._print_hurray()
                break
        return {"title": title, "records": records, "E_ts": E_ts}
