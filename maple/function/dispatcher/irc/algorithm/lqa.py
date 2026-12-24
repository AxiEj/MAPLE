# -*- coding: utf-8 -*-
"""Local Quadratic Approximation (LQA) IRC integrator."""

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
class LQAParams(_IRCBaseParams):
    euler_n: int = 5000


class LQA(_IRCBase):
    """Local quadratic approximation IRC integrator."""

    _METHOD_LABEL = "LQA-IRC"
    _PARAMS_KEYS = ("lqa", "irc")
    _PARAMS_CLS = LQAParams

    def _micro_step(self) -> Tuple[np.ndarray, np.ndarray]:
        _, F_cart = self._energy_forces_from_mw(self.mw_coords)
        g_curr = self._gradient_mw_from_forces(F_cart)
        if _norm(g_curr) < 1e-12:
            return np.zeros_like(g_curr), g_curr
        coords_curr = self.mw_coords.copy()
        self._maybe_recalc_or_update_hessian(coords_curr, g_curr)
        self.prev_coords, self.prev_grad = coords_curr, g_curr
        dx = self._lqa_displacement(g_curr)
        if _norm(dx) <= 1e-16:
            return np.zeros_like(g_curr), g_curr
        self.mw_coords = self.mw_coords + dx
        self.micro_counter += 1
        return dx, g_curr

    def _one_side(self, forward: bool, sign: float, q_ts_cart: np.ndarray,
                  v_neg_mw: np.ndarray, E_ts: float) -> Dict[str, any]:
        p = self.p
        title = "FORWARD LQA-IRC" if forward else "BACKWARD LQA-IRC"
        self._print_header(title)
        self._print_conv_thresholds(p.f_max_th, p.f_rms_th)

        q0_mw = self._mw_from_cart(q_ts_cart) + self._scale_mw_step(_unit(v_neg_mw) * sign, 0.5 * self._step_len_mw)
        E0, F0_cart = self._energy_forces_from_mw(q0_mw)
        maxF0, rmsF0 = float(np.max(np.abs(F0_cart))), float(np.sqrt(np.mean(F0_cart ** 2)))
        H0_mw = (self._D[:, None] * self._get_hessian_cart()) * self._D[None, :]

        self.mw_coords = q0_mw.copy()
        self.mw_hessian = H0_mw.copy()
        self.prev_coords = self.prev_grad = None
        self.micro_counter = 0

        if p.print_each:
            self._print_iter_line(0, E0, (E0 - E_ts) * KCAL_PER_EH, maxF0, rmsF0)
        records: List[Dict] = [{"E": E0, "maxG": maxF0, "rmsG": rmsF0, "x": self.atoms.get_positions().copy()}]

        for it in range(1, p.max_steps + 1):
            dx, _ = self._micro_step()
            if _norm(dx) <= 1e-12:
                log_info([f"[INFO] {title}: step too small at step {it}, stopping.\n"], self.output)
                break
            E_new, F_new = self._energy_forces_from_mw(self.mw_coords)
            maxF, rmsF = float(np.max(np.abs(F_new))), float(np.sqrt(np.mean(F_new ** 2)))
            if p.print_each:
                self._print_iter_line(it, E_new, (E_new - E_ts) * KCAL_PER_EH, maxF, rmsF)
            records.append({"E": E_new, "maxG": maxF, "rmsG": rmsF, "x": self.atoms.get_positions().copy()})
            if (maxF <= p.f_max_th) and (rmsF <= p.f_rms_th):
                self._print_hurray()
                break
        return {"title": title, "records": records, "E_ts": E_ts}
