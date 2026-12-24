# -*- coding: utf-8 -*-
"""Euler-based Predictor-Corrector (EulerPC) IRC integrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms

from ._base import (
    BOHR_TO_ANG,
    DWI,
    KCAL_PER_EH,
    _IRCBase,
    _IRCBaseParams,
    _norm,
    _taylor_energy,
    _taylor_grad,
    _unit,
    masses_D,
    to_f64,
    v1,
    write_xyz,
)
from .logger import log_error, log_info


@dataclass
class EulerPCParams(_IRCBaseParams):
    max_pred_steps: int = 500
    loose_cycles: int = 3
    dwi_n: int = 4
    mbs_max_k: int = 15
    mbs_points: int = 20
    mbs_tol: float = 1e-5


class EulerPC(_IRCBase):
    """Euler predictor + DWI/mBS corrector IRC integrator."""

    _METHOD_LABEL = "EulerPC-IRC"
    _PARAMS_KEYS = ("eulerpc", "irc")
    _PARAMS_CLS = EulerPCParams

    def __init__(self, atoms: Atoms, output: str,
                 params: Optional[EulerPCParams] = None,
                 paras: Optional[dict] = None):
        super().__init__(atoms, output, params=params, paras=paras)
        self.cur_cycle: int = 0
        self._early_converged: bool = False

    def _micro_step(self) -> Tuple[np.ndarray, np.ndarray]:
        init_mw = self.mw_coords.copy()
        e_curr, F_cart = self._energy_forces_from_mw(init_mw)
        g_curr = self._gradient_mw_from_forces(F_cart)
        if _norm(g_curr) < 1e-12:
            return np.zeros_like(g_curr), g_curr

        self._maybe_recalc_or_update_hessian(init_mw, g_curr)
        self.prev_coords, self.prev_grad = init_mw, g_curr
        if self._dwi is not None and self.micro_counter > 0:
            self._dwi.update(init_mw.copy(), e_curr, g_curr, self.mw_hessian.copy())

        conv_fact = self._get_conv_fact(g_curr)
        euler_step_len = self._step_len_mw / (float(self.p.max_pred_steps) / conv_fact)
        euler_mw, euler_grad = init_mw.copy(), g_curr.copy()
        pred_converged = False
        for _ in range(int(self.p.max_pred_steps)):
            if self._unweight_len(euler_mw - init_mw) >= self._step_len_umw:
                pred_converged = True
                break
            gn = _norm(euler_grad)
            if gn < 1e-12:
                break
            euler_mw = euler_mw + euler_step_len * (-euler_grad) / gn
            euler_grad = g_curr + self.mw_hessian.dot(euler_mw - init_mw)

        pred_mw = euler_mw
        if not pred_converged:
            euler_grad_cart = self._unweight_grad(euler_grad)
            rms_grad = float(np.sqrt(np.mean(euler_grad_cart ** 2)))
            if self.cur_cycle < int(self.p.loose_cycles):
                log_info(["[INFO] EulerPC-IRC: Predictor did not reach target length; entering loose-cycle mode.\n"], self.output)
            elif rms_grad <= float(self.p.f_rms_th):
                self._early_converged = True
                self.mw_coords = pred_mw
                return self.mw_coords - init_mw, euler_grad
            else:
                log_info([f"[INFO] EulerPC-IRC: Predictor did not converge within max_pred_steps; rms_grad={rms_grad:.6e} > tol={float(self.p.f_rms_th):.6e}. Continuing with corrector.\n"], self.output)

        E_pred, F_pred = self._energy_forces_from_mw(pred_mw)
        g_pred = self._gradient_mw_from_forces(F_pred)
        self._update_hessian(pred_mw - init_mw, g_pred - g_curr)
        if self._dwi is not None:
            self._dwi.update(pred_mw.copy(), E_pred, g_pred, self.mw_hessian.copy())
            corr_mw = self._corrector_step(init_mw, self._step_len_umw, self._dwi)
        else:
            corr_mw = pred_mw

        self.mw_coords = corr_mw
        self.micro_counter += 1
        return self.mw_coords - init_mw, g_pred

    def _one_side(self, forward: bool, sign: float, q_ts_cart: np.ndarray,
                  v_neg_mw: np.ndarray, E_ts: float) -> Dict[str, any]:
        p = self.p
        title = "FORWARD EulerPC-IRC" if forward else "BACKWARD EulerPC-IRC"
        self._print_header(title)
        self._print_conv_thresholds(p.f_max_th, p.f_rms_th)

        q_ts_mw = self._mw_from_cart(q_ts_cart)
        q0_mw = q_ts_mw + self._scale_mw_step(_unit(v_neg_mw) * sign, 0.5 * self._step_len_mw)
        _, F_ts_cart = self._energy_forces_from_mw(q_ts_mw)
        g_ts_mw = self._gradient_mw_from_forces(F_ts_cart)
        H0_mw = (self._D[:, None] * self._get_hessian_cart()) * self._D[None, :]
        E0, F0_cart = self._energy_forces_from_mw(q0_mw)
        g0_mw = self._gradient_mw_from_forces(F0_cart)
        maxF0, rmsF0 = float(np.max(np.abs(F0_cart))), float(np.sqrt(np.mean(F0_cart ** 2)))

        self.mw_hessian = H0_mw.copy()
        self._update_hessian(q0_mw - q_ts_mw, g0_mw - g_ts_mw)
        self.mw_coords = q0_mw.copy()
        self.prev_coords = self.prev_grad = None
        self.micro_counter = 0
        self._dwi = DWI(n=p.dwi_n, maxlen=2)
        self._dwi.update(q0_mw.copy(), E0, g0_mw, self.mw_hessian.copy())

        if p.print_each:
            self._print_iter_line(0, E0, (E0 - E_ts) * KCAL_PER_EH, maxF0, rmsF0)
        records: List[Dict] = [{"E": E0, "maxG": maxF0, "rmsG": rmsF0, "x": self.atoms.get_positions().copy()}]

        for it in range(1, p.max_steps + 1):
            self.cur_cycle = it - 1
            self._early_converged = False
            dx, _ = self._micro_step()
            if _norm(dx) <= 1e-12:
                log_info([f"[INFO] {title}: step too small at step {it}, stopping.\n"], self.output)
                break
            E_new, F_new = self._energy_forces_from_mw(self.mw_coords)
            maxF, rmsF = float(np.max(np.abs(F_new))), float(np.sqrt(np.mean(F_new ** 2)))
            if p.print_each:
                self._print_iter_line(it, E_new, (E_new - E_ts) * KCAL_PER_EH, maxF, rmsF)
            records.append({"E": E_new, "maxG": maxF, "rmsG": rmsF, "x": self.atoms.get_positions().copy()})
            if self._early_converged or ((maxF <= p.f_max_th) and (rmsF <= p.f_rms_th)):
                self._print_hurray()
                break
        return {"title": title, "records": records, "E_ts": E_ts}
