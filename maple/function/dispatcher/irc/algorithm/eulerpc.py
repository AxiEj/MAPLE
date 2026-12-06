# -*- coding: utf-8 -*-
"""Euler Predictor-Corrector (EulerPC) IRC integrator."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from ._base import (
    BOHR_TO_ANG, KCAL_PER_EH, DWI, IRCBase, IRCBaseParams,
    _norm, _unit, masses_D, to_f64, v1, write_xyz,
)
from .logger import log_info


@dataclass
class EulerPCParams(IRCBaseParams):
    max_pred_steps: int = 500
    loose_cycles: int = 3
    dwi_n: int = 4
    mbs_max_k: int = 15
    mbs_points: int = 20
    mbs_tol: float = 1e-5


class EulerPC(IRCBase):
    METHOD_NAME = "EulerPC"
    PARAM_KEYS = ("eulerpc", "irc")
    USES_DWI = True

    def __init__(self, atoms, output: str, params=None, paras=None):
        super().__init__(atoms, output, params=params, paras=paras)
        self.cur_cycle = 0
        self._early_converged = False

    def _default_params(self):
        return EulerPCParams()

    def _micro_step(self) -> Tuple[np.ndarray, np.ndarray]:
        init_mw = self.mw_coords.copy()
        e_curr, F_cart = self._energy_forces_from_mw(init_mw)
        g_curr = self._gradient_mw_from_forces(F_cart)
        if _norm(g_curr) < 1e-12:
            return np.zeros_like(g_curr), g_curr
        self._refresh_hessian(init_mw, g_curr)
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
            euler_mw = euler_mw + euler_step_len * (-euler_grad / gn)
            euler_grad = g_curr + self.mw_hessian @ (euler_mw - init_mw)

        pred_mw = euler_mw
        if not pred_converged:
            rms_g = float(np.sqrt(np.mean(self._unweight_grad(euler_grad) ** 2)))
            if self.cur_cycle < int(self.p.loose_cycles):
                log_info(["[INFO] EulerPC-IRC: Predictor did not reach target length; entering loose-cycle mode (relaxed convergence).\n"], self.output)
            elif rms_g <= float(self.p.f_rms_th):
                self._early_converged = True
                self.mw_coords = pred_mw
                return self.mw_coords - init_mw, euler_grad
            else:
                log_info([f"[INFO] EulerPC-IRC: Predictor did not converge within max_pred_steps; rms_grad={rms_g:.6e} > tol={float(self.p.f_rms_th):.6e}. Continuing with corrector.\n"], self.output)

        E_pred, F_pred = self._energy_forces_from_mw(pred_mw)
        g_pred = self._gradient_mw_from_forces(F_pred)
        self._update_hessian(pred_mw - init_mw, g_pred - g_curr)
        if self._dwi is not None:
            self._dwi.update(pred_mw.copy(), E_pred, g_pred, self.mw_hessian.copy())
            self.mw_coords = self._corrector_step(init_mw, self._step_len_umw, self._dwi)
        else:
            self.mw_coords = pred_mw
        self.micro_counter += 1
        return self.mw_coords - init_mw, g_pred
