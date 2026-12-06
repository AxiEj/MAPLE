# -*- coding: utf-8 -*-
"""Hessian-based Predictor-Corrector (HPC) IRC integrator."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from ._base import (
    BOHR_TO_ANG, KCAL_PER_EH, DWI, IRCBase, IRCBaseParams,
    _norm, _unit, masses_D, to_f64, v1, write_xyz,
)


@dataclass
class HPCParams(IRCBaseParams):
    euler_n: int = 5000
    dwi_n: int = 4
    mbs_max_k: int = 15
    mbs_points: int = 20
    mbs_tol: float = 1e-5


class HPC(IRCBase):
    METHOD_NAME = "HPC"
    PARAM_KEYS = ("hpc", "irc")
    USES_DWI = True

    def _default_params(self):
        return HPCParams()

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

        dx_pred = self._lqa_step(g_curr)
        if _norm(dx_pred) == 0.0:
            return np.zeros_like(g_curr), g_curr
        pred_mw = init_mw + dx_pred
        E_pred, F_pred = self._energy_forces_from_mw(pred_mw)
        g_pred = self._gradient_mw_from_forces(F_pred)
        self._update_hessian(dx_pred, g_pred - g_curr)
        if self._dwi is not None:
            self._dwi.update(pred_mw.copy(), E_pred, g_pred, self.mw_hessian.copy())
            self.mw_coords = self._corrector_step(init_mw, self._step_len_umw, self._dwi)
        else:
            self.mw_coords = pred_mw
        self.micro_counter += 1
        return self.mw_coords - init_mw, g_pred
