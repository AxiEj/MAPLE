# -*- coding: utf-8 -*-
"""Local Quadratic Approximation (LQA) IRC integrator."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from ._base import (
    BOHR_TO_ANG, KCAL_PER_EH, IRCBase, IRCBaseParams,
    _norm, _unit, masses_D, to_f64, v1, write_xyz,
)


@dataclass
class LQAParams(IRCBaseParams):
    euler_n: int = 5000


class LQA(IRCBase):
    METHOD_NAME = "LQA"
    PARAM_KEYS = ("lqa", "irc")

    def _default_params(self):
        return LQAParams()

    def _micro_step(self) -> Tuple[np.ndarray, np.ndarray]:
        _, F_cart = self._energy_forces_from_mw(self.mw_coords)
        g_curr = self._gradient_mw_from_forces(F_cart)
        if _norm(g_curr) < 1e-12:
            return np.zeros_like(g_curr), g_curr
        coords_curr = self.mw_coords.copy()
        self._refresh_hessian(coords_curr, g_curr)
        self.prev_coords, self.prev_grad = coords_curr, g_curr
        dx = self._lqa_step(g_curr)
        if _norm(dx) > 0.0:
            self.mw_coords = self.mw_coords + dx
            self.micro_counter += 1
        return dx, g_curr
