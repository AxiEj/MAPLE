"""Isotropic Berendsen barostat (Berendsen et al., JCP 81, 3684, 1984)."""
from typing import Optional

import numpy as np
from ase import Atoms

from ..utils import DEFAULT_COMPRESSIBILITY, compute_instantaneous_pressure


class BerendsenBarostat:
    def __init__(self, atoms: Atoms, pressure: float, tau_p: float, timestep: float, compressibility: float = DEFAULT_COMPRESSIBILITY):
        self.atoms = atoms
        self.pressure_target = pressure
        self.tau_p = tau_p
        self.timestep = timestep
        self.compressibility = compressibility
        self._scale_prefactor = compressibility * timestep / tau_p
        self._stress_warned = False

    def get_pressure(self, velocities: np.ndarray, stress=None) -> float:
        p, self._stress_warned = compute_instantaneous_pressure(self.atoms, velocities, self._stress_warned, self.__class__.__name__, stress=stress)
        return p

    def apply(self, velocities: np.ndarray, stress=None, pressure: Optional[float] = None) -> float:
        """Scale cell and positions toward the target; ``pressure`` (bar) overrides the internal estimate."""
        if pressure is None:
            pressure = self.get_pressure(velocities, stress=stress)
        mu3 = float(np.clip(1.0 - self._scale_prefactor * (self.pressure_target - pressure), 0.5 ** 3, 2.0 ** 3))
        if mu3 != 1.0:
            self.atoms.set_cell(self.atoms.get_cell() * (mu3 ** (1.0 / 3.0)), scale_atoms=True)
        return pressure
