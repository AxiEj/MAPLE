"""Ornstein-Uhlenbeck velocity substep for LFMiddle Langevin dynamics (Leimkuhler & Matthews 2013)."""
from typing import Optional
import numpy as np
from ase import Atoms

from ..utils import AMU_TO_AU, FS_TO_AU, KELVIN_TO_HARTREE


class LangevinThermostat:
    def __init__(self, atoms: Atoms, temperature: float, friction: float, timestep: float, rng: Optional[np.random.Generator] = None):
        self.atoms = atoms
        self.temperature = temperature
        self.friction = friction / FS_TO_AU
        self.timestep = timestep * FS_TO_AU
        self.masses = atoms.get_masses() * AMU_TO_AU
        self.rng = rng if rng is not None else np.random.default_rng()
        self._c1 = np.exp(-self.friction * self.timestep)
        self._c2 = np.sqrt((1.0 - self._c1 ** 2) * (self.temperature * KELVIN_TO_HARTREE) / self.masses)

    def apply(self, velocities: np.ndarray) -> np.ndarray:
        return self._c1 * velocities + self._c2[:, None] * self.rng.standard_normal(velocities.shape)
