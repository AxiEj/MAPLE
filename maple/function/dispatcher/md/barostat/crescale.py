"""Isotropic stochastic cell rescaling (C-rescale) barostat (Bernetti & Bussi, JCP 153, 114107, 2020)."""
from typing import Optional
import numpy as np
from ase import Atoms

from ..utils import DEFAULT_COMPRESSIBILITY, EV_PER_ANG3_TO_BAR, HARTREE_TO_EV, KELVIN_TO_HARTREE, compute_instantaneous_pressure


class CRescaleBarostat:
    def __init__(self, atoms: Atoms, pressure: float, temperature: float, tau_p: float, timestep: float,
                 compressibility: float = DEFAULT_COMPRESSIBILITY, rng: Optional[np.random.Generator] = None):
        self.atoms = atoms
        self.pressure_target = pressure
        self.temperature = temperature
        self.tau_p = tau_p
        self.timestep = timestep
        self.compressibility = compressibility
        self.rng = rng if rng is not None else np.random.default_rng()
        self._stress_warned = False
        self._det_prefactor = compressibility * timestep / tau_p
        kT_ev = temperature * KELVIN_TO_HARTREE * HARTREE_TO_EV
        self._noise_prefactor = np.sqrt(2.0 * kT_ev * (compressibility / EV_PER_ANG3_TO_BAR) * (timestep / tau_p))

    def get_pressure(self, velocities: np.ndarray, stress=None) -> float:
        p, self._stress_warned = compute_instantaneous_pressure(self.atoms, velocities, self._stress_warned, self.__class__.__name__, stress=stress)
        return p

    def apply(self, velocities: np.ndarray, stress=None, pressure: Optional[float] = None) -> float:
        """Scale cell, positions (mu) and velocities (1/mu); ``pressure`` (bar) overrides the internal estimate."""
        if pressure is None:
            pressure = self.get_pressure(velocities, stress=stress)
        volume = self.atoms.get_volume()
        dv_det = self._det_prefactor * (pressure - self.pressure_target)
        dv_stoch = self._noise_prefactor / np.sqrt(volume) * self.rng.standard_normal()
        mu3 = float(np.clip(1.0 + dv_det + dv_stoch, 0.5 ** 3, 2.0 ** 3))
        mu = mu3 ** (1.0 / 3.0)
        if mu != 1.0:
            self.atoms.set_cell(self.atoms.get_cell() * mu, scale_atoms=True)
            velocities /= mu
        return pressure
