"""Stochastic velocity rescaling (V-rescale) thermostat (Bussi et al., JCP 126, 014101, 2007)."""
from typing import Optional
import numpy as np
from ase import Atoms

from ..utils import AMU_TO_AU, FS_TO_AU, KELVIN_TO_HARTREE


class VRescaleThermostat:
    def __init__(self, atoms: Atoms, temperature: float, tau_t: float, timestep: float,
                 rng: Optional[np.random.Generator] = None, n_dof: Optional[int] = None):
        self.atoms = atoms
        self.temperature = temperature
        self.tau_t = tau_t * FS_TO_AU
        self.timestep = timestep * FS_TO_AU
        self.masses = atoms.get_masses() * AMU_TO_AU
        self.rng = rng if rng is not None else np.random.default_rng()
        n_atoms = len(atoms)
        self._n_dof = n_dof if n_dof is not None else (3 * n_atoms if any(atoms.pbc) else 3 * n_atoms - 3)
        self._kT_target = temperature * KELVIN_TO_HARTREE
        self._ke_target = 0.5 * self._n_dof * self._kT_target
        self._decay = np.exp(-self.timestep / self.tau_t)
        self._is_periodic = any(atoms.pbc)

    def _sample_chi2(self, n: int) -> float:
        if n <= 0:
            return 0.0
        if n == 1:
            w = self.rng.standard_normal()
            return float(w * w)
        w = self.rng.standard_normal(n)
        return float(np.dot(w, w))

    def apply(self, velocities: np.ndarray) -> tuple[np.ndarray, float]:
        ke = 0.5 * np.sum(self.masses[:, None] * velocities ** 2)
        if ke < 1e-30:
            return velocities, 0.0
        f = self._decay
        one_minus_f = 1.0 - f
        c = self._ke_target / (self._n_dof * ke)
        r1 = self.rng.standard_normal()
        sum_r2 = self._sample_chi2(self._n_dof - 1)
        alpha_sq = max(f + c * one_minus_f * (r1 * r1 + sum_r2) + 2.0 * np.sqrt(f * c * one_minus_f) * r1, 0.0)
        return np.sqrt(alpha_sq) * velocities, float((alpha_sq - 1.0) * ke)
