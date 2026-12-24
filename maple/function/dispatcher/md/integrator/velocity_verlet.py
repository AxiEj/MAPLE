"""Symplectic Velocity Verlet integrator (full-step and split/LFMiddle primitives)."""

import numpy as np
from ase import Atoms

from ..utils import AMU_TO_AU, BOHR_TO_ANGSTROM, FS_TO_AU, HA_PER_ANG_TO_AU


class VelocityVerlet:
    """Velocity Verlet integrator for NVE/NVT/NPT dynamics (velocities and forces in a.u.)."""

    def __init__(self, atoms: Atoms, timestep: float):
        self.atoms = atoms
        self.timestep_fs = timestep
        self.timestep = timestep * FS_TO_AU
        self.masses = atoms.get_masses() * AMU_TO_AU

    def _drift(self, velocities: np.ndarray, dt_scale: float) -> None:
        positions = self.atoms.get_positions()
        positions += velocities * (dt_scale * self.timestep) * BOHR_TO_ANGSTROM
        self.atoms.set_positions(positions)
        if any(self.atoms.pbc):
            self.atoms.wrap()

    def _forces_au(self) -> np.ndarray:
        return self.atoms.get_forces() * HA_PER_ANG_TO_AU

    def step(self, velocities: np.ndarray, forces: np.ndarray = None) -> tuple:
        masses = self.masses[:, np.newaxis]
        if forces is None:
            forces = self._forces_au()
        velocities = velocities + 0.5 * forces / masses * self.timestep
        self._drift(velocities, 1.0)
        forces = self._forces_au()
        velocities = velocities + 0.5 * forces / masses * self.timestep
        return velocities, forces

    def half_step_v(self, velocities: np.ndarray) -> np.ndarray:
        velocities += 0.5 * self._forces_au() / self.masses[:, np.newaxis] * self.timestep
        return velocities

    def half_step_r(self, velocities: np.ndarray):
        self._drift(velocities, 0.5)

    def lfmiddle_full_kick(self, velocities: np.ndarray, forces: np.ndarray) -> np.ndarray:
        return velocities + forces / self.masses[:, np.newaxis] * self.timestep

    def full_step_r(self, velocities: np.ndarray):
        self._drift(velocities, 1.0)

    def complete_step_v(self, velocities: np.ndarray) -> np.ndarray:
        return self.half_step_v(velocities)

    def split_step(self, velocities: np.ndarray, forces: np.ndarray) -> np.ndarray:
        v_half = velocities + 0.5 * forces / self.masses[:, np.newaxis] * self.timestep
        self.half_step_r(v_half)
        return v_half

    def lfmiddle_post_thermostat(self, velocities: np.ndarray) -> tuple:
        self.half_step_r(velocities)
        return velocities, self._forces_au()

    def complete_split_step(self, velocities: np.ndarray) -> tuple:
        velocities, forces = self.lfmiddle_post_thermostat(velocities)
        return velocities + 0.5 * forces / self.masses[:, np.newaxis] * self.timestep, forces
