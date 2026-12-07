"""Symplectic Velocity Verlet integrator (with split and LFMiddle legs)."""
import numpy as np
from ase import Atoms

from ..utils import AMU_TO_AU, BOHR_TO_ANGSTROM, FS_TO_AU, HA_PER_ANG_TO_AU


class VelocityVerlet:
    def __init__(self, atoms: Atoms, timestep: float):
        self.atoms = atoms
        self.timestep_fs = timestep
        self.timestep = timestep * FS_TO_AU
        self.masses = atoms.get_masses() * AMU_TO_AU
        self.inv_masses = (1.0 / self.masses)[:, None]
        self._has_pbc = bool(any(atoms.pbc))

    def _drift(self, velocities: np.ndarray, dt: float):
        delta = velocities * (dt * BOHR_TO_ANGSTROM)
        if self.atoms.constraints:
            self.atoms.set_positions(self.atoms.positions + delta)
        else:
            self.atoms.positions += delta
        if self._has_pbc:
            self.atoms.wrap()

    def step(self, velocities: np.ndarray, forces: np.ndarray = None) -> tuple:
        dt, inv_m = self.timestep, self.inv_masses
        if forces is None:
            forces = self.atoms.get_forces() * HA_PER_ANG_TO_AU
        velocities = velocities + (0.5 * dt) * forces * inv_m
        self._drift(velocities, dt)
        forces = self.atoms.get_forces() * HA_PER_ANG_TO_AU
        return velocities + (0.5 * dt) * forces * inv_m, forces

    def half_step_v(self, velocities: np.ndarray) -> np.ndarray:
        velocities += (0.5 * self.timestep) * (self.atoms.get_forces() * HA_PER_ANG_TO_AU) * self.inv_masses
        return velocities

    def half_step_r(self, velocities: np.ndarray):
        self._drift(velocities, 0.5 * self.timestep)

    def lfmiddle_full_kick(self, velocities: np.ndarray, forces: np.ndarray) -> np.ndarray:
        return velocities + self.timestep * forces * self.inv_masses

    def full_step_r(self, velocities: np.ndarray):
        self._drift(velocities, self.timestep)

    def complete_step_v(self, velocities: np.ndarray) -> np.ndarray:
        return self.half_step_v(velocities)

    def split_step(self, velocities: np.ndarray, forces: np.ndarray) -> np.ndarray:
        v_half = velocities + (0.5 * self.timestep) * forces * self.inv_masses
        self.half_step_r(v_half)
        return v_half

    def lfmiddle_post_thermostat(self, velocities: np.ndarray) -> tuple:
        self.half_step_r(velocities)
        return velocities, self.atoms.get_forces() * HA_PER_ANG_TO_AU

    def complete_split_step(self, velocities: np.ndarray) -> tuple:
        velocities, forces = self.lfmiddle_post_thermostat(velocities)
        return velocities + (0.5 * self.timestep) * forces * self.inv_masses, forces
