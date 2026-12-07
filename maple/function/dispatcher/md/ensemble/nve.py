"""NVE (microcanonical) ensemble simulation via symplectic Velocity Verlet."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ase import Atoms

from maple.function.timer import timer
from ..integrator.velocity_verlet import VelocityVerlet
from ..utils import (
    FS_TO_AU,
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    apply_runtime_motion_projection,
    calculate_kinetic_energy,
    calculate_temperature,
    describe_dof_policy,
    get_n_dof_from_policy,
    get_runtime_dof_policy,
    initialize_velocities,
    lfmiddle_carried_to_standard,
)
from ._base import MDEnsembleBase


@dataclass
class NVEParams:
    timestep: float = 0.1
    steps: int = 100000
    temperature: float = 300.0
    traj_every: int = 100
    log_every: int = 100
    traj_format: str = "xyz"
    verbose: int = 1
    debug: bool = False
    init_velocities: bool = True
    restart: bool = False
    load_state: bool = False
    rst_file: str = ""
    rst_every: int = 1000
    remove_com: bool = True
    remove_rotation: bool = False
    remove_angular: bool = True
    remove_com_every: int = 0
    remove_angular_every: int = 0
    random_seed: Optional[int] = None


class NVE(MDEnsembleBase):
    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        self._init_common(output, atoms, NVEParams, paras, ("md", "MD", "nve", "NVE"))

    def run(self):
        with timer("MD Simulation (NVE)"):
            self._log_parameters()
            state = self._load_or_init_state("nve", restore_rng=False)
            if state is None:
                return
            velocities, _, step_offset, remaining, _ = state
            if self.params.load_state or self.params.restart:
                velocities = self._restore_standard_velocities(velocities)
            self.atoms.arrays["velocities"] = self._run_simulation(velocities, step_offset=step_offset, n_steps=remaining)

    def _log_parameters(self):
        p = self.params
        com_s = "disabled (remove_com_every=0)" if p.remove_com_every == 0 else (
            f"every {p.remove_com_every} steps" + (" (PBC COM drift removal)" if any(self.atoms.pbc) else ""))
        ang_s = "disabled (PBC — rigid-body rotation is not well-defined)" if any(self.atoms.pbc) else (
            "disabled (remove_angular_every=0)" if p.remove_angular_every == 0 else f"every {p.remove_angular_every} steps")
        self.log_info([
            "\n" + "=" * 80 + f"\n{'NVE MD PARAMETERS':^80}\n" + "=" * 80 + "\n",
            f"Ensemble:           NVE (microcanonical)\nTimestep:           {p.timestep:.3f} fs\nTotal steps:        {p.steps}\nInitial temp:       {p.temperature:.2f} K\n",
            f"\nOutput frequencies:\n  Log every:        {p.log_every} steps\n  Traj every:       {p.traj_every} steps\n",
            f"\nVelocity init:      {p.init_velocities}\nRestart mode:       {p.restart}\nLoad-state mode:    {p.load_state}\nRST every:          {p.rst_every} steps\n"
            f"Remove COM:         {p.remove_com} (initialization-only)\nRemove angular:     {p.remove_angular} (initialization-only; includes COM+rotation)\n"
            f"Remove COM every:   {com_s}\nRemove angular ev.: {ang_s}\n",
            *([f"Random seed:        {p.random_seed}\n"] if p.random_seed is not None else []), "=" * 80 + "\n",
        ])
        if not (p.restart or p.load_state):
            warn = (
                "\n  ┌─ NVT PRE-EQUILIBRATION ADVISORY ──────────────────────────────────────┐\n"
                "  │  Starting NVE from an optimised (0 K) structure without prior NVT     │\n"
                "  │  equilibration can cause an initial TE drop and low mean T.           │\n"
                "  │  Recommended: opt → NVT (≥ 10 ps, Langevin) → NVE (restart=true).     │\n"
                "  └────────────────────────────────────────────────────────────────────────┘\n\n"
            )
            self.log_info([warn])
            print(warn, end="", flush=True)

    def _restore_standard_velocities(self, velocities: np.ndarray) -> np.ndarray:
        if self.logger.resumed_velocity_representation != VELOCITY_REPR_LFMIDDLE_CARRIED:
            return velocities
        forces = self.atoms.get_forces() * HA_PER_ANG_TO_AU
        dt_au = (self.logger.resumed_timestep or self.params.timestep) * FS_TO_AU
        return lfmiddle_carried_to_standard(self.atoms, velocities, forces, dt_au)

    def _initialize_velocities(self) -> np.ndarray:
        p = self.params
        self.log_info([f"\nInitializing velocities at {p.temperature:.2f} K...\n"])
        rng = np.random.default_rng(p.random_seed) if p.random_seed is not None else None
        if not any(self.atoms.pbc) and not p.remove_angular:
            msg = "NOTE: Non-periodic system detected. Consider remove_angular=true or remove_angular_every>0.\n"
            self.log_info([msg]); print(msg, end="", flush=True)
        if not any(self.atoms.pbc) and p.remove_angular and p.remove_angular_every == 0:
            msg = "NOTE: remove_angular=true and remove_angular_every=0 are parallel settings; runtime angular motion will not be projected out.\n"
            self.log_info([msg]); print(msg, end="", flush=True)
        n_dof = get_n_dof_from_policy(get_runtime_dof_policy(self.atoms, remove_com_every=p.remove_com_every, remove_angular_every=p.remove_angular_every))
        v = initialize_velocities(atoms=self.atoms, temperature=p.temperature, remove_com=p.remove_com,
                                  remove_rotation=p.remove_rotation, remove_angular=p.remove_angular, target_n_dof=n_dof, rng=rng)
        self.log_info([f"Initial temperature: {calculate_temperature(self.atoms, v, n_dof=n_dof):.2f} K\n"])
        return v

    def _run_simulation(self, velocities: np.ndarray, step_offset: int = 0, n_steps: int = None) -> np.ndarray:
        n_steps = self.params.steps if n_steps is None else n_steps
        policy = get_runtime_dof_policy(self.atoms, remove_com_every=self.params.remove_com_every, remove_angular_every=self.params.remove_angular_every)
        n_dof = get_n_dof_from_policy(policy)
        self.logger.start_simulation(ensemble="nve", timestep=self.params.timestep, n_steps=n_steps, temperature=self.params.temperature,
                                     atoms=self.atoms, step_offset=step_offset, n_dof=n_dof, dof_description=describe_dof_policy(policy))
        self.logger.log_main(["\nStarting NVE simulation...\n\n"])
        integrator = VelocityVerlet(self.atoms, self.params.timestep)
        dt, inv_m, masses_au = integrator.timestep, integrator.inv_masses, integrator.masses
        v = velocities.copy()
        _, forces, _ = self._eval_md_state(reuse_cache=True)
        for step in range(1, n_steps + 1):
            v = v + (0.5 * dt) * forces * inv_m
            integrator.full_step_r(v)
            pe, forces, _ = self._eval_md_state()
            v = v + (0.5 * dt) * forces * inv_m
            v, _ = apply_runtime_motion_projection(self.atoms, v, step=step, remove_com_every=self.params.remove_com_every, remove_angular_every=self.params.remove_angular_every)
            abs_step = step_offset + step
            ke = calculate_kinetic_energy(self.atoms, v, masses_au=masses_au)
            self.logger.log_step(step=abs_step, time=abs_step * self.params.timestep,
                                 temperature=calculate_temperature(self.atoms, v, n_dof=n_dof, kinetic_energy=ke),
                                 kinetic_energy=ke, potential_energy=pe, total_energy=ke + pe,
                                 atoms=self.atoms, velocities=v, rst_every=self.params.rst_every)
        self.logger.end_simulation(atoms=self.atoms, final_velocities=v)
        self.logger.log_main(["\nNVE simulation completed successfully.\n"])
        return v
