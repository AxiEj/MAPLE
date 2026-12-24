"""NVT (canonical) ensemble supporting Langevin (LFMiddle) and V-rescale (Bussi 2007)."""
from dataclasses import dataclass
from typing import Optional
import warnings

import numpy as np
from ase import Atoms

from maple.function.timer import timer
from ..integrator.velocity_verlet import VelocityVerlet
from ..rst_io import get_rng_state_hex
from ..utils import (
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    apply_runtime_motion_projection,
    calculate_kinetic_energy,
    calculate_temperature,
    initialize_velocities,
    is_linear_molecule,
    set_atoms_velocity_representation,
)
from ._base import MDEnsembleBase


@dataclass
class NVTParams:
    timestep: float = 0.1
    steps: int = 100000
    temperature: float = 300.0
    thermostat: str = "langevin"
    friction: float = 0.001
    tau_t: float = 100.0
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
    remove_angular: bool = False
    remove_com_every: int = 100
    remove_angular_every: int = 0
    random_seed: Optional[int] = None


class NVT(MDEnsembleBase):
    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        self._init_common(output, atoms, NVTParams, paras, ("md", "MD", "nvt", "NVT"))
        self._init_thermostat_and_dof(paras)
        if self.params.thermostat == "v-rescale" and not any(atoms.pbc):
            self._warn_unremoved_rotation_for_vrescale()

    def _warn_unremoved_rotation_for_vrescale(self) -> None:
        """Warn when v-rescale on an isolated system keeps rigid-body rotation."""
        if int(self.params.remove_angular_every) > 0 or len(self.atoms) <= 1:
            return
        n_atoms = len(self.atoms)
        linear = is_linear_molecule(self.atoms)
        internal = max(3 * n_atoms - (5 if linear else 6), 1)
        dof_formula = "3N-5" if linear else "3N-6"
        factor = self._runtime_n_dof / internal
        message = (
            "v-rescale on an isolated (non-periodic) system without runtime rotation "
            "removal (remove_angular_every = 0). Global velocity scaling cannot exchange "
            "energy with the conserved rigid-body rotation, so the target kinetic energy "
            f"of N_f = {self._runtime_n_dof} degrees of freedom goes into {internal} "
            f"internal ones: the internal temperature can reach {factor:.3f} x "
            f"{self.params.temperature:.1f} K = {factor * self.params.temperature:.1f} K "
            "while the logged temperature shows the target. Set remove_angular_every = 1 "
            f"and remove_angular = yes (N_f = {dof_formula}), or use thermostat = langevin."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        self.log_info([f"\n*** WARNING (tumbling and flying ice-cubes): {message}\n\n"])

    def run(self):
        with timer("MD Simulation (NVT)"):
            self._log_parameters()
            state = self._load_or_init_state("nvt", restore_rng=True)
            if state is None:
                return
            velocities, v_repr, step_offset, remaining, resumed_dt_au = state
            final_v, final_repr = self._run_simulation(velocities, velocity_representation=v_repr,
                                                       step_offset=step_offset, n_steps=remaining, source_timestep_au=resumed_dt_au)
            self.atoms.arrays["velocities"] = final_v
            set_atoms_velocity_representation(self.atoms, final_repr)

    def _log_parameters(self):
        p = self.params
        t_param = f"Friction (γ):       {p.friction:.4f} 1/fs\n" if p.thermostat == "langevin" else f"τ_T:                {p.tau_t:.1f} fs\n"
        self.log_info([
            "\n" + "=" * 80 + f"\n{'NVT MD PARAMETERS':^80}\n" + "=" * 80 + "\n",
            f"Ensemble:           NVT (canonical)\nThermostat:         {p.thermostat}\nTimestep:           {p.timestep:.3f} fs\nTotal steps:        {p.steps}\nTemperature:        {p.temperature:.2f} K\n{t_param}",
            f"\nOutput frequencies:\n  Log every:        {p.log_every} steps\n  Traj every:       {p.traj_every} steps\n",
            f"\nVelocity init:      {p.init_velocities}\nRestart mode:       {p.restart}\nLoad-state mode:    {p.load_state}\nRST every:          {p.rst_every} steps\n",
            f"Remove COM:         {p.remove_com} (initialization-only)\nRemove angular:     {p.remove_angular} (initialization-only; includes COM+rotation)\n"
            f"Remove COM every:   {p.remove_com_every} (runtime-only)\nRemove angular ev.: {p.remove_angular_every} (runtime-only; includes COM+rotation)\n",
            *([f"Random seed:        {p.random_seed}\n"] if p.random_seed is not None else []), "=" * 80 + "\n",
        ])

    def _initialize_velocities(self) -> np.ndarray:
        p = self.params
        self.log_info([f"\nInitializing velocities at {p.temperature:.2f} K...\n"])
        v = initialize_velocities(atoms=self.atoms, temperature=p.temperature, remove_com=p.remove_com,
                                  remove_rotation=p.remove_rotation, remove_angular=p.remove_angular,
                                  target_n_dof=self._runtime_n_dof, rng=self._rng)
        self.log_info([f"Initial temperature: {calculate_temperature(self.atoms, v, n_dof=self._runtime_n_dof):.2f} K\n"])
        return v

    def _run_simulation(self, velocities: np.ndarray, velocity_representation: str, step_offset: int = 0,
                        n_steps: int = None, source_timestep_au: Optional[float] = None) -> tuple[np.ndarray, str]:
        n_steps = self.params.steps if n_steps is None else n_steps
        velocities, v_repr, force_conv = self._normalize_thermostat_velocities(velocities, velocity_representation, source_timestep_au)
        is_langevin = self.params.thermostat == "langevin"
        is_vrescale = self.params.thermostat == "v-rescale"
        write_sync = bool(is_langevin and v_repr == VELOCITY_REPR_LFMIDDLE_CARRIED)

        self.logger.start_simulation(ensemble="nvt", timestep=self.params.timestep, n_steps=n_steps, temperature=self.params.temperature,
                                     atoms=self.atoms, step_offset=step_offset, velocity_representation=v_repr,
                                     n_dof=self._runtime_n_dof, dof_description=self._runtime_dof_description,
                                     write_sync_thermo=write_sync, write_conserved_energy=is_vrescale)
        self.logger.log_main([f"\nStarting NVT simulation ({self.params.thermostat})...\n\n"])
        integrator = VelocityVerlet(self.atoms, self.params.timestep)
        dt, inv_m, masses_au = integrator.timestep, integrator.inv_masses, integrator.masses
        v = velocities.copy()
        if force_conv is not None:
            forces = force_conv
        else:
            _, forces, _ = self._eval_md_state(reuse_cache=True)
        w_bath = 0.0

        rst_every = int(self.params.rst_every or 0)
        traj_every = int(self.params.traj_every or 0)
        xyz_traj = str(self.params.traj_format).lower() != "dcd"

        for step in range(1, n_steps + 1):
            if is_vrescale:
                v = v + (0.5 * dt) * forces * inv_m
                integrator.full_step_r(v)
                pe, forces, _ = self._eval_md_state()
                v = v + (0.5 * dt) * forces * inv_m
                v, dw = self.thermostat.apply(v)
                w_bath += dw
            else:
                v = integrator.lfmiddle_full_kick(v, forces)
                integrator.half_step_r(v)
                v = self.thermostat.apply(v)
                integrator.half_step_r(v)
                pe, forces, _ = self._eval_md_state()
            ke_before = calculate_kinetic_energy(self.atoms, v, masses_au=masses_au) if is_vrescale else 0.0
            v, proj = apply_runtime_motion_projection(self.atoms, v, step=step, remove_com_every=self.params.remove_com_every, remove_angular_every=self.params.remove_angular_every)
            ke = calculate_kinetic_energy(self.atoms, v, masses_au=masses_au) if (proj != "none" or not is_vrescale) else ke_before
            if is_vrescale and proj != "none":
                w_bath += ke - ke_before

            abs_step = step_offset + step
            t_sync = ke_sync = te_sync = None
            if write_sync:
                t_sync, ke_sync, te_sync = self._compute_sync_thermo(v, forces, dt, pe, masses_au=masses_au, inv_masses=inv_m)
            need_rng = (
                (rst_every > 0 and abs_step % rst_every == 0)
                or (xyz_traj and traj_every > 0 and abs_step % traj_every == 0)
            )
            self.logger.log_step(
                step=abs_step, time=abs_step * self.params.timestep,
                temperature=calculate_temperature(self.atoms, v, n_dof=self._runtime_n_dof, kinetic_energy=ke),
                kinetic_energy=ke, potential_energy=pe, total_energy=ke + pe,
                atoms=self.atoms, velocities=v, rng_state=get_rng_state_hex(self._rng) if need_rng else None,
                rst_every=self.params.rst_every, conserved_energy=(ke + pe - w_bath) if is_vrescale else None,
                velocity_representation=v_repr, temperature_sync=t_sync, kinetic_energy_sync=ke_sync, total_energy_sync=te_sync,
            )
        self.logger.end_simulation(atoms=self.atoms, final_velocities=v, rng_state=get_rng_state_hex(self._rng), velocity_representation=v_repr)
        self.logger.log_main(["\nNVT simulation completed successfully.\n"])
        return v, v_repr
