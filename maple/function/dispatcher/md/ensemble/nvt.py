"""NVT (canonical) ensemble supporting Langevin (LFMiddle) and V-rescale (Bussi 2007)."""
from dataclasses import dataclass
from typing import Optional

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
    set_atoms_velocity_representation,
)
from ._base import MDEnsembleBase


def _apply_projection_with_work(atoms: Atoms, velocities: np.ndarray, *, step: int,
                                remove_com_every: int = 0, remove_angular_every: int = 0) -> tuple[np.ndarray, str, float]:
    ke_before = calculate_kinetic_energy(atoms, velocities)
    proj_v, proj = apply_runtime_motion_projection(atoms, velocities, step=step, remove_com_every=remove_com_every, remove_angular_every=remove_angular_every)
    return proj_v, proj, calculate_kinetic_energy(atoms, proj_v) - ke_before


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
        lines = [
            "\n" + "=" * 80 + "\n", f"{'NVT MD PARAMETERS':^80}\n", "=" * 80 + "\n",
            f"Ensemble:           NVT (canonical)\nThermostat:         {p.thermostat}\nTimestep:           {p.timestep:.3f} fs\nTotal steps:        {p.steps}\nTemperature:        {p.temperature:.2f} K\n",
            t_param,
            f"\nOutput frequencies:\n  Log every:        {p.log_every} steps\n  Traj every:       {p.traj_every} steps\n",
            f"\nVelocity init:      {p.init_velocities}\nRestart mode:       {p.restart}\nLoad-state mode:    {p.load_state}\nRST every:          {p.rst_every} steps\n",
            f"Remove COM:         {p.remove_com} (initialization-only)\nRemove angular:     {p.remove_angular} (initialization-only; includes COM+rotation)\n",
            f"Remove COM every:   {p.remove_com_every} (runtime-only)\nRemove angular ev.: {p.remove_angular_every} (runtime-only; includes COM+rotation)\n",
        ]
        if p.random_seed is not None:
            lines.append(f"Random seed:        {p.random_seed}\n")
        lines.append("=" * 80 + "\n")
        self.log_info(lines)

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
        v = velocities.copy()
        forces = force_conv if force_conv is not None else self.atoms.get_forces() * HA_PER_ANG_TO_AU
        w_bath = 0.0

        for step in range(1, n_steps + 1):
            if is_vrescale:
                v, forces = integrator.step(v, forces)
                v, dw = self.thermostat.apply(v)
                w_bath += dw
            else:
                v = integrator.lfmiddle_full_kick(v, forces)
                integrator.half_step_r(v)
                v = self.thermostat.apply(v)
                v, forces = integrator.lfmiddle_post_thermostat(v)
            v, _, dw_proj = _apply_projection_with_work(self.atoms, v, step=step, remove_com_every=self.params.remove_com_every, remove_angular_every=self.params.remove_angular_every)
            if is_vrescale:
                w_bath += dw_proj

            abs_step = step_offset + step
            ke, pe = calculate_kinetic_energy(self.atoms, v), self.atoms.get_potential_energy()
            t_sync = ke_sync = te_sync = None
            if write_sync:
                t_sync, ke_sync, te_sync = self._compute_sync_thermo(v, forces, integrator.timestep, pe)
            self.logger.log_step(
                step=abs_step, time=abs_step * self.params.timestep,
                temperature=calculate_temperature(self.atoms, v, n_dof=self._runtime_n_dof),
                kinetic_energy=ke, potential_energy=pe, total_energy=ke + pe,
                atoms=self.atoms, velocities=v, rng_state=get_rng_state_hex(self._rng),
                rst_every=self.params.rst_every, conserved_energy=(ke + pe - w_bath) if is_vrescale else None,
                velocity_representation=v_repr, temperature_sync=t_sync, kinetic_energy_sync=ke_sync, total_energy_sync=te_sync,
            )
        self.logger.end_simulation(atoms=self.atoms, final_velocities=v, rng_state=get_rng_state_hex(self._rng), velocity_representation=v_repr)
        self.logger.log_main(["\nNVT simulation completed successfully.\n"])
        return v, v_repr
