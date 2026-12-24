"""NPT (isothermal-isobaric) ensemble combining thermostat (V-rescale/Langevin) and barostat (C-rescale/Berendsen)."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ase import Atoms

from maple.function.timer import timer
from ..barostat.berendsen import BerendsenBarostat
from ..barostat.crescale import CRescaleBarostat
from ..integrator.velocity_verlet import VelocityVerlet
from ..rst_io import get_rng_state_hex
from ..utils import (
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    apply_runtime_motion_projection,
    calculate_kinetic_energy,
    calculate_temperature,
    compute_instantaneous_pressure,
    initialize_velocities,
    set_atoms_velocity_representation,
)
from ._base import MDEnsembleBase


@dataclass
class NPTParams:
    timestep: float = 0.1
    steps: int = 100000
    temperature: float = 300.0
    pressure: float = 1.0
    thermostat: str = "v-rescale"
    barostat: str = "c-rescale"
    friction: float = 0.001
    tau_t: float = 200.0
    tau_p: float = 2000.0
    compressibility: float = 4.5e-5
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


class NPT(MDEnsembleBase):
    _BAROSTAT_CHOICES = {"berendsen", "c-rescale"}

    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        if not any(atoms.pbc):
            raise ValueError("NPT ensemble requires a periodic cell (atoms.pbc must be True). Use NVT or NVE for non-periodic systems.")
        self._init_common(output, atoms, NPTParams, paras, ("md", "MD", "npt", "NPT"))
        if self.params.barostat not in self._BAROSTAT_CHOICES:
            raise ValueError(f"Unknown barostat '{self.params.barostat}'. Choose from: {self._BAROSTAT_CHOICES}")
        self._init_thermostat_and_dof(paras)
        for w in self._runtime_policy["warnings"]:
            self.log_info([f"\n*** WARNING: {w}\n"])
        if self.params.remove_angular:
            self.log_info(["\n*** WARNING: remove_angular is ignored for NPT/PBC systems; only initialization COM removal remains active.\n"])
        if self.params.barostat == "berendsen":
            self.barostat = BerendsenBarostat(atoms, pressure=self.params.pressure, tau_p=self.params.tau_p, timestep=self.params.timestep, compressibility=self.params.compressibility)
        else:
            self.barostat = CRescaleBarostat(atoms, pressure=self.params.pressure, temperature=self.params.temperature, tau_p=self.params.tau_p, timestep=self.params.timestep, compressibility=self.params.compressibility, rng=self._rng)

    def run(self):
        with timer("MD Simulation (NPT)"):
            self._log_parameters()
            state = self._load_or_init_state("npt", pressure=self.params.pressure, restore_rng=True)
            if state is None:
                return
            velocities, v_repr, step_offset, remaining, resumed_dt_au = state
            final_v, final_repr = self._run_simulation(velocities, velocity_representation=v_repr,
                                                       step_offset=step_offset, n_steps=remaining, source_timestep_au=resumed_dt_au)
            self.atoms.arrays["velocities"] = final_v
            set_atoms_velocity_representation(self.atoms, final_repr)

    def _log_parameters(self):
        p = self.params
        t_param = f"Friction (γ):          {p.friction:.4f} 1/fs\n" if p.thermostat == "langevin" else f"τ_T:                   {p.tau_t:.1f} fs\n"
        self.log_info([
            "\n" + "=" * 80 + f"\n{'NPT MD PARAMETERS':^80}\n" + "=" * 80 + "\n",
            f"Ensemble:              NPT (isothermal-isobaric)\nThermostat:            {p.thermostat}\nBarostat:              {p.barostat}\n"
            f"Timestep:              {p.timestep:.3f} fs\nTotal steps:           {p.steps}\nTemperature:           {p.temperature:.2f} K\nTarget pressure:       {p.pressure:.2f} bar\n{t_param}"
            f"τ_P:                   {p.tau_p:.1f} fs\nCompressibility:       {p.compressibility:.2e} 1/bar\n",
            f"\nOutput frequencies:\n  Log every:           {p.log_every} steps\n  Traj every:          {p.traj_every} steps\n",
            f"\nVelocity init:         {p.init_velocities}\nRestart mode:          {p.restart}\nLoad-state mode:       {p.load_state}\nRST every:             {p.rst_every} steps\n"
            f"Remove COM:            {p.remove_com} (initialization-only)\nRemove angular:        {p.remove_angular} (initialization-only; ignored under PBC)\n"
            f"Remove COM every:      {p.remove_com_every} (runtime-only)\nRemove angular ev.:    {p.remove_angular_every} (runtime-only; ignored under PBC)\n",
            *([f"Random seed:           {p.random_seed}\n"] if p.random_seed is not None else []), "=" * 80 + "\n",
        ])

    def _initialize_velocities(self) -> np.ndarray:
        p = self.params
        self.log_info([f"\nInitializing velocities at {p.temperature:.2f} K...\n"])
        v = initialize_velocities(atoms=self.atoms, temperature=p.temperature, remove_com=p.remove_com,
                                  remove_rotation=p.remove_rotation, remove_angular=False,
                                  target_n_dof=self._runtime_n_dof, rng=self._rng)
        self.log_info([f"Initial temperature: {calculate_temperature(self.atoms, v, n_dof=self._runtime_n_dof):.2f} K\n"])
        return v

    def _run_simulation(self, velocities: np.ndarray, velocity_representation: str, step_offset: int = 0,
                        n_steps: int = None, source_timestep_au: Optional[float] = None) -> tuple[np.ndarray, str]:
        n_steps = self.params.steps if n_steps is None else n_steps
        velocities, v_repr, force_conv = self._normalize_thermostat_velocities(velocities, velocity_representation, source_timestep_au)
        is_langevin = self.params.thermostat == "langevin"
        write_sync = bool(is_langevin and v_repr == VELOCITY_REPR_LFMIDDLE_CARRIED)

        self.logger.start_simulation(ensemble="npt", timestep=self.params.timestep, n_steps=n_steps, temperature=self.params.temperature,
                                     atoms=self.atoms, pressure=self.params.pressure, step_offset=step_offset,
                                     velocity_representation=v_repr, n_dof=self._runtime_n_dof,
                                     dof_description=self._runtime_dof_description, write_sync_thermo=write_sync)
        self.logger.log_main([f"\nStarting NPT simulation ({self.params.thermostat} + {self.params.barostat})...\n\n"])
        integrator = VelocityVerlet(self.atoms, self.params.timestep)
        dt, inv_m, masses_au = integrator.timestep, integrator.inv_masses, integrator.masses
        masses_amu = self.atoms.get_masses()
        baro_name = type(self.barostat).__name__
        v = velocities.copy()
        pe, forces, stress = self._eval_md_state(need_stress=True, reuse_cache=True)
        # Pressure estimator (logged, and coupled to by the barostat one step later): virial of r_n with
        # the kinetic term of the half-step velocity. Positions advance with v_{n+1/2}, so the discrete
        # virial theorem gives 2<KE(v_half)> = -<W> for every bounded (intramolecular) coordinate and
        # this atomic pressure equals the molecular pressure on average. The full-step velocity would
        # read low by (2/(3V)) * (dt^2/8) * sum_i <F_i^2>/m_i (stiff X-H modes), and a barostat fed with
        # it compresses the box. LF-middle (Langevin) already carries a half-step velocity. Coupling to
        # P(t_n) and scaling r_{n+1} after the drift keeps one calculator evaluation per step.
        v_kin = v if is_langevin else v - (0.5 * dt) * forces * inv_m
        pressure, stress_warned = compute_instantaneous_pressure(self.atoms, v_kin, stress_warned=False, class_name=baro_name, stress=stress, masses=masses_amu)

        rst_every = int(self.params.rst_every or 0)
        traj_every = int(self.params.traj_every or 0)
        xyz_traj = str(self.params.traj_format).lower() != "dcd"

        for step in range(1, n_steps + 1):
            if is_langevin:
                v = integrator.lfmiddle_full_kick(v, forces)
                integrator.half_step_r(v)
                v = self.thermostat.apply(v)
                integrator.half_step_r(v)
                self.barostat.apply(v, pressure=pressure)
                pe, forces, stress = self._eval_md_state(need_stress=True)
            else:
                v = v + (0.5 * dt) * forces * inv_m
                integrator.full_step_r(v)
                self.barostat.apply(v, pressure=pressure)
                v_kin = v  # v_{n+1/2}, already scaled by 1/mu under C-rescale; the next kick makes a new array
                pe, forces, stress = self._eval_md_state(need_stress=True)
                v = v + (0.5 * dt) * forces * inv_m
                v, _ = self.thermostat.apply(v)
            v, _ = apply_runtime_motion_projection(self.atoms, v, step=step, remove_com_every=self.params.remove_com_every, remove_angular_every=self.params.remove_angular_every)
            vol = self.atoms.get_volume()
            pressure, stress_warned = compute_instantaneous_pressure(self.atoms, v if is_langevin else v_kin, stress_warned=stress_warned, class_name=baro_name, stress=stress, masses=masses_amu, volume=vol)

            abs_step = step_offset + step
            ke = calculate_kinetic_energy(self.atoms, v, masses_au=masses_au)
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
                atoms=self.atoms, velocities=v, pressure=pressure, volume=vol,
                rng_state=get_rng_state_hex(self._rng) if need_rng else None, rst_every=self.params.rst_every,
                velocity_representation=v_repr, temperature_sync=t_sync, kinetic_energy_sync=ke_sync, total_energy_sync=te_sync,
            )
        self.logger.end_simulation(atoms=self.atoms, final_velocities=v, rng_state=get_rng_state_hex(self._rng), velocity_representation=v_repr)
        self.logger.log_main(["\nNPT simulation completed successfully.\n"])
        return v, v_repr
