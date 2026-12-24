"""NPT (isothermal-isobaric) ensemble implementation."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from ase import Atoms

from maple.function.timer import timer
from ._base import BaseEnsemble, BaseMDParams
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
    set_atoms_velocity_representation,
)


@dataclass
class NPTParams(BaseMDParams):
    """Parameters for NPT (isothermal-isobaric) ensemble simulation."""
    pressure: float = 1.0
    thermostat: str = "v-rescale"
    barostat: str = "c-rescale"
    friction: float = 0.001
    tau_t: float = 200.0
    tau_p: float = 2000.0
    compressibility: float = 4.5e-5


class NPT(BaseEnsemble):
    """NPT (isothermal-isobaric) ensemble simulation."""

    _BAROSTAT_CHOICES = {"berendsen", "c-rescale"}

    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        if not any(atoms.pbc):
            raise ValueError(
                "NPT ensemble requires a periodic cell (atoms.pbc must be True). "
                "Use NVT or NVE for non-periodic systems."
            )
        super().__init__(output, atoms, NPTParams, paras, ("md", "MD", "npt", "NPT"))
        if self.params.barostat not in self._BAROSTAT_CHOICES:
            raise ValueError(
                f"Unknown barostat '{self.params.barostat}'. "
                f"Choose from: {self._BAROSTAT_CHOICES}"
            )
        for warning in self._runtime_policy["warnings"]:
            self.log_info([f"\n*** WARNING: {warning}\n"])
        if self.params.remove_angular:
            self.log_info([
                "\n*** WARNING: remove_angular is ignored for NPT/PBC systems; "
                "only initialization COM removal remains active.\n"
            ])
        self.thermostat = self._init_thermostat(paras)
        if self.params.barostat == "berendsen":
            self.barostat = BerendsenBarostat(
                atoms,
                pressure=self.params.pressure,
                tau_p=self.params.tau_p,
                timestep=self.params.timestep,
                compressibility=self.params.compressibility,
            )
        else:
            self.barostat = CRescaleBarostat(
                atoms,
                pressure=self.params.pressure,
                temperature=self.params.temperature,
                tau_p=self.params.tau_p,
                timestep=self.params.timestep,
                compressibility=self.params.compressibility,
                rng=self._rng,
            )

    def _initialize_velocities(self) -> np.ndarray:
        return super()._initialize_velocities(remove_angular=False)

    def run(self):
        """Execute NPT simulation."""
        with timer("MD Simulation (NPT)"):
            self._log_parameters()
            state = self._prepare_initial_state("npt", pressure=self.params.pressure, restore_rng=True)
            if state is None:
                return
            velocities, v_repr, step_offset, remaining, resumed_dt_au = state
            final_velocities, final_repr = self._run_simulation(
                velocities,
                velocity_representation=v_repr,
                step_offset=step_offset,
                n_steps=remaining,
                source_timestep_au=resumed_dt_au,
            )
            self.atoms.arrays["velocities"] = final_velocities
            set_atoms_velocity_representation(self.atoms, final_repr)

    def _log_parameters(self):
        p = self.params
        lines = [
            "\n" + "=" * 80 + "\n", f"{'NPT MD PARAMETERS':^80}\n", "=" * 80 + "\n",
            f"Ensemble:              NPT (isothermal-isobaric)\n",
            f"Thermostat:            {p.thermostat}\n",
            f"Barostat:              {p.barostat}\n",
            f"Timestep:              {p.timestep:.3f} fs\n",
            f"Total steps:           {p.steps}\n",
            f"Temperature:           {p.temperature:.2f} K\n",
            f"Target pressure:       {p.pressure:.2f} bar\n",
            (f"Friction (γ):          {p.friction:.4f} 1/fs\n" if p.thermostat == "langevin"
             else f"τ_T:                   {p.tau_t:.1f} fs\n"),
            f"τ_P:                   {p.tau_p:.1f} fs\n",
            f"Compressibility:       {p.compressibility:.2e} 1/bar\n",
            f"\nOutput frequencies:\n",
            f"  Log every:           {p.log_every} steps\n",
            f"  Traj every:          {p.traj_every} steps\n",
            f"\nVelocity init:         {p.init_velocities}\n",
            f"Restart mode:          {p.restart}\n",
            f"Load-state mode:       {p.load_state}\n",
            f"RST every:             {p.rst_every} steps\n",
            f"Remove COM:            {p.remove_com} (initialization-only)\n",
            f"Remove angular:        {p.remove_angular} (initialization-only; ignored under PBC)\n",
            f"Remove COM every:      {p.remove_com_every} (runtime-only)\n",
            f"Remove angular ev.:    {p.remove_angular_every} (runtime-only; ignored under PBC)\n",
        ]
        if p.random_seed is not None:
            lines.append(f"Random seed:           {p.random_seed}\n")
        lines.append("=" * 80 + "\n")
        self.log_info(lines)

    def _run_simulation(
        self,
        velocities: np.ndarray,
        velocity_representation: str,
        step_offset: int = 0,
        n_steps: int = None,
        source_timestep_au: Optional[float] = None,
    ) -> tuple[np.ndarray, str]:
        if n_steps is None:
            n_steps = self.params.steps

        is_langevin = self.params.thermostat == "langevin"
        velocities, velocity_representation, force_conv = self._resolve_thermostat_velocities(
            velocities, velocity_representation, is_langevin, source_timestep_au
        )
        write_sync = bool(is_langevin and velocity_representation == VELOCITY_REPR_LFMIDDLE_CARRIED)

        self.logger.start_simulation(
            ensemble="npt",
            timestep=self.params.timestep,
            n_steps=n_steps,
            temperature=self.params.temperature,
            atoms=self.atoms,
            pressure=self.params.pressure,
            step_offset=step_offset,
            velocity_representation=velocity_representation,
            n_dof=self._runtime_n_dof,
            dof_description=self._runtime_dof_description,
            write_sync_thermo=write_sync,
        )
        self.logger.log_main([
            f"\nStarting NPT simulation ({self.params.thermostat} + {self.params.barostat})...\n\n"
        ])

        integrator = VelocityVerlet(self.atoms, self.params.timestep)
        v = velocities.copy()
        forces = force_conv if force_conv is not None else (self.atoms.get_forces() * HA_PER_ANG_TO_AU)
        pressure_stress_warned = False

        for step in range(1, n_steps + 1):
            if is_langevin:
                v = integrator.lfmiddle_full_kick(v, forces)
                integrator.half_step_r(v)
                v = self.thermostat.apply(v)
                v, forces = integrator.lfmiddle_post_thermostat(v)
            else:
                v_half = integrator.split_step(v, forces)
                v, _ = self.thermostat.apply(v_half)
                v, forces = integrator.complete_split_step(v)

            self.barostat.apply(v)
            v, _ = apply_runtime_motion_projection(
                self.atoms, v, step=step,
                remove_com_every=self.params.remove_com_every,
                remove_angular_every=self.params.remove_angular_every,
            )
            forces = self.atoms.get_forces() * HA_PER_ANG_TO_AU
            pressure, pressure_stress_warned = compute_instantaneous_pressure(
                self.atoms, v, stress_warned=pressure_stress_warned,
                class_name=type(self.barostat).__name__,
            )

            abs_step = step_offset + step
            ke = calculate_kinetic_energy(self.atoms, v)
            pe = self.atoms.get_potential_energy()
            t_sync, ke_sync, te_sync = self._sync_thermo(v, forces, pe, integrator.timestep, write_sync)

            self.logger.log_step(
                step=abs_step,
                time=abs_step * self.params.timestep,
                temperature=calculate_temperature(self.atoms, v, n_dof=self._runtime_n_dof),
                kinetic_energy=ke,
                potential_energy=pe,
                total_energy=ke + pe,
                atoms=self.atoms,
                velocities=v,
                pressure=pressure,
                volume=self.atoms.get_volume(),
                rng_state=get_rng_state_hex(self._rng),
                rst_every=self.params.rst_every,
                velocity_representation=velocity_representation,
                temperature_sync=t_sync,
                kinetic_energy_sync=ke_sync,
                total_energy_sync=te_sync,
            )

        self.logger.end_simulation(
            atoms=self.atoms,
            final_velocities=v,
            rng_state=get_rng_state_hex(self._rng),
            velocity_representation=velocity_representation,
        )
        self.logger.log_main(["\nNPT simulation completed successfully.\n"])
        return v, velocity_representation
