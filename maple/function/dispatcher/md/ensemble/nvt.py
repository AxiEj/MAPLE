"""NVT (canonical) ensemble implementation (Langevin LFMiddle & Bussi V-rescale)."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from ase import Atoms

from maple.function.timer import timer
from ._base import BaseEnsemble, BaseMDParams
from ..integrator.velocity_verlet import VelocityVerlet
from ..rst_io import get_rng_state_hex
from ..utils import (
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    apply_runtime_motion_projection,
    calculate_kinetic_energy,
    calculate_temperature,
    set_atoms_velocity_representation,
)


def _apply_projection_with_work(
    atoms: Atoms,
    velocities: np.ndarray,
    *,
    step: int,
    remove_com_every: int = 0,
    remove_angular_every: int = 0,
) -> tuple[np.ndarray, str, float]:
    """Apply runtime motion projection and return its kinetic-energy change."""
    ke_before = calculate_kinetic_energy(atoms, velocities)
    projected, projection = apply_runtime_motion_projection(
        atoms, velocities, step=step,
        remove_com_every=remove_com_every, remove_angular_every=remove_angular_every,
    )
    return projected, projection, calculate_kinetic_energy(atoms, projected) - ke_before


@dataclass
class NVTParams(BaseMDParams):
    """Parameters for NVT (canonical) ensemble simulation."""
    thermostat: str = "langevin"
    friction: float = 0.001
    tau_t: float = 100.0


class NVT(BaseEnsemble):
    """NVT (canonical) ensemble simulation."""

    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        super().__init__(output, atoms, NVTParams, paras, ("md", "MD", "nvt", "NVT"))
        self.thermostat = self._init_thermostat(paras)

    def run(self):
        """Execute NVT simulation."""
        with timer("MD Simulation (NVT)"):
            self._log_parameters()
            state = self._prepare_initial_state("nvt", restore_rng=True)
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
            "\n" + "=" * 80 + "\n", f"{'NVT MD PARAMETERS':^80}\n", "=" * 80 + "\n",
            f"Ensemble:           NVT (canonical)\n",
            f"Thermostat:         {p.thermostat}\n",
            f"Timestep:           {p.timestep:.3f} fs\n",
            f"Total steps:        {p.steps}\n",
            f"Temperature:        {p.temperature:.2f} K\n",
            (f"Friction (γ):       {p.friction:.4f} 1/fs\n" if p.thermostat == "langevin"
             else f"τ_T:                {p.tau_t:.1f} fs\n"),
            f"\nOutput frequencies:\n",
            f"  Log every:        {p.log_every} steps\n",
            f"  Traj every:       {p.traj_every} steps\n",
            f"\nVelocity init:      {p.init_velocities}\n",
            f"Restart mode:       {p.restart}\n",
            f"Load-state mode:    {p.load_state}\n",
            f"RST every:          {p.rst_every} steps\n",
            f"Remove COM:         {p.remove_com} (initialization-only)\n",
            f"Remove angular:     {p.remove_angular} (initialization-only; includes COM+rotation)\n",
            f"Remove COM every:   {p.remove_com_every} (runtime-only)\n",
            f"Remove angular ev.: {p.remove_angular_every} (runtime-only; includes COM+rotation)\n",
        ]
        if p.random_seed is not None:
            lines.append(f"Random seed:        {p.random_seed}\n")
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
        is_vrescale = self.params.thermostat == "v-rescale"
        velocities, velocity_representation, force_conv = self._resolve_thermostat_velocities(
            velocities, velocity_representation, is_langevin, source_timestep_au
        )
        write_sync = bool(is_langevin and velocity_representation == VELOCITY_REPR_LFMIDDLE_CARRIED)

        self.logger.start_simulation(
            ensemble="nvt",
            timestep=self.params.timestep,
            n_steps=n_steps,
            temperature=self.params.temperature,
            atoms=self.atoms,
            step_offset=step_offset,
            velocity_representation=velocity_representation,
            n_dof=self._runtime_n_dof,
            dof_description=self._runtime_dof_description,
            write_sync_thermo=write_sync,
            write_conserved_energy=is_vrescale,
        )
        self.logger.log_main([f"\nStarting NVT simulation ({self.params.thermostat})...\n\n"])

        integrator = VelocityVerlet(self.atoms, self.params.timestep)
        v = velocities.copy()
        forces = force_conv if force_conv is not None else (self.atoms.get_forces() * HA_PER_ANG_TO_AU)
        w_bath = 0.0

        for step in range(1, n_steps + 1):
            if is_vrescale:
                v, forces = integrator.step(v, forces)
                v, delta_w = self.thermostat.apply(v)
                w_bath += delta_w
            else:
                v = integrator.lfmiddle_full_kick(v, forces)
                integrator.half_step_r(v)
                v = self.thermostat.apply(v)
                v, forces = integrator.lfmiddle_post_thermostat(v)

            v, _, delta_w_proj = _apply_projection_with_work(
                self.atoms, v, step=step,
                remove_com_every=self.params.remove_com_every,
                remove_angular_every=self.params.remove_angular_every,
            )
            if is_vrescale:
                w_bath += delta_w_proj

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
                rng_state=get_rng_state_hex(self._rng),
                rst_every=self.params.rst_every,
                conserved_energy=(ke + pe - w_bath) if is_vrescale else None,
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
        self.logger.log_main(["\nNVT simulation completed successfully.\n"])
        return v, velocity_representation
