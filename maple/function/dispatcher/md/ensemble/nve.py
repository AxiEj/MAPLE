"""NVE (Microcanonical) ensemble implementation using Velocity Verlet."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from ase import Atoms

from maple.function.timer import timer
from ._base import BaseEnsemble, BaseMDParams
from ..integrator.velocity_verlet import VelocityVerlet
from ..utils import (
    FS_TO_AU,
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    apply_runtime_motion_projection,
    calculate_kinetic_energy,
    calculate_temperature,
    lfmiddle_carried_to_standard,
)


@dataclass
class NVEParams(BaseMDParams):
    """Parameters for NVE (microcanonical) ensemble simulation."""
    remove_angular: bool = True
    remove_com_every: int = 0
    remove_angular_every: int = 0


class NVE(BaseEnsemble):
    """NVE (microcanonical) ensemble simulation."""

    def __init__(self, output: str, atoms: Atoms, paras: Optional[dict] = None):
        super().__init__(output, atoms, NVEParams, paras, ("md", "MD", "nve", "NVE"))

    def run(self):
        """Execute NVE simulation."""
        with timer("MD Simulation (NVE)"):
            self._log_parameters()
            state = self._prepare_initial_state("nve", restore_rng=False)
            if state is None:
                return
            velocities, _v_repr, step_offset, remaining, _dt = state
            if self.params.load_state or self.params.restart:
                velocities = self._restore_standard_velocities(velocities)
            final_velocities = self._run_simulation(
                velocities, step_offset=step_offset, n_steps=remaining
            )
            self.atoms.arrays["velocities"] = final_velocities

    def _log_parameters(self):
        p = self.params
        if any(self.atoms.pbc):
            com_status = ("disabled (remove_com_every=0)" if p.remove_com_every == 0
                          else f"every {p.remove_com_every} steps (PBC COM drift removal)")
            angular_status = "disabled (PBC — rigid-body rotation is not well-defined)"
        else:
            com_status = ("disabled (remove_com_every=0)" if p.remove_com_every == 0
                          else f"every {p.remove_com_every} steps")
            angular_status = ("disabled (remove_angular_every=0)" if p.remove_angular_every == 0
                              else f"every {p.remove_angular_every} steps")
        lines = [
            "\n" + "=" * 80 + "\n", f"{'NVE MD PARAMETERS':^80}\n", "=" * 80 + "\n",
            f"Ensemble:           NVE (microcanonical)\n",
            f"Timestep:           {p.timestep:.3f} fs\n",
            f"Total steps:        {p.steps}\n",
            f"Initial temp:       {p.temperature:.2f} K\n",
            f"\nOutput frequencies:\n",
            f"  Log every:        {p.log_every} steps\n",
            f"  Traj every:       {p.traj_every} steps\n",
            f"\nVelocity init:      {p.init_velocities}\n",
            f"Restart mode:       {p.restart}\n",
            f"Load-state mode:    {p.load_state}\n",
            f"RST every:          {p.rst_every} steps\n",
            f"Remove COM:         {p.remove_com} (initialization-only)\n",
            f"Remove angular:     {p.remove_angular} (initialization-only; includes COM+rotation)\n",
            f"Remove COM every:   {com_status}\n",
            f"Remove angular ev.: {angular_status}\n",
        ]
        if p.random_seed is not None:
            lines.append(f"Random seed:        {p.random_seed}\n")
        lines.append("=" * 80 + "\n")
        self.log_info(lines)

        if not (p.restart or p.load_state):
            nvt_warn = (
                "\n"
                "  ┌─ NVT PRE-EQUILIBRATION ADVISORY ──────────────────────────────────────┐\n"
                "  │  Starting NVE from an optimised (0 K) structure without prior NVT     │\n"
                "  │  equilibration is known to cause:                                      │\n"
                "  │    • A large initial TE drop (~5–10 kcal/mol) in the first ~20 steps  │\n"
                "  │    • Actual mean temperature well below the target value               │\n"
                "  │    • Inflated σ(TE) that cannot be reduced by decreasing dt            │\n"
                "  │                                                                        │\n"
                "  │  Recommended workflow (GROMACS Manual 2024 §3.4.2; AMBER 2023 §3.1): │\n"
                "  │    opt → NVT (≥ 10 ps, Langevin) → NVE (production)                  │\n"
                "  │                                                                        │\n"
                "  │  To suppress: set restart=true (assumes prior NVT was completed).     │\n"
                "  └────────────────────────────────────────────────────────────────────────┘\n\n"
            )
            self.log_info([nvt_warn])
            print(nvt_warn, end="", flush=True)

    def _restore_standard_velocities(self, velocities: np.ndarray) -> np.ndarray:
        if self.logger.resumed_velocity_representation != VELOCITY_REPR_LFMIDDLE_CARRIED:
            return velocities
        forces = self.atoms.get_forces() * HA_PER_ANG_TO_AU
        source_dt_au = (
            self.logger.resumed_timestep * FS_TO_AU
            if self.logger.resumed_timestep is not None
            else self.params.timestep * FS_TO_AU
        )
        return lfmiddle_carried_to_standard(self.atoms, velocities, forces, source_dt_au)

    def _initialize_velocities(self) -> np.ndarray:
        if not any(self.atoms.pbc) and not self.params.remove_angular:
            msg = (
                "NOTE: Non-periodic system detected. In NVE, total angular momentum\n"
                "  is conserved, so any initial L causes rigid-body rotation throughout\n"
                "  the run. Consider setting remove_angular=true for initialization-only\n"
                "  projection, or remove_angular_every>0 for runtime angular removal.\n"
            )
            self.log_info([msg])
            print(msg, end="", flush=True)
        if not any(self.atoms.pbc) and self.params.remove_angular and self.params.remove_angular_every == 0:
            msg = (
                "NOTE: remove_angular=true and remove_angular_every=0 are parallel settings,\n"
                "  not an on/off pair. Initialization removes COM + rigid-body rotation once,\n"
                "  but runtime angular motion will not be projected out during the run.\n"
            )
            self.log_info([msg])
            print(msg, end="", flush=True)
        return super()._initialize_velocities()

    def _run_simulation(self, velocities: np.ndarray, step_offset: int = 0, n_steps: int = None) -> np.ndarray:
        if n_steps is None:
            n_steps = self.params.steps
        self.logger.start_simulation(
            ensemble="nve",
            timestep=self.params.timestep,
            n_steps=n_steps,
            temperature=self.params.temperature,
            atoms=self.atoms,
            step_offset=step_offset,
            n_dof=self._runtime_n_dof,
            dof_description=self._runtime_dof_description,
        )
        self.logger.log_main(["\nStarting NVE simulation...\n\n"])

        integrator = VelocityVerlet(self.atoms, self.params.timestep)
        v = velocities.copy()
        forces = self.atoms.get_forces() * HA_PER_ANG_TO_AU

        for step in range(1, n_steps + 1):
            v, forces = integrator.step(v, forces)
            v, _ = apply_runtime_motion_projection(
                self.atoms, v, step=step,
                remove_com_every=self.params.remove_com_every,
                remove_angular_every=self.params.remove_angular_every,
            )
            abs_step = step_offset + step
            ke = calculate_kinetic_energy(self.atoms, v)
            pe = self.atoms.get_potential_energy()
            self.logger.log_step(
                step=abs_step,
                time=abs_step * self.params.timestep,
                temperature=calculate_temperature(self.atoms, v, n_dof=self._runtime_n_dof),
                kinetic_energy=ke,
                potential_energy=pe,
                total_energy=ke + pe,
                atoms=self.atoms,
                velocities=v,
                rst_every=self.params.rst_every,
            )

        self.logger.end_simulation(atoms=self.atoms, final_velocities=v)
        self.logger.log_main(["\nNVE simulation completed successfully.\n"])
        return v
