"""Shared base classes and helpers for NVE, NVT, and NPT MD ensembles."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from ..logger import MDLogger
from ..rst_io import restore_rng_from_hex
from ..thermostat.langevin import LangevinThermostat
from ..thermostat.vrescale import VRescaleThermostat
from ..utils import (
    FS_TO_AU,
    HA_PER_ANG_TO_AU,
    VELOCITY_REPR_LFMIDDLE_CARRIED,
    VELOCITY_REPR_STANDARD,
    calculate_kinetic_energy,
    calculate_temperature,
    describe_dof_policy,
    get_atoms_velocity_representation,
    get_n_dof_from_policy,
    get_runtime_dof_policy,
    initialize_velocities,
    lfmiddle_carried_to_standard,
    standard_to_lfmiddle_carried,
)


@dataclass
class BaseMDParams:
    """Common MD parameters shared by NVE, NVT, and NPT."""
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
    remove_angular: bool = False
    remove_com_every: int = 100
    remove_angular_every: int = 0
    random_seed: Optional[int] = None


class BaseEnsemble(JobABC):
    """Shared lifecycle, restart/load_state, thermostat, and velocity helpers."""

    _THERMOSTAT_CHOICES = {"langevin", "v-rescale"}

    def __init__(self, output: str, atoms: Atoms, param_cls, paras: Optional[dict], keys: tuple[str, ...]):
        super().__init__(output)
        if atoms.calc is None:
            raise ValueError("Atoms object must have a calculator attached")
        self.atoms = atoms
        self.params = self._init_params(param_cls, paras, keys)
        self._rng = (
            np.random.default_rng(self.params.random_seed)
            if self.params.random_seed is not None
            else np.random.default_rng()
        )
        runtime_policy = get_runtime_dof_policy(
            atoms,
            remove_com_every=self.params.remove_com_every,
            remove_angular_every=self.params.remove_angular_every,
        )
        self._runtime_policy = runtime_policy
        self._runtime_n_dof = get_n_dof_from_policy(runtime_policy)
        self._runtime_dof_description = describe_dof_policy(runtime_policy)
        self.logger = MDLogger(
            output_path=output,
            log_every=self.params.log_every,
            traj_every=self.params.traj_every,
            traj_format=self.params.traj_format,
            verbose=self.params.verbose,
            debug=self.params.debug,
        )

    def _init_thermostat(self, paras: Optional[dict]):
        if self.params.thermostat not in self._THERMOSTAT_CHOICES:
            raise ValueError(
                f"Unknown thermostat '{self.params.thermostat}'. "
                f"Choose from: {self._THERMOSTAT_CHOICES}"
            )
        if self.params.thermostat == "v-rescale" and paras and "friction" in paras:
            self.log_info([
                "\n*** WARNING: 'friction' parameter was specified but thermostat is 'v-rescale'.\n"
                "    The friction parameter is only used by the Langevin thermostat.\n"
                "    If you intended Langevin dynamics, add: thermostat=langevin\n\n"
            ])
        if self.params.thermostat == "langevin" and paras and "tau_t" in paras:
            self.log_info([
                "\n*** WARNING: 'tau_t' parameter was specified but thermostat is 'langevin'.\n"
                "    The tau_t parameter is only used by the V-rescale thermostat.\n\n"
            ])
        if self.params.thermostat == "langevin":
            return LangevinThermostat(
                self.atoms,
                temperature=self.params.temperature,
                friction=self.params.friction,
                timestep=self.params.timestep,
                rng=self._rng,
            )
        return VRescaleThermostat(
            self.atoms,
            temperature=self.params.temperature,
            tau_t=self.params.tau_t,
            timestep=self.params.timestep,
            rng=self._rng,
            n_dof=self._runtime_n_dof,
        )

    def _prepare_langevin_velocities(
        self,
        velocities: np.ndarray,
        representation: str,
        forces: np.ndarray,
        source_timestep_au: Optional[float] = None,
    ) -> tuple[np.ndarray, str]:
        """Return LF-Middle carried velocities for the Langevin path."""
        if representation == VELOCITY_REPR_LFMIDDLE_CARRIED:
            velocities = lfmiddle_carried_to_standard(
                self.atoms,
                velocities,
                forces,
                source_timestep_au if source_timestep_au is not None else self.thermostat.timestep,
            )
        carried = standard_to_lfmiddle_carried(
            self.atoms, velocities, forces, self.thermostat.timestep
        )
        return carried, VELOCITY_REPR_LFMIDDLE_CARRIED

    def _resolve_thermostat_velocities(
        self,
        velocities: np.ndarray,
        velocity_representation: str,
        is_langevin: bool,
        source_timestep_au: Optional[float],
    ) -> tuple[np.ndarray, str, Optional[np.ndarray]]:
        """Convert initial/resumed velocities to the representation expected by the thermostat."""
        force_for_conversion = None
        if velocity_representation == VELOCITY_REPR_LFMIDDLE_CARRIED or is_langevin:
            force_for_conversion = self.atoms.get_forces() * HA_PER_ANG_TO_AU
        conv_dt = source_timestep_au if source_timestep_au is not None else self.thermostat.timestep
        if is_langevin:
            velocities, velocity_representation = self._prepare_langevin_velocities(
                velocities, velocity_representation, force_for_conversion, source_timestep_au=conv_dt
            )
        elif velocity_representation == VELOCITY_REPR_LFMIDDLE_CARRIED:
            velocities = lfmiddle_carried_to_standard(self.atoms, velocities, force_for_conversion, conv_dt)
            velocity_representation = VELOCITY_REPR_STANDARD
        else:
            velocity_representation = VELOCITY_REPR_STANDARD
        return velocities, velocity_representation, force_for_conversion

    def _sync_thermo(
        self, v: np.ndarray, forces: np.ndarray, potential_energy: float, dt_au: float, enabled: bool
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        if not enabled:
            return None, None, None
        v_sync = lfmiddle_carried_to_standard(self.atoms, v, forces, dt_au)
        t_sync = calculate_temperature(self.atoms, v_sync, n_dof=self._runtime_n_dof)
        ke_sync = calculate_kinetic_energy(self.atoms, v_sync)
        return t_sync, ke_sync, ke_sync + potential_energy

    def _prepare_initial_state(
        self, ensemble: str, *, pressure: Optional[float] = None, restore_rng: bool = True
    ):
        """Load RST state or initialize velocities; returns None if a restart is already complete."""
        p = self.params
        if p.load_state or p.restart:
            mode = "load_state" if p.load_state else "restart"
            if p.init_velocities and p.debug:
                self.log_info([
                    f"\n{mode}=True: ignoring init_velocities and using coordinates/velocities from RST.\n"
                ])
            result = self.logger.restart_simulation(
                ensemble=ensemble,
                timestep=p.timestep,
                n_steps=p.steps,
                temperature=p.temperature,
                atoms=self.atoms,
                pressure=pressure,
                rst_file=p.rst_file or None,
                load_state=p.load_state,
            )
            if result is None:
                return None
            self.atoms, velocities, step_offset = result
            v_repr = self.logger.resumed_velocity_representation
            resumed_dt_au = (
                self.logger.resumed_timestep * FS_TO_AU
                if (p.load_state and self.logger.resumed_timestep is not None)
                else None
            )
            if restore_rng and self.logger.resumed_rng_state is not None:
                restore_rng_from_hex(self._rng, self.logger.resumed_rng_state)
            remaining = p.steps if p.load_state else p.steps - step_offset
            return velocities, v_repr, step_offset, remaining, resumed_dt_au

        if "velocities" in self.atoms.arrays and p.init_velocities:
            velocities = self.atoms.arrays["velocities"]
            v_repr = get_atoms_velocity_representation(self.atoms)
            t_check = calculate_temperature(self.atoms, velocities)
            self.log_info([
                f"\nVelocities loaded from input file "
                f"(T = {t_check:.2f} K); skipping random initialisation.\n"
            ])
            source = "input_xyz"
        elif p.init_velocities:
            velocities = self._initialize_velocities()
            v_repr = VELOCITY_REPR_STANDARD
            source = "init_velocities"
        else:
            if "velocities" not in self.atoms.arrays:
                raise ValueError("init_velocities=False, but no velocities found in atoms.arrays")
            velocities = self.atoms.arrays["velocities"]
            v_repr = get_atoms_velocity_representation(self.atoms)
            source = "input_xyz"

        self.logger.log_debug_initial_state(
            self.atoms, velocities, mode=source, effective_step=0, velocity_representation=v_repr
        )
        return velocities, v_repr, 0, p.steps, None

    def _initialize_velocities(self, *, remove_angular: Optional[bool] = None) -> np.ndarray:
        """Initialize velocities from Maxwell-Boltzmann distribution."""
        self.log_info([f"\nInitializing velocities at {self.params.temperature:.2f} K...\n"])
        velocities = initialize_velocities(
            atoms=self.atoms,
            temperature=self.params.temperature,
            remove_com=self.params.remove_com,
            remove_rotation=self.params.remove_rotation,
            remove_angular=self.params.remove_angular if remove_angular is None else remove_angular,
            target_n_dof=self._runtime_n_dof,
            rng=self._rng,
        )
        actual_temp = calculate_temperature(self.atoms, velocities, n_dof=self._runtime_n_dof)
        self.log_info([f"Initial temperature: {actual_temp:.2f} K\n"])
        return velocities
