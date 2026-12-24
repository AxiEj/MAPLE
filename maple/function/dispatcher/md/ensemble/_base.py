"""Shared base class for NVE, NVT, and NPT MD ensemble drivers."""
from typing import Optional
import numpy as np
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError, all_changes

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


class MDEnsembleBase(JobABC):
    _THERMOSTAT_CHOICES = {"langevin", "v-rescale"}

    def _init_common(self, output: str, atoms: Atoms, param_cls, paras: Optional[dict], section_keys: tuple):
        super().__init__(output)
        if atoms.calc is None:
            raise ValueError("Atoms object must have a calculator attached")
        self.atoms = atoms
        self.params = self._init_params(param_cls, paras, section_keys)
        self.logger = MDLogger(
            output_path=output, log_every=self.params.log_every, traj_every=self.params.traj_every,
            traj_format=self.params.traj_format, verbose=self.params.verbose, debug=self.params.debug,
        )

    def _init_thermostat_and_dof(self, paras: Optional[dict]):
        if self.params.thermostat not in self._THERMOSTAT_CHOICES:
            raise ValueError(f"Unknown thermostat '{self.params.thermostat}'. Choose from: {self._THERMOSTAT_CHOICES}")
        if self.params.thermostat == "v-rescale" and paras and "friction" in paras:
            self.log_info(["\n*** WARNING: 'friction' parameter was specified but thermostat is 'v-rescale'.\n    The friction parameter is only used by the Langevin thermostat.\n    If you intended Langevin dynamics, add: thermostat=langevin\n\n"])
        if self.params.thermostat == "langevin" and paras and "tau_t" in paras:
            self.log_info(["\n*** WARNING: 'tau_t' parameter was specified but thermostat is 'langevin'.\n    The tau_t parameter is only used by the V-rescale thermostat.\n\n"])
        self._rng = np.random.default_rng(self.params.random_seed) if self.params.random_seed is not None else np.random.default_rng()
        policy = get_runtime_dof_policy(self.atoms, remove_com_every=self.params.remove_com_every, remove_angular_every=self.params.remove_angular_every)
        self._runtime_policy = policy
        self._runtime_n_dof = get_n_dof_from_policy(policy)
        self._runtime_dof_description = describe_dof_policy(policy)
        if self.params.thermostat == "langevin":
            self.thermostat = LangevinThermostat(self.atoms, temperature=self.params.temperature, friction=self.params.friction, timestep=self.params.timestep, rng=self._rng)
        else:
            self.thermostat = VRescaleThermostat(self.atoms, temperature=self.params.temperature, tau_t=self.params.tau_t, timestep=self.params.timestep, rng=self._rng, n_dof=self._runtime_n_dof)

    def _prepare_langevin_velocities(self, velocities: np.ndarray, representation: str, forces: np.ndarray, source_timestep_au: Optional[float] = None) -> tuple[np.ndarray, str]:
        if representation == VELOCITY_REPR_LFMIDDLE_CARRIED:
            dt_src = source_timestep_au if source_timestep_au is not None else self.thermostat.timestep
            velocities = lfmiddle_carried_to_standard(self.atoms, velocities, forces, dt_src)
        return standard_to_lfmiddle_carried(self.atoms, velocities, forces, self.thermostat.timestep), VELOCITY_REPR_LFMIDDLE_CARRIED

    def _normalize_thermostat_velocities(self, velocities: np.ndarray, velocity_representation: str, source_timestep_au: Optional[float]):
        is_langevin = self.params.thermostat == "langevin"
        force_conv = self.atoms.get_forces() * HA_PER_ANG_TO_AU if (velocity_representation == VELOCITY_REPR_LFMIDDLE_CARRIED or is_langevin) else None
        dt_conv = source_timestep_au if source_timestep_au is not None else self.thermostat.timestep
        if is_langevin:
            velocities, velocity_representation = self._prepare_langevin_velocities(velocities, velocity_representation, force_conv, source_timestep_au=dt_conv)
        elif velocity_representation == VELOCITY_REPR_LFMIDDLE_CARRIED:
            velocities = lfmiddle_carried_to_standard(self.atoms, velocities, force_conv, dt_conv)
            velocity_representation = VELOCITY_REPR_STANDARD
        else:
            velocity_representation = VELOCITY_REPR_STANDARD
        return velocities, velocity_representation, force_conv

    def _load_or_init_state(self, ensemble: str, pressure: Optional[float] = None, restore_rng: bool = True):
        if self.params.load_state or self.params.restart:
            mode = "load_state" if self.params.load_state else "restart"
            if self.params.init_velocities and self.params.debug:
                self.log_info([f"\n{mode}=True: ignoring init_velocities and using coordinates/velocities from RST.\n"])
            kwargs = dict(ensemble=ensemble, timestep=self.params.timestep, n_steps=self.params.steps,
                          temperature=self.params.temperature, atoms=self.atoms,
                          rst_file=self.params.rst_file or None, load_state=self.params.load_state)
            if pressure is not None:
                kwargs["pressure"] = pressure
            res = self.logger.restart_simulation(**kwargs)
            if res is None:
                return None
            self.atoms, velocities, step_offset = res
            v_repr = self.logger.resumed_velocity_representation
            resumed_dt_au = (self.logger.resumed_timestep * FS_TO_AU if (self.params.load_state and self.logger.resumed_timestep is not None) else None)
            if restore_rng and self.logger.resumed_rng_state is not None:
                restore_rng_from_hex(self._rng, self.logger.resumed_rng_state)
            remaining = self.params.steps if self.params.load_state else (self.params.steps - step_offset)
            return velocities, v_repr, step_offset, remaining, resumed_dt_au

        if "velocities" in self.atoms.arrays and self.params.init_velocities:
            velocities = self.atoms.arrays["velocities"]
            v_repr = get_atoms_velocity_representation(self.atoms)
            self.log_info([f"\nVelocities loaded from input file (T = {calculate_temperature(self.atoms, velocities):.2f} K); skipping random initialisation.\n"])
            src = "input_xyz"
        elif self.params.init_velocities:
            velocities, v_repr, src = self._initialize_velocities(), VELOCITY_REPR_STANDARD, "init_velocities"
        else:
            if "velocities" not in self.atoms.arrays:
                raise ValueError("init_velocities=False, but no velocities found in atoms.arrays")
            velocities, v_repr, src = self.atoms.arrays["velocities"], get_atoms_velocity_representation(self.atoms), "input_xyz"
        self.logger.log_debug_initial_state(self.atoms, velocities, mode=src, effective_step=0, velocity_representation=v_repr if restore_rng else None)
        return velocities, v_repr, 0, self.params.steps, None

    def _eval_md_state(self, need_stress: bool = False, *, reuse_cache: bool = False):
        atoms, calc = self.atoms, self.atoms.calc
        stress_ok = bool(need_stress and getattr(self, "_stress_ok", True) and "stress" in getattr(calc, "implemented_properties", ()))
        res = getattr(calc, "results", {})
        if not (reuse_cache and "energy" in res and "forces" in res and (not stress_ok or "stress" in res)
                and hasattr(calc, "check_state") and not calc.check_state(atoms)):
            if hasattr(calc, "calculate"):
                try:
                    calc.calculate(atoms, properties=["energy", "forces", "stress"] if stress_ok else ["energy", "forces"], system_changes=all_changes)
                except (PropertyNotImplementedError, NotImplementedError, RuntimeError):
                    if not stress_ok:
                        raise
                    self._stress_ok = stress_ok = False
                    calc.calculate(atoms, properties=["energy", "forces"], system_changes=all_changes)
            res = getattr(calc, "results", {})
        if "energy" in res and "forces" in res:
            f = np.asarray(res["forces"], dtype=np.float64)
            if atoms.constraints:
                f = f.copy()
                for c in atoms.constraints:
                    c.adjust_forces(atoms, f)
            s = np.asarray(res["stress"], dtype=np.float64) if (stress_ok and "stress" in res) else None
            if s is not None and s.shape == (3, 3):
                s = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]], dtype=np.float64)
            return float(res["energy"]), f * HA_PER_ANG_TO_AU, s
        return float(atoms.get_potential_energy()), atoms.get_forces() * HA_PER_ANG_TO_AU, None

    def _compute_sync_thermo(self, v: np.ndarray, forces: np.ndarray, dt_au: float, pe: float,
                             masses_au: Optional[np.ndarray] = None, inv_masses: Optional[np.ndarray] = None):
        v_sync = lfmiddle_carried_to_standard(self.atoms, v, forces, dt_au, inv_masses=inv_masses)
        ke_sync = calculate_kinetic_energy(self.atoms, v_sync, masses_au=masses_au)
        t_sync = calculate_temperature(self.atoms, v_sync, n_dof=self._runtime_n_dof, kinetic_energy=ke_sync)
        return t_sync, ke_sync, ke_sync + pe
