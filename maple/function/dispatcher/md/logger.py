"""MD simulation logging, trajectory/checkpoint output, and summary statistics."""

import time as _time
from pathlib import Path
from typing import Any, Optional, TextIO
import numpy as np
from ase import Atoms

from .dcd_writer import DCDWriter
from .rst_io import read_rst, rotate_rst_checkpoint
from .utils import (
    VELOCITY_REPR_STANDARD,
    normalize_velocity_representation,
    set_atoms_velocity_representation,
    write_xyz_frame,
)

HARTREE_TO_KJ_PER_MOL = 2625.4996
HARTREE_TO_KCAL_PER_MOL = 627.5095
FS_TO_NS = 1e-6


def _backup_file(path: Path) -> Optional[Path]:
    """GROMACS-style backup: rename existing *path* to #<name>.N#."""
    if not path.exists():
        return None
    n = 1
    while True:
        backup = path.parent / f"#{path.name}.{n}#"
        if not backup.exists():
            path.rename(backup)
            return backup
        n += 1


def _fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _fmt_eta(seconds: float) -> str:
    return "∞" if (seconds <= 0 or seconds > 1e7) else _fmt_duration(seconds)


class MDLogger:
    """Manages MD thermodynamic data, trajectory (XYZ/DCD), checkpoints, and summaries."""

    def __init__(
        self,
        output_path: str,
        log_every: int = 100,
        traj_every: int = 10,
        verbose: int = 1,
        traj_format: str = "xyz",
        debug: bool = False,
    ):
        self.main_output = output_path
        self.log_every = log_every
        self.traj_every = traj_every
        self.verbose = verbose
        self.traj_format = traj_format.lower()
        self.debug = debug

        base = Path(output_path).stem
        parent = Path(output_path).parent
        self.thermo_path = parent / f"{base}_md_thermo.dat"
        self.traj_path = parent / f"{base}_md_traj.{self.traj_format}"
        self.summary_path = parent / f"{base}_md_summary.txt"
        self.final_path = parent / f"{base}_final.xyz"
        self.rst_path = parent / f"{base}_md.rst"
        self.rst_prev_path = parent / f"{base}_md_prev.rst"

        self.thermo_file: Optional[TextIO] = None
        self.traj_file: Any = None

        self.energies: list = []
        self.temperatures: list = []
        self.times: list = []
        self.pressures: list = []
        self.kinetic_energies: list = []
        self.potential_energies: list = []
        self.analysis_energies: list = []
        self.analysis_temperatures: list = []
        self.analysis_kinetic_energies: list = []
        self.analysis_label = "raw"
        self.conserved_energies: list = []
        self._n_atoms = 0
        self._is_pbc = False
        self._n_dof_override: Optional[int] = None
        self._dof_description: Optional[str] = None

        self._n_steps = 0
        self._timestep = 0.0
        self._wall_start = 0.0
        self._last_wall = 0.0
        self._last_step = 0
        self._time_col_w = 14
        self._total_ps = 0.0

        self.resumed_rng_state: Optional[str] = None
        self.resumed_velocity_representation = VELOCITY_REPR_STANDARD
        self.resumed_timestep: Optional[float] = None
        self.velocity_representation = VELOCITY_REPR_STANDARD
        self._protected_restart_inputs: set[Path] = set()

    def log_debug_initial_state(
        self,
        atoms: Atoms,
        velocities: np.ndarray,
        mode: str,
        effective_step: int,
        source: Optional[str] = None,
        rst_step: Optional[int] = None,
        velocity_representation: Optional[str] = None,
    ):
        if not self.debug:
            return
        from .utils import calculate_kinetic_energy, calculate_temperature

        forces = atoms.get_forces()
        p0, v0, f0 = atoms.get_positions()[0], velocities[0], forces[0]
        lines = ["\n[MD_DEBUG_INIT]\n", f"  mode:             {mode}\n"]
        if source is not None:
            lines.append(f"  source:           {source}\n")
        if rst_step is not None:
            lines.append(f"  rst_step:         {rst_step}\n")
        if velocity_representation is not None:
            lines.append(f"  velocity_repr:    {normalize_velocity_representation(velocity_representation)}\n")
        lines += [
            f"  effective_step:   {effective_step}\n",
            f"  atom0_pos(A):     [{p0[0]: .10f}, {p0[1]: .10f}, {p0[2]: .10f}]\n",
            f"  atom0_vel(au):    [{v0[0]: .10f}, {v0[1]: .10f}, {v0[2]: .10f}]\n",
            f"  atom0_force(Ha/A):[{f0[0]: .10f}, {f0[1]: .10f}, {f0[2]: .10f}]\n",
            f"  PE(Ha):           {atoms.get_potential_energy(): .12f}\n",
            f"  KE(Ha):           {calculate_kinetic_energy(atoms, velocities): .12f}\n",
            f"  T(K):             {calculate_temperature(atoms, velocities): .6f}\n",
        ]
        self.log_main(lines)

    def start_simulation(
        self,
        ensemble: str,
        timestep: float,
        n_steps: int,
        temperature: float,
        atoms: Atoms,
        pressure: float = None,
        step_offset: int = 0,
        velocity_representation: str = VELOCITY_REPR_STANDARD,
        n_dof: Optional[int] = None,
        dof_description: Optional[str] = None,
        write_sync_thermo: bool = False,
        write_conserved_energy: bool = False,
    ):
        self._ensemble = ensemble.lower()
        self.velocity_representation = normalize_velocity_representation(velocity_representation)
        set_atoms_velocity_representation(atoms, self.velocity_representation)
        self._n_atoms = len(atoms)
        self._is_pbc = bool(any(atoms.pbc))
        self._timestep = timestep
        self._step_offset = step_offset
        self._n_dof_override = n_dof
        self._dof_description = dof_description
        self._write_sync_thermo = bool(write_sync_thermo)
        self._write_conserved_energy = bool(write_conserved_energy)
        self._n_steps = n_steps + step_offset

        self._wall_start = _time.perf_counter()
        self._last_wall = self._wall_start
        self._last_step = step_offset

        backup_msgs = []
        if step_offset == 0:
            for p in (
                self.thermo_path, self.traj_path, self.summary_path,
                self.final_path, self.rst_path, self.rst_prev_path,
            ):
                if p not in self._protected_restart_inputs:
                    backup = _backup_file(p)
                    if backup is not None:
                        backup_msgs.append(f"  Backed up existing file: {p.name} -> {backup.name}\n")
            self.thermo_file = open(self.thermo_path, "w")
            if self.traj_format == "dcd":
                self.traj_file = DCDWriter(
                    path=self.traj_path, natoms=len(atoms), timestep=timestep,
                    is_periodic=any(atoms.pbc), first_step=step_offset,
                )
            else:
                self.traj_file = open(self.traj_path, "w")

        total_steps = n_steps + step_offset
        header_lines = [
            "\n" + "=" * 80 + "\n", f"{'MD SIMULATION':^80}\n", "=" * 80 + "\n",
            f"Ensemble:        {ensemble.upper()}\n",
            f"Timestep:        {timestep:.3f} fs\n",
            f"Total steps:     {total_steps}\n",
            f"Simulation time: {total_steps * timestep:.2f} fs\n",
            f"Velocity repr:   {self.velocity_representation}\n",
        ]
        if step_offset > 0:
            header_lines += [
                f"Resuming from:   step {step_offset} ({step_offset * timestep / 1000.0:.3f} ps)\n",
                f"Steps remaining: {n_steps}\n",
            ]
        if self._ensemble in ("nvt", "npt"):
            header_lines.append(f"Target temp:     {temperature:.2f} K\n")
        if self._ensemble == "npt" and pressure is not None:
            header_lines.append(f"Target pressure: {pressure:.2f} bar\n")
        header_lines += [
            f"\nSystem:\n",
            f"  Atoms:         {len(atoms)}\n",
            f"  Formula:       {atoms.get_chemical_formula()}\n",
            f"  Charge:        {atoms.info.get('charge', 0)}\n",
            f"  Multiplicity:  {atoms.info.get('mult', 1)}\n",
            "\n" + "=" * 80 + "\n",
        ]
        self.log_main(header_lines)

        if step_offset == 0 and backup_msgs:
            self.log_main(["\nWARNING: Pre-existing output files were backed up:\n"] + backup_msgs + ["\n"])
            for msg in backup_msgs:
                print(f"WARNING: {msg.strip()}")

        if step_offset == 0:
            self.thermo_file.write(f"# MD Simulation - {ensemble.upper()} Ensemble\n# Timestep: {timestep} fs\n")
            base_cols = f"# {'Step':>8} {'Time(fs)':>12} {'Temp(K)':>12} {'KE(Ha)':>15} {'PE(Ha)':>15} {'TE(Ha)':>15}"
            if self._ensemble == "npt":
                base_cols += f" {'Press(bar)':>12} {'Vol(A^3)':>12}"
            elif self._ensemble == "nvt":
                if self._write_sync_thermo:
                    base_cols += f" {'Temp_sync(K)':>15} {'KE_sync(Ha)':>15} {'TE_sync(Ha)':>15}"
                elif self._write_conserved_energy:
                    base_cols += f" {'H_cons_ext(Ha)':>15}"
            self.thermo_file.write(base_cols + "\n")
            self.thermo_file.flush()

        if self.verbose >= 1:
            is_npt = self._ensemble == "npt"
            total_ps = self._n_steps * self._timestep / 1000.0
            w = max(len(f"0.000/{total_ps:.3f}"), len("Time(ps)")) + 1
            hdr = (
                f"\n  {'Step':>9}  {'Time(ps)':>{w}}  {'Progress':>8}  {'T(K)':>8}  {'E_total(Ha)':>15}"
                + (f"  {'H_cons_ext(Ha)':>15}" if self._write_conserved_energy else "")
                + f"  {'Speed(ns/day)':>13}  {'ETA':>10}"
                + (f"  {'P(bar)':>10}" if is_npt else "")
            )
            sep = (
                f"  {'-'*9}  {'-'*w}  {'-'*8}  {'-'*8}  {'-'*15}"
                + (f"  {'-'*15}" if self._write_conserved_energy else "")
                + f"  {'-'*13}  {'-'*10}"
                + (f"  {'-'*10}" if is_npt else "")
            )
            self._time_col_w = w
            self._total_ps = total_ps
            self.log_main([hdr + "\n", sep + "\n"])
            print(hdr)
            print(sep)
            print("", end="", flush=True)

    def log_step(
        self,
        step: int,
        time: float,
        temperature: float,
        kinetic_energy: float,
        potential_energy: float,
        total_energy: float,
        atoms: Atoms,
        velocities: np.ndarray,
        pressure: float = None,
        volume: float = None,
        rng_state: Optional[str] = None,
        rst_every: Optional[int] = None,
        conserved_energy: Optional[float] = None,
        velocity_representation: Optional[str] = None,
        temperature_sync: Optional[float] = None,
        kinetic_energy_sync: Optional[float] = None,
        total_energy_sync: Optional[float] = None,
    ):
        velocity_representation = normalize_velocity_representation(
            velocity_representation or self.velocity_representation
        )
        self.velocity_representation = velocity_representation
        set_atoms_velocity_representation(atoms, velocity_representation)

        te = kinetic_energy + potential_energy
        has_sync = (
            temperature_sync is not None
            and kinetic_energy_sync is not None
            and total_energy_sync is not None
        )
        if has_sync:
            self.analysis_label = "sync-corrected"

        self.energies.append(te)
        self.temperatures.append(temperature)
        self.times.append(time)
        self.kinetic_energies.append(kinetic_energy)
        self.potential_energies.append(potential_energy)
        self.analysis_energies.append(total_energy_sync if total_energy_sync is not None else te)
        self.analysis_temperatures.append(temperature_sync if temperature_sync is not None else temperature)
        self.analysis_kinetic_energies.append(kinetic_energy_sync if kinetic_energy_sync is not None else kinetic_energy)
        if conserved_energy is not None:
            self.conserved_energies.append(conserved_energy)
        if pressure is not None:
            self.pressures.append(pressure)

        row = (
            f"{step:>10} {time:>12.3f} {temperature:>12.2f} "
            f"{kinetic_energy:>15.8f} {potential_energy:>15.8f} {te:>15.8f}"
        )
        if self._ensemble == "npt" and pressure is not None and volume is not None:
            row += f" {pressure:>12.3f} {volume:>12.4f}"
        elif conserved_energy is not None:
            row += f" {conserved_energy:>15.8f}"
        elif self._write_sync_thermo and has_sync:
            row += f" {temperature_sync:>15.2f} {kinetic_energy_sync:>15.8f} {total_energy_sync:>15.8f}"
        self.thermo_file.write(row + "\n")
        self.thermo_file.flush()

        if self.verbose >= 1 and step % 100 == 0:
            now = _time.perf_counter()
            delta_wall = now - self._last_wall
            ns_per_day = (
                (step - self._last_step) * self._timestep / delta_wall / 1e6 * 86400
                if delta_wall > 0 else float("nan")
            )
            self._last_wall, self._last_step = now, step
            remaining_s = (
                (self._n_steps - step) * self._timestep / 1e6 / ns_per_day * 86400
                if (ns_per_day > 0 and ns_per_day == ns_per_day) else float("inf")
            )
            progress_str = f"{(100.0 * step / self._n_steps if self._n_steps > 0 else 0.0):.1f}%"
            speed_str = f"{ns_per_day:.3f}" if ns_per_day == ns_per_day else "---"
            time_str = f"{time / 1000.0:.3f}/{self._total_ps:.3f}"
            p_temp = temperature_sync if temperature_sync is not None else temperature
            p_te = total_energy_sync if total_energy_sync is not None else te
            line = (
                f"  {step:>9}  {time_str:>{self._time_col_w}}  {progress_str:>8}  "
                f"{p_temp:>8.2f}  {p_te:>15.6f}"
                + (f"  {conserved_energy:>15.6f}" if (self._write_conserved_energy and conserved_energy is not None) else "")
                + f"  {speed_str:>13}  {_fmt_eta(remaining_s):>10}"
                + (f"  {pressure:>10.2f}" if (self._ensemble == "npt" and pressure is not None) else "")
            )
            print(f"\r{line:<120}", end="", flush=True)

        if step % self.log_every == 0:
            line = f"  Step {step:>8}  {time:>10.2f} fs  T {temperature:>7.2f} K  E {te:>14.6f} Ha"
            if self._write_conserved_energy and conserved_energy is not None:
                line += f"  H_cons {conserved_energy:>14.6f} Ha"
            self.log_main([line + "\n"])

        if step % self.traj_every == 0:
            if self.traj_format == "dcd":
                self.traj_file.write_frame(atoms, step=step)
            else:
                write_xyz_frame(
                    self.traj_file, atoms, energy=te, frame_number=step,
                    velocity=velocities if self.debug else None,
                    include_velocities=self.debug,
                    rng_state=rng_state,
                    velocity_representation=velocity_representation,
                )
                self.traj_file.flush()

        if rst_every and step % rst_every == 0:
            rotate_rst_checkpoint(
                rst_path=self.rst_path, rst_prev_path=self.rst_prev_path,
                atoms=atoms, velocities=velocities, step=step,
                timestep=self._timestep, ensemble=self._ensemble, energy=te,
                rng_state=rng_state, velocity_representation=velocity_representation,
            )

    def restart_simulation(
        self,
        ensemble: str,
        timestep: float,
        n_steps: int,
        temperature: float,
        atoms: Atoms,
        pressure: float = None,
        rst_file: str = None,
        load_state: bool = False,
    ):
        """Restore state from .rst checkpoint, validate, and open files for resume."""
        from ase.cell import Cell

        has_explicit_rst = rst_file is not None
        if has_explicit_rst:
            rst = Path(rst_file)
            if rst.suffix == "":
                rst = rst.with_suffix(".rst")
            if not rst.is_absolute():
                rst = Path(self.main_output).parent / rst
            candidates = [rst]
        else:
            candidates = [self.rst_path, self.rst_prev_path]

        self._protected_restart_inputs = set()
        state, errors, used_path = None, [], None
        for path in candidates:
            if not path.exists():
                errors.append(f"missing: {path}")
                continue
            try:
                state = read_rst(path)
                used_path = path
                break
            except ValueError as exc:
                errors.append(f"{path.name}: {exc}")
        if state is None:
            raise RuntimeError("MD restart failed: " + "; ".join(errors))

        if state["natoms"] != len(atoms):
            raise RuntimeError(f"Atom count mismatch: rst has {state['natoms']}, input has {len(atoms)}")
        for idx, (rst_sym, inp_sym) in enumerate(zip(state["symbols"], atoms.get_chemical_symbols()), 1):
            if rst_sym != inp_sym:
                raise RuntimeError(f"Element mismatch between rst and input at position {idx}")

        if not load_state:
            if state["ensemble"] != ensemble:
                raise RuntimeError(f"Ensemble mismatch: rst has '{state['ensemble']}', input specifies '{ensemble}'")
            if abs(state["timestep"] - timestep) > 1e-12:
                raise RuntimeError(f"Timestep mismatch: rst has {state['timestep']}, input specifies {timestep}")
            if state["step"] >= n_steps:
                self.log_main([
                    f"\nRestart checkpoint {used_path.name} already completed the "
                    f"requested run ({state['step']}/{n_steps} steps).\n"
                ])
                if not self.final_path.exists():
                    atoms.set_positions(state["positions"])
                    if state["cell"] is not None:
                        atoms.set_cell(Cell.fromcellpar(state["cell"]))
                    if state["pbc"] is not None:
                        atoms.set_pbc(state["pbc"])
                    with open(self.final_path, "w") as f:
                        write_xyz_frame(
                            f, atoms=atoms, energy=state["energy"], frame_number=state["step"],
                            velocity=state["velocities"] if self.debug else None,
                            include_velocities=self.debug,
                            velocity_representation=state.get("velocity_representation"),
                        )
                    self.log_main([f"  Exported final structure: {self.final_path.name}\n"])
                return None

        if has_explicit_rst and used_path in (self.rst_path, self.rst_prev_path):
            self._protected_restart_inputs = {self.rst_path, self.rst_prev_path}

        if load_state:
            if self.debug:
                self.log_main([f"\nLoading state from explicit checkpoint: {used_path.name} (start new run from step 0)\n"])
            step_offset = 0
        else:
            if has_explicit_rst and self.debug:
                self.log_main([f"\nRestarting from explicit checkpoint: {used_path.name} (resume from step {state['step']})\n"])
            step_offset = state["step"]

        atoms.set_positions(state["positions"])
        if state["cell"] is not None:
            atoms.set_cell(Cell.fromcellpar(state["cell"]))
        if state["pbc"] is not None:
            atoms.set_pbc(state["pbc"])

        self.resumed_rng_state = state.get("rng_state")
        self.resumed_velocity_representation = normalize_velocity_representation(state.get("velocity_representation"))
        self.resumed_timestep = state["timestep"]
        self.velocity_representation = self.resumed_velocity_representation
        set_atoms_velocity_representation(atoms, self.velocity_representation)

        self.log_debug_initial_state(
            atoms=atoms, velocities=state["velocities"],
            mode="load_state" if load_state else "restart",
            source=str(used_path), rst_step=state["step"],
            effective_step=step_offset, velocity_representation=self.velocity_representation,
        )

        if not load_state:
            self.thermo_file = open(self.thermo_path, "a" if self.thermo_path.exists() else "w")
            if self.traj_format == "dcd":
                self.traj_file = (
                    DCDWriter.open_for_append(self.traj_path)
                    if self.traj_path.exists()
                    else DCDWriter(
                        path=self.traj_path, natoms=len(atoms), timestep=timestep,
                        is_periodic=any(atoms.pbc), first_step=state["step"],
                    )
                )
            else:
                self.traj_file = open(self.traj_path, "a" if self.traj_path.exists() else "w")
            self.thermo_file.write(f"\n# --- RESTARTED from {used_path.name} step {state['step']} ---\n")
            self.thermo_file.flush()

        return atoms, state["velocities"], step_offset

    def end_simulation(
        self,
        atoms: Atoms = None,
        final_velocities: np.ndarray = None,
        rng_state: str = None,
        velocity_representation: Optional[str] = None,
    ):
        velocity_representation = normalize_velocity_representation(
            velocity_representation or self.velocity_representation
        )
        self.velocity_representation = velocity_representation
        if atoms is not None:
            set_atoms_velocity_representation(atoms, velocity_representation)
        if self.verbose >= 1:
            print(flush=True)

        energies = np.array(self.analysis_energies)
        temperatures = np.array(self.analysis_temperatures)
        times = np.array(self.times)
        ke_arr = np.array(self.analysis_kinetic_energies)
        pe_arr = np.array(self.potential_energies)
        has_conserved = len(self.conserved_energies) > 0
        cons_arr = np.array(self.conserved_energies) if has_conserved else None

        energy_mean, energy_std = float(np.mean(energies)), float(np.std(energies))
        total_time_fs = float(times[-1] - times[0]) if len(times) >= 2 else 0.0
        analysis_time_ps = total_time_fs * 1e-3

        def _linear_drift(arr):
            if len(times) >= 2 and total_time_fs > 0 and len(arr) == len(times):
                return float(np.polyfit(times, arr, 1)[0] * total_time_fs * HARTREE_TO_KCAL_PER_MOL)
            return float("nan")

        drift_value = _linear_drift(energies)
        cons_drift = _linear_drift(cons_arr) if has_conserved else float("nan")
        rel_fluctuation = energy_std / abs(energy_mean) if energy_mean != 0 else float("nan")
        ke_pe_corr = (
            float(np.corrcoef(ke_arr, pe_arr)[0, 1])
            if (len(ke_arr) > 1 and np.std(ke_arr) > 0 and np.std(pe_arr) > 0)
            else float("nan")
        )
        temp_mean, temp_std = float(np.mean(temperatures)), float(np.std(temperatures))
        n_dof = self._n_dof_override
        if n_dof is None:
            n_dof = 3 * self._n_atoms if (self._is_pbc or self._n_atoms == 0) else 3 * self._n_atoms - 3
        n_dof = max(n_dof, 1)
        dof_desc = self._dof_description or (
            "legacy fallback: PBC 3N" if self._is_pbc else "legacy fallback: isolated 3N"
        )
        observed_ratio = temp_std / temp_mean if temp_mean > 0 else float("nan")

        is_nve = self._ensemble == "nve"
        ens_label = self._ensemble.upper()
        drift_label = "H̃ drift" if has_conserved else "Energy drift"
        drift_val = cons_drift if has_conserved else drift_value
        energy_label = (
            "vrescale-conserved" if has_conserved
            else ("lfmiddle-sync-corrected" if self.analysis_label == "sync-corrected" else "vv-raw")
        )

        total_wall = _time.perf_counter() - self._wall_start
        sim_time_ns = total_time_fs * FS_TO_NS
        ns_per_day_avg = (sim_time_ns / total_wall * 86400) if total_wall > 0 else float("nan")
        s_per_ns = (total_wall / sim_time_ns) if (total_wall > 0 and sim_time_ns > 0) else float("nan")
        has_speed = ns_per_day_avg == ns_per_day_avg

        if is_nve:
            sec1 = [
                f"\n{'── [NVE] Energy Conservation ──':^80}\n",
                f"  σ(TE)/|⟨TE⟩|:              {rel_fluctuation:>18.2e}\n",
                f"  {drift_label}:         {drift_val:>+18.6f}  kcal/mol\n",
                f"  Fit window:           {analysis_time_ps:>15.3f}  ps  (full trajectory)\n",
                f"  r(KE,PE):                  {ke_pe_corr:>18.4f}\n",
            ]
            sec2 = [
                f"\n{'── [NVE] Temperature ──':^80}\n",
                f"  ⟨T⟩:                       {temp_mean:>18.2f}  K\n",
                f"  σ(T):                      {temp_std:>18.2f}  K\n",
                f"  σ(T)/<T>:                  {observed_ratio:>18.4f}\n",
                f"  N_dof = {n_dof}  {dof_desc}\n",
            ]
        else:
            sec1 = [
                f"\n{'── [' + ens_label + '] Temperature Control ──':^80}\n",
                f"  ⟨T⟩:                       {temp_mean:>18.2f}  K\n",
                f"  σ(T):                      {temp_std:>18.2f}  K\n",
                f"  N_dof = {n_dof}  {dof_desc}\n",
                f"  r(KE,PE):                  {ke_pe_corr:>18.4f}\n",
            ]
            sec2 = [
                f"\n{'── [' + ens_label + '] Energy ──':^80}\n",
                f"  Mean TE:                   {energy_mean:>18.8f}  Ha\n",
                f"  σ(TE):                     {energy_std:>18.8f}  Ha\n",
                f"  σ(TE)/|⟨TE⟩|:             {rel_fluctuation:>18.2e}\n",
                f"  {drift_label}:         {drift_val:>+18.6f}  kcal/mol\n",
                f"  Fit window:           {analysis_time_ps:>15.3f}  ps  (full trajectory)\n",
            ]

        summary_lines = [
            "\n" + "=" * 80 + "\n", f"{'MD SIMULATION COMPLETED':^80}\n", "=" * 80 + "\n",
            f"  Energy reporting basis:    {energy_label:>18}\n",
            f"\n{'── Energy Statistics ──':^80}\n",
            f"  Mean total energy:         {energy_mean:>18.8f}  Ha\n",
            f"  Std deviation:             {energy_std:>18.8f}  Ha\n",
        ] + sec1 + sec2 + [
            f"\n{'── Performance ──':^80}\n",
            f"  Wall time:                  {_fmt_duration(total_wall):>18}\n",
            f"  Simulation time:            {sim_time_ns * 1000:>15.3f}  ps\n",
        ] + ([
            f"  Average speed:              {ns_per_day_avg:>15.4f}  ns/day\n",
            f"  Time per ns:                {s_per_ns:>15.1f}  s/ns\n",
        ] if has_speed else [])
        self.log_main(summary_lines, echo=True)

        p_mean = float(np.mean(self.pressures)) if self.pressures else None
        p_std = float(np.std(self.pressures)) if self.pressures else None
        with open(self.summary_path, "w") as f:
            f.write(
                f"MD Simulation Summary\n{'=' * 60}\n\n"
                f"Ensemble:                   {ens_label}\n"
                f"Total steps:                {len(self.energies)}\n"
                f"Total time:                 {self.times[-1]:.2f} fs\n"
                f"Number of atoms:            {self._n_atoms}\n"
                f"N_dof:                      {n_dof}  {dof_desc}\n"
                f"Energy reporting basis:     {energy_label}\n\n"
                f"Energy Statistics:\n"
                f"  Mean total energy:        {energy_mean:.8f} Ha\n"
                f"  Std deviation:            {energy_std:.8f} Ha\n\n"
            )
            if is_nve:
                f.write(
                    f"Energy Conservation Metrics [NVE]:\n"
                    f"  σ(TE)/|⟨TE⟩|:            {rel_fluctuation:.2e}\n"
                    f"  {drift_label}:        {drift_val:+.6f} kcal/mol\n"
                    f"  Fit window:          {analysis_time_ps:.3f} ps  (full trajectory)\n"
                    f"  r(KE,PE):                 {ke_pe_corr:.4f}\n\n"
                    f"Temperature Statistics:\n"
                    f"  Mean temperature:         {temp_mean:.2f} K\n"
                    f"  Std deviation:            {temp_std:.2f} K\n"
                    f"  σ(T)/<T>:                 {observed_ratio:.4f}\n"
                )
            else:
                f.write(
                    f"Temperature Control Metrics [{ens_label}]:\n"
                    f"  Mean temperature:         {temp_mean:.2f} K\n"
                    f"  Std deviation:            {temp_std:.2f} K\n"
                    f"  r(KE,PE):                 {ke_pe_corr:.4f}\n\n"
                    f"Energy Metrics [{ens_label}]:\n"
                    f"  σ(TE)/|⟨TE⟩|:            {rel_fluctuation:.2e}\n"
                    f"  {drift_label}:        {drift_val:+.6f} kcal/mol\n"
                    f"  Fit window:          {analysis_time_ps:.3f} ps  (full trajectory)\n"
                )
            if p_mean is not None:
                f.write(
                    f"\nPressure Statistics:\n"
                    f"  Mean pressure:            {p_mean:.3f} bar\n"
                    f"  Std deviation:            {p_std:.3f} bar\n"
                )
            f.write(f"\nPerformance:\n  Wall time:                {_fmt_duration(total_wall)}\n")
            if has_speed:
                f.write(
                    f"  Average speed:            {ns_per_day_avg:.4f} ns/day\n"
                    f"  Time per ns:              {s_per_ns:.1f} s/ns\n"
                )

        if p_mean is not None:
            self.log_main([
                f"\n{'── Pressure Statistics ──':^80}\n",
                f"  Mean pressure:              {p_mean:>18.3f}  bar\n",
                f"  Std deviation:              {p_std:>18.3f}  bar\n",
            ], echo=True)

        final_written = final_xyz_written = False
        if atoms is not None and final_velocities is not None:
            final_energy = self.energies[-1] if self.energies else float("nan")
            final_step = int(round(self.times[-1] / self._timestep)) if (self.times and self._timestep > 0) else 0
            rotate_rst_checkpoint(
                rst_path=self.rst_path, rst_prev_path=self.rst_prev_path,
                atoms=atoms, velocities=final_velocities, step=final_step,
                timestep=self._timestep, ensemble=self._ensemble, energy=final_energy,
                rng_state=rng_state, velocity_representation=velocity_representation,
            )
            final_written = True
            with open(self.final_path, "w") as f:
                write_xyz_frame(
                    f, atoms=atoms, energy=final_energy, frame_number=final_step,
                    velocity=final_velocities if self.debug else None,
                    include_velocities=self.debug,
                    velocity_representation=velocity_representation,
                )
            final_xyz_written = True

        self.log_main([
            f"\n{'── Output Files ──':^80}\n",
            f"  Thermodynamics:             {self.thermo_path.name}\n",
            f"  Trajectory:                 {self.traj_path.name}\n",
            f"  Summary:                    {self.summary_path.name}\n",
            *([f"  Final structure:           {self.final_path.name}\n"
               f"    (Structure handoff only; strict restart state is in {self.rst_path.name})\n"]
              if final_xyz_written else []),
            *([f"  Checkpoint:                 {self.rst_path.name}\n"
               f"  Previous checkpoint:        {self.rst_prev_path.name}\n"]
              if final_written else []),
            "=" * 80 + "\n",
        ], echo=True)

        if self.thermo_file:
            self.thermo_file.close()
        if self.traj_file:
            self.traj_file.close()

    def log_main(self, messages: list, echo: bool = False):
        with open(self.main_output, "a") as f:
            for msg in messages:
                f.write(msg)
        if echo and self.verbose >= 1:
            for msg in messages:
                print(msg, end="", flush=True)
