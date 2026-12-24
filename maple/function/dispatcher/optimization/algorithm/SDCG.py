# -*- coding: utf-8 -*-
"""SDCG (Steepest Descent + PRP+ Conjugate Gradient) Fusion Optimizer with GDIIS."""
import os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from ._common import compute_metrics, finalize_opt_run, format_iter_message, is_converged, write_xyz
from .DIIS import DIISAccelerator, DIISParams


@dataclass
class SDCGParams:
    max_step: float = 0.2
    max_iter: int = 256
    verbose: int = 1
    sd_enabled: bool = True
    cg_enabled: bool = True
    sd_max_iter: int = 50
    cg_switch_fmax: float = 0.0
    cg_restart_threshold: float = 0.2
    cg_beta_method: str = "prp+"
    diis_enabled: bool = True
    diis_store_every: int = 5
    diis_min_snapshots: int = 3
    diis_memory: int = 6
    log_final_paths: bool = True


class SDCG(JobABC):
    """Phased SD -> PRP+ CG geometry optimizer with optional GDIIS acceleration."""

    def __init__(self, atoms: Atoms, output: str, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = self._init_params(SDCGParams, paras, ("sdcg", "SDCG", "sd", "SD", "cg", "CG", "opt"))
        if isinstance(paras, dict):
            method = paras.get("method", "").lower()
            if method == "sd":
                self.params.sd_enabled, self.params.cg_enabled = True, False
            elif method == "cg":
                self.params.sd_enabled, self.params.cg_enabled = False, True

        self.diis = DIISAccelerator(DIISParams(memory=self.params.diis_memory)) if self.params.diis_enabled else None
        self._phase = "sd" if self.params.sd_enabled else "cg"
        self._sd_iter_count = 0
        self._sd_step_counter = 0
        self._prev_positions: Optional[np.ndarray] = None
        self._prev_forces: Optional[np.ndarray] = None
        self._cg_prev_forces: Optional[np.ndarray] = None
        self._cg_prev_direction: Optional[np.ndarray] = None
        self._last_iter_info: Optional[List[str]] = None
        self._log_params()

    def _log_params(self) -> None:
        p = self.params
        mode = "SD only" if not p.cg_enabled else ("CG only" if not p.sd_enabled else "SD+CG")
        self.log_info([
            "\n" + "=" * 70 + "\nSDCG Parameters\n" + "=" * 70 + "\n",
            f"mode:              {mode}\nmax_step:          {p.max_step}\nmax_iter:          {p.max_iter}\n",
            f"sd_enabled:        {p.sd_enabled}\ncg_enabled:        {p.cg_enabled}\nsd_max_iter:       {p.sd_max_iter}\n",
            f"cg_switch_fmax:    {p.cg_switch_fmax}\ncg_restart_thresh: {p.cg_restart_threshold}\n",
            f"cg_beta_method:    {p.cg_beta_method}\ndiis_enabled:      {p.diis_enabled}\n",
            f"diis_store_every:  {p.diis_store_every}\ndiis_memory:       {p.diis_memory}\n",
            f"verbose:           {p.verbose}\n" + "=" * 70 + "\n\n",
        ])

    def _clip_step(self, step: np.ndarray) -> np.ndarray:
        max_disp = float(np.max(np.abs(step)))
        return step * (self.params.max_step / max_disp) if max_disp > self.params.max_step else step

    def _sd_step(self, forces: np.ndarray) -> np.ndarray:
        return self._clip_step(self.params.max_step * forces)

    def _cg_step(self, forces: np.ndarray) -> np.ndarray:
        if self._cg_prev_forces is None or self._cg_prev_direction is None:
            direction, beta = forces.copy(), 0.0
        else:
            f_curr, f_prev = forces.ravel(), self._cg_prev_forces.ravel()
            denom = float(np.dot(f_prev, f_prev))
            beta = max(float(np.dot(f_curr, f_curr - f_prev)) / denom, 0.0) if denom >= 1e-20 else 0.0
            if abs(float(np.dot(f_curr, f_prev))) >= self.params.cg_restart_threshold * float(np.dot(f_curr, f_curr)):
                beta = 0.0
            direction = forces + beta * self._cg_prev_direction
            if float(np.dot(direction.ravel(), f_curr)) <= 0:
                direction, beta = forces.copy(), 0.0
        self._cg_beta = beta
        step = self._clip_step(self.params.max_step * direction)
        f_max, d_max = float(np.abs(forces).max()), float(np.abs(direction).max())
        self._cg_prev_direction = direction * (f_max / d_max) if (d_max > 0 and f_max > 0) else direction.copy()
        self._cg_prev_forces = forces.copy()
        return step

    def _switch_to_cg(self, iteration: int) -> None:
        self._phase = "cg"
        self._cg_prev_forces = self._cg_prev_direction = None
        if self.diis is not None:
            self.diis.reset()
            self._sd_step_counter = 0
        if self.params.verbose == 1:
            self.log_info([
                f"\n{'=' * 70}\nPhase transition: SD -> CG at iteration {iteration}\n"
                f"  SD iterations completed: {self._sd_iter_count}\n{'=' * 70}\n\n"
            ])

    def _estimate_step_scale(self, forces: np.ndarray) -> float:
        if self._prev_positions is None or self._prev_forces is None:
            return self.params.max_step
        dx = (self.atoms.get_positions() - self._prev_positions).ravel()
        df = (forces - self._prev_forces).ravel()
        df2 = float(np.dot(df, df))
        return max(0.01, min(abs(float(np.dot(dx, df)) / df2), 2.0)) if df2 >= 1e-20 else self.params.max_step

    def _try_diis_acceleration(self, forces: np.ndarray, iteration: int) -> Optional[np.ndarray]:
        if self.diis is None:
            return None
        self._sd_step_counter += 1
        if self._sd_step_counter < self.params.diis_store_every:
            return None
        self._sd_step_counter = 0
        self.diis.store(self.atoms.get_positions(), forces)
        if not self.diis.can_extrapolate():
            return None
        step_scale = self._estimate_step_scale(forces)
        result = self.diis.extrapolate(step_scale=step_scale)
        if result is None:
            if self.params.verbose == 1:
                self.log_info([
                    f"  GDIIS extrapolation failed (iter {iteration}, nvec={len(self.diis.error_vectors)}, "
                    f"step_scale={step_scale:.4f}, reason={getattr(self.diis, '_last_reject_reason', 'unknown')}). Skipping.\n"
                ])
            return None
        new_pos, _ = result
        max_disp = float(np.abs(new_pos - self.atoms.get_positions()).max())
        if max_disp > self.params.max_step * 5.0:
            if self.params.verbose == 1:
                self.log_info([f"  GDIIS step too large (max_disp={max_disp:.4f}, limit={self.params.max_step * 5.0:.4f}). Dropping oldest.\n"])
            self.diis.drop_oldest()
            return None
        return new_pos

    def run(self) -> Atoms:
        base, _ = os.path.splitext(self.output)
        opt_traj_file = base + "_opt_traj.xyz"
        atoms = self.atoms
        energy = float(atoms.get_potential_energy(force_consistent=True))
        write_xyz(opt_traj_file, [atoms.copy()], energies=[energy])
        forces = atoms.get_forces()

        cg_switch = self.params.cg_switch_fmax
        if cg_switch <= 0.0 and self.params.sd_enabled and self.params.cg_enabled:
            init_fmax = float(np.abs(forces).max())
            cg_switch = 0.5 * init_fmax
            if self.params.verbose == 1:
                self.log_info([f"  Auto cg_switch_fmax = {cg_switch:.6f} (0.5 * initial max_f = {init_fmax:.6f})\n"])

        for iteration in range(self.params.max_iter):
            forces = atoms.get_forces()
            if self._phase == "sd" and self.params.cg_enabled:
                if self._sd_iter_count >= self.params.sd_max_iter or (cg_switch > 0 and float(np.abs(forces).max()) < cg_switch):
                    self._switch_to_cg(iteration)

            saved_pos, saved_forces, saved_energy = atoms.get_positions().copy(), forces.copy(), energy
            diis_step = False
            diis_pos = self._try_diis_acceleration(forces, iteration)
            if diis_pos is not None:
                step = self._clip_step(diis_pos - saved_pos)
                atoms.set_positions(saved_pos + step)
                new_e, new_f = float(atoms.get_potential_energy(force_consistent=True)), atoms.get_forces()
                new_fmax, old_fmax = float(np.abs(new_f).max()), float(np.abs(forces).max())
                if new_e > saved_energy + 0.05 and new_fmax > old_fmax * 1.5:
                    atoms.set_positions(saved_pos)
                    self.diis.drop_oldest()
                    if self.params.verbose == 1:
                        self.log_info([
                            f"  GDIIS step rejected (dE={new_e - saved_energy:+.6f}, "
                            f"fmax ratio={new_fmax / old_fmax:.2f}). Falling back to {self._phase.upper()}.\n"
                        ])
                else:
                    energy, forces, diis_step = new_e, new_f, True

            if not diis_step:
                step = self._sd_step(forces) if self._phase == "sd" else self._cg_step(forces)
                atoms.set_positions(atoms.get_positions() + step)
                energy = float(atoms.get_potential_energy(force_consistent=True))
                forces = atoms.get_forces()

            self._prev_positions, self._prev_forces = saved_pos, saved_forces
            if self._phase == "sd":
                self._sd_iter_count += 1

            step_num = iteration + 1
            compute_metrics(atoms, step, forces)
            title = f"Iteration: {step_num} [{self._phase.upper()}]" + (" (GDIIS)" if diis_step else "")
            last_info = format_iter_message(atoms, energy, title, self.params.verbose)
            self._last_iter_info = last_info
            if self.params.verbose == 1:
                self.log_info(last_info)

            converged = is_converged(atoms)
            write_xyz(opt_traj_file, [atoms.copy()], energies=[energy], mode="a", start_index=step_num)
            if converged:
                finalize_opt_run(self, energy, f"SDCG converged at iteration {step_num} (phase: {self._phase.upper()}).", opt_traj_file)
                return atoms

        finalize_opt_run(
            self, energy,
            f"SDCG did NOT converge after {self.params.max_iter} iterations (final phase: {self._phase.upper()}).",
            opt_traj_file,
        )
        return atoms
