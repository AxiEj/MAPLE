# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from ase import Atoms
from maple.function.calculator._batch import energy_forces_single

from ._common import compute_metrics, finalize_opt_run, format_opt_iter, is_converged, opt_path, write_xyz
from ...jobABC import JobABC


@dataclass
class LBFGSParams:
    memory: int = 5
    curvature: float = 70.0
    max_step: float = 0.2
    max_iter: int = 256
    verbose: int = 1
    log_final_paths: bool = True


class LBFGS(JobABC):
    """Classic L-BFGS optimizer."""

    def __init__(self, atoms: Atoms, output: str, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = self._init_params(LBFGSParams, paras, ("lbfgs", "LBFGS", "opt"))
        p = self.params
        self.log_info([
            "\n" + "=" * 70 + "\nLBFGS Parameters\n" + "=" * 70 + "\n",
            f"memory:     {p.memory}\ncurvature:  {p.curvature}\nmax_step:   {p.max_step}\n"
            f"max_iter:   {p.max_iter}\nverbose:    {p.verbose}\n" + "=" * 70 + "\n\n",
        ])
        self.S: List[np.ndarray] = []
        self.Y: List[np.ndarray] = []
        self.rhos: List[float] = []
        self._last_iter_info = None

    def _two_loop(self, grad_flat: np.ndarray) -> np.ndarray:
        q = grad_flat.copy()
        alphas = []
        for s, y, rho in reversed(list(zip(self.S, self.Y, self.rhos))):
            a = rho * np.dot(s, q)
            alphas.append(a)
            q -= a * y
        gamma = np.dot(self.Y[-1], self.S[-1]) / (np.dot(self.Y[-1], self.Y[-1]) + 1e-20) if self.Y else 1.0 / self.params.curvature
        z = gamma * q
        for (s, y, rho), a in zip(zip(self.S, self.Y, self.rhos), reversed(alphas)):
            z += s * (a - rho * np.dot(y, z))
        direction = -z
        if not np.all(np.isfinite(direction)) or np.dot(direction, grad_flat) >= 0.0:
            direction = -(1.0 / self.params.curvature) * grad_flat
        return direction

    def _clip_step(self, step_cart: np.ndarray) -> np.ndarray:
        max_disp = float(np.max(np.abs(step_cart)))
        if max_disp > self.params.max_step:
            step_cart *= self.params.max_step / max_disp
        return step_cart

    def _update_history(self, s_vec: np.ndarray, y_vec: np.ndarray):
        curvature = np.dot(y_vec, s_vec)
        if not np.isfinite(curvature) or curvature <= 1e-12:
            return
        self.S.append(s_vec.copy()); self.Y.append(y_vec.copy()); self.rhos.append(1.0 / curvature)
        if len(self.S) > self.params.memory:
            self.S.pop(0); self.Y.pop(0); self.rhos.pop(0)

    def _build_iter_message(self, iteration, e, step_cart, f):
        compute_metrics(self.atoms, step_cart, f)
        return format_opt_iter(self.atoms, f"Iteration: {iteration}", e, self.params.verbose)

    def _log_iter(self, info_message):
        if self.params.verbose == 1:
            self.log_info(info_message)

    def _finalize_run(self, e: float, summary: str, opt_traj_file: str, forces=None) -> None:
        finalize_opt_run(self, e, summary, opt_traj_file, forces=forces)

    def run(self) -> Atoms:
        atoms = self.atoms
        opt_traj_file = opt_path(self.output, atoms, "_opt_traj")
        iteration = 0
        r = atoms.get_positions()
        e, f = energy_forces_single(atoms.calc, atoms)
        write_xyz(opt_traj_file, [atoms.copy()], energies=[e], forces=[f])
        self.results = {"atoms": atoms, "energy": e, "forces": f, "iterations": 0, "converged": False}

        while iteration < self.params.max_iter:
            grad = (-f).reshape(-1)
            step = self._clip_step(self._two_loop(grad).reshape(f.shape))
            r_old, grad_old = r.copy(), grad.copy()
            atoms.set_positions(r + step)
            r = atoms.get_positions()
            try:
                e, f = energy_forces_single(atoms.calc, atoms)
            except Exception:
                atoms.set_positions(r_old)
                raise
            step = r - r_old
            self._update_history(step.reshape(-1), (-f).reshape(-1) - grad_old)
            iteration += 1
            self._last_iter_info = self._build_iter_message(iteration, e, step_cart=step, f=f)
            self._log_iter(self._last_iter_info)
            converged = is_converged(atoms)
            self.results.update(energy=e, forces=f, iterations=iteration, converged=converged)
            write_xyz(opt_traj_file, [atoms.copy()], energies=[e], mode="a", start_index=iteration, forces=[f])
            if converged:
                self._finalize_run(e, f"LBFGS converged at iteration {iteration}.", opt_traj_file, forces=f)
                return atoms

        self._finalize_run(e, f"LBFGS did NOT converge after {self.params.max_iter} iterations.", opt_traj_file, forces=f)
        return atoms
