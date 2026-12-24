# -*- coding: utf-8 -*-
"""Classic L-BFGS geometry optimizer."""
import os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from ._common import compute_metrics, finalize_opt_run, format_iter_message, is_converged, write_xyz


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
        self.log_info([
            "\n" + "=" * 70 + "\nLBFGS Parameters\n" + "=" * 70 + "\n",
            f"memory:     {self.params.memory}\ncurvature:  {self.params.curvature}\n",
            f"max_step:   {self.params.max_step}\nmax_iter:   {self.params.max_iter}\n",
            f"verbose:    {self.params.verbose}\n" + "=" * 70 + "\n\n",
        ])
        self.S: List[np.ndarray] = []
        self.Y: List[np.ndarray] = []
        self.rhos: List[float] = []
        self._last_iter_info = None

    def _two_loop(self, grad_flat: np.ndarray) -> np.ndarray:
        q = grad_flat.copy()
        alpha_list = []
        for s, y, rho in reversed(list(zip(self.S, self.Y, self.rhos))):
            a = rho * np.dot(s, q)
            alpha_list.append(a)
            q -= a * y
        gamma = (
            np.dot(self.Y[-1], self.S[-1]) / (np.dot(self.Y[-1], self.Y[-1]) + 1e-20)
            if self.Y else 1.0 / self.params.curvature
        )
        z = gamma * q
        for (s, y, rho), a in zip(zip(self.S, self.Y, self.rhos), reversed(alpha_list)):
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

    def _update_history(self, s_vec: np.ndarray, y_vec: np.ndarray) -> None:
        curvature = float(np.dot(y_vec, s_vec))
        if not np.isfinite(curvature) or curvature <= 1e-12:
            return
        self.S.append(s_vec.copy())
        self.Y.append(y_vec.copy())
        self.rhos.append(1.0 / curvature)
        if len(self.S) > self.params.memory:
            self.S.pop(0); self.Y.pop(0); self.rhos.pop(0)

    def run(self) -> Atoms:
        base, _ = os.path.splitext(self.output)
        opt_traj_file = base + "_opt_traj.xyz"
        atoms = self.atoms
        r = atoms.get_positions()
        e = float(atoms.get_potential_energy(force_consistent=True))
        write_xyz(opt_traj_file, [atoms.copy()], energies=[e])
        f = atoms.get_forces()

        for iteration in range(1, self.params.max_iter + 1):
            grad = (-f).reshape(-1)
            step = self._clip_step(self._two_loop(grad).reshape(f.shape))
            r_old, grad_old = r.copy(), grad.copy()
            atoms.set_positions(r + step)
            r = atoms.get_positions()
            f = atoms.get_forces()
            e = float(atoms.get_potential_energy(force_consistent=True))
            self._update_history((r - r_old).reshape(-1), (-f).reshape(-1) - grad_old)

            compute_metrics(atoms, step, f)
            last_info = format_iter_message(atoms, e, f"Iteration: {iteration}", self.params.verbose)
            self._last_iter_info = last_info
            if self.params.verbose == 1:
                self.log_info(last_info)

            converged = is_converged(atoms)
            write_xyz(opt_traj_file, [atoms.copy()], energies=[e], mode="a", start_index=iteration)
            if converged:
                finalize_opt_run(self, e, f"LBFGS converged at iteration {iteration}.", opt_traj_file)
                return atoms

        finalize_opt_run(self, e, f"LBFGS did NOT converge after {self.params.max_iter} iterations.", opt_traj_file)
        return atoms
