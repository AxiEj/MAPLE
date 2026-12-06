# -*- coding: utf-8 -*-
"""Dimer saddle-point search with autograd HVP (fallback to FD via hvp_single)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Callable, Optional

import numpy as np
import torch
from ase import Atoms

from ..._shared import append_xyz_frame, log_info, to_numpy_f64, vec1d, write_xyz
from ...jobABC import JobABC


def write_all_images_xyz(filename: str, atoms: Atoms, energy: Optional[float] = None, iteration: int = 0, forces=None):
    append_xyz_frame(filename, atoms, energy=energy, iteration=iteration, forces=forces, label="Iter", overwrite_le=1)


@dataclass
class DimerParams:
    use_hvp: bool = False
    delta: float = 0.005
    rot_max_iter: int = 5
    rot_alpha: float = 0.5
    rot_f_max_th: float = 1.0e-3
    rot_f_rms_th: float = 5.0e-4
    step0: float = 0.2
    step_max: float = 0.15
    trust_radius: float = 0.15
    f_max_th: float = 5.0e-3
    f_rms_th: float = 1.0e-3
    kappa_to_flip: float = 0.0
    batch_size: Optional[int] = None
    max_iter: int = 200
    use_mass_weight: bool = False
    remove_rigid: bool = True
    n_init: str = "random"
    n_given: Optional[np.ndarray] = None
    save_traj: bool = True
    save_metrics: bool = True


def _get_metric(atoms: Atoms, use_mass_weight: bool):
    if not use_mass_weight:
        return None
    return np.repeat(to_numpy_f64(atoms.get_masses()).reshape(-1, 1), 3, axis=1).reshape(-1)


def _dot(v, w, M=None):
    return float(np.dot(v, w) if M is None else np.dot(M * v, w))


def _norm(v, M=None):
    return math.sqrt(max(_dot(v, v, M=M), 0.0))


def _proj_parallel(F, n, M=None):
    return _dot(F, n, M=M) * n


def _proj_perp(F, n, M=None):
    return F - _proj_parallel(F, n, M=M)


def _normalize(n, M=None, eps=1e-20):
    dn = _norm(n, M=M)
    if dn < eps:
        raise ValueError("Zero-length direction encountered during normalization.")
    return n / dn


def _remove_rigid_body_components(n, atoms: Atoms, M=None):
    X = to_numpy_f64(atoms.get_positions()).reshape(-1, 3)
    v = n.reshape(-1, 3).copy()
    if M is None:
        v -= v.mean(axis=0, keepdims=True)
    else:
        mw = to_numpy_f64(atoms.get_masses()).reshape(-1, 1)
        v -= (mw * v).sum(axis=0, keepdims=True) / (mw.sum() + 1e-20)
    r = X - X.mean(axis=0)
    for k in range(3):
        rot = np.cross(r, np.eye(3)[k])
        v -= ((v * rot).sum() / ((rot * rot).sum() + 1e-20)) * rot
    return v.reshape(-1)


class Dimer(JobABC):
    def __init__(self, output: str, atoms_init: Atoms, paras: Optional[dict] = None,
                 hvp_fn: Optional[Callable[[Atoms, np.ndarray], np.ndarray]] = None):
        super().__init__(output)
        self.atoms = atoms_init
        if self.atoms.calc is None:
            raise ValueError("atoms_init must have a working calculator set (atoms.calc).")
        self.params = self._init_params(DimerParams, paras, ("dimer", "DIMER", "ts"))
        self.hvp_fn = hvp_fn if self.params.use_hvp else None
        self.M = _get_metric(self.atoms, self.params.use_mass_weight)
        self.n = self._init_direction()
        self.alpha = float(self.params.step0)

    def _init_direction(self) -> np.ndarray:
        D, p = 3 * len(self.atoms), self.params
        if p.n_init.lower() == "given" and p.n_given is not None:
            n = vec1d(p.n_given, D)
        elif p.n_init.lower() == "force":
            n = -vec1d(self.atoms.get_forces(), D)
        else:
            n = np.random.default_rng().normal(size=D)
        if p.remove_rigid:
            n = _remove_rigid_body_components(n, self.atoms, M=self.M)
        return _normalize(n, M=self.M)

    def atoms_to_xyz_block(self, atoms: Atoms) -> str:
        return "\n".join(f"{i:<4d}{s:>2s}{x:18.4f}{y:18.4f}{z:18.4f}" for i, (s, (x, y, z)) in enumerate(zip(atoms.get_chemical_symbols(), atoms.get_positions()))) + "\n"

    def _get_hvp(self, n):
        from maple.function.calculator._batch import hvp_single
        Hn, forces, energy = hvp_single(self.atoms.calc, self.atoms, n, self.params.delta, self.params.batch_size)
        dev = getattr(self.atoms.calc, "device", "cpu")
        return tuple(torch.as_tensor(v, dtype=torch.float64, device=dev).reshape(-1) for v in (Hn, forces, energy))

    def run(self):
        p = self.params
        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if self.atoms.info.get("pdb_template") else ".xyz"
        traj_file, ts_file = base + "_dimer_traj" + ext, base + "_dimer_ts" + ext
        n, alpha = self.n.copy(), float(self.alpha)

        _, forces_t, energy_t = self._get_hvp(n)
        f0_norms = np.linalg.norm(forces_t.detach().cpu().numpy().reshape(-1, 3), axis=1)
        E0 = float(energy_t.detach().cpu().item())
        log_info([
            "\n---------------------------------------------------------------\n",
            "                       DIMER INITIAL STATE\n",
            "---------------------------------------------------------------\n",
            f"Energy (initial)                        ....  {E0: .8f} Eh\n",
            f"RMS(|F|)                                ....  {float(np.sqrt(np.mean(f0_norms ** 2))): .6f} Eh/Angstrom\n",
            f"MAX(|F|)                                ....  {float(np.max(f0_norms)): .6f} Eh/Angstrom\n",
            "\nINITIAL COORDINATES (ANGSTROEM):\n", self.atoms_to_xyz_block(self.atoms),
            "\n----------------------------------------------------------------------\n",
            "                           Dimer Iterations                           \n",
            "----------------------------------------------------------------------\n",
        ], self.output)

        for k, d in (("f_max_th", p.f_max_th), ("f_rms_th", p.f_rms_th), ("dp_max_th", 1.8e-3), ("dp_rms_th", 1.2e-3)):
            if not hasattr(self.atoms, k):
                setattr(self.atoms, k, d)

        def rotate_min_kappa(n_vec: np.ndarray):
            n_curr, max_fr, rms_fr = n_vec.copy(), np.inf, np.inf
            for _ in range(p.rot_max_iter):
                Hn_t, _, _ = self._get_hvp(n_curr)
                n_th = torch.tensor(n_curr, device=Hn_t.device, dtype=Hn_t.dtype)
                F_rot = Hn_t - torch.dot(Hn_t, n_th) * n_th
                max_fr = float(torch.max(torch.abs(F_rot)).detach().cpu().item())
                rms_fr = float(torch.sqrt(torch.mean(F_rot * F_rot)).detach().cpu().item())
                if max_fr <= p.rot_f_max_th and rms_fr <= p.rot_f_rms_th:
                    break
                n_next = (n_th - p.rot_alpha * F_rot).detach().cpu().numpy()
                if p.remove_rigid:
                    n_next = _remove_rigid_body_components(n_next, self.atoms, M=self.M)
                n_curr = _normalize(n_next, M=self.M)
            return n_curr, max_fr, rms_fr

        converged, it = False, 0
        for it in range(1, p.max_iter + 1):
            n, max_frot, rms_frot = rotate_min_kappa(n)
            Hn_t, forces_t, energy_t = self._get_hvp(n)
            forces_np, E = forces_t.detach().cpu().numpy(), float(energy_t.detach().cpu().item())
            n_th = torch.tensor(n, device=Hn_t.device, dtype=Hn_t.dtype)
            kappa = float(torch.dot(n_th, Hn_t).detach().cpu().item())
            Fpar_t = torch.dot(forces_t, n_th) * n_th
            Fperp_t = forces_t - Fpar_t
            mode_flip = kappa < p.kappa_to_flip
            Ftrans_t = (Fperp_t - Fpar_t) if mode_flip else Fperp_t

            step_vec = (alpha * Ftrans_t).detach().cpu().numpy()
            step_inf = float(np.max(np.abs(step_vec)))
            max_allow = min(p.trust_radius, p.step_max)
            on_bnd = step_inf > max_allow
            if on_bnd:
                step_vec *= max_allow / (step_inf + 1e-20)
            trial = self.atoms.copy()
            trial.set_positions(self.atoms.get_positions() + step_vec.reshape(-1, 3))
            new_pos = trial.positions
            step_vec = (new_pos - self.atoms.positions).reshape(-1)
            alpha = max(0.5 * alpha, 0.1 * p.step0) if on_bnd else min(1.2 * alpha, p.step_max)

            dp_n = np.linalg.norm(step_vec.reshape(-1, 3), axis=1)
            f_n = np.linalg.norm(forces_np.reshape(-1, 3), axis=1)
            max_dp, rms_dp = float(np.max(dp_n)), float(np.sqrt(np.mean(dp_n ** 2)))
            max_f, rms_f = float(np.max(f_n)), float(np.sqrt(np.mean(f_n ** 2)))
            self.atoms.max_f, self.atoms.rms_f, self.atoms.max_dp, self.atoms.rms_dp = max_f, rms_f, max_dp, rms_dp

            log_info([
                "\n----------------------------------------------------------------------\n",
                f"                             Iteration: {it:<3d}                              \n\n",
                "                             Coordinates                               \n",
                "----------------------------------------------------------------------\n",
                self.atoms_to_xyz_block(self.atoms), "\n",
                f"Energy:                  {E: .6f} Convergence criteria  Is converged \n",
                f"Maximum Force:         {max_f:>12.6f} {self.atoms.f_max_th:>12.6f}                {'Yes' if max_f <= self.atoms.f_max_th else 'No'}\n",
                f"RMS Force:             {rms_f:>12.6f} {self.atoms.f_rms_th:>12.6f}                {'Yes' if rms_f <= self.atoms.f_rms_th else 'No'}\n",
                f"Maximum Displacement:  {max_dp:>12.6f} {self.atoms.dp_max_th:>12.6f}                {'Yes' if max_dp <= self.atoms.dp_max_th else 'No'}\n",
                f"RMS Displacement:      {rms_dp:>12.6f} {self.atoms.dp_rms_th:>12.6f}                {'Yes' if rms_dp <= self.atoms.dp_rms_th else 'No'}\n",
                f"\nTrust radius (MW): {max_allow: .6f}  Step norm (MW): {step_inf: .6f}  On boundary: {on_bnd}\n",
                f"Curvature (kappa):      {kappa:>12.6f} Eh/Å²\n",
                f"Max Rotational Force:   {max_frot:>12.6f} Eh/Angstrom\n",
                f"RMS Rotational Force:   {rms_frot:>12.6f} Eh/Angstrom\n",
                f"Mode Flip:              {'Yes' if mode_flip else 'No'}\n\n",
            ], self.output)
            if p.save_traj:
                write_all_images_xyz(traj_file, self.atoms, energy=E, iteration=it, forces=forces_np.reshape(-1, 3))
            self.atoms.set_positions(new_pos)
            if max_f <= self.atoms.f_max_th and rms_f <= self.atoms.f_rms_th and max_dp <= self.atoms.dp_max_th and rms_dp <= self.atoms.dp_rms_th:
                converged = True
                log_info([f"\nDimer optimization converged at iteration {it}.\n"], self.output)
                break

        _, F_fin_t, E_fin_t = self._get_hvp(n)
        E_final, F_final = float(E_fin_t.detach().cpu().item()), to_numpy_f64(F_fin_t).reshape(-1, 3)
        self.results = {"atoms": self.atoms, "energy": E_final, "forces": F_final, "iterations": it, "converged": converged}
        write_xyz(ts_file, [self.atoms], energies=[E_final], forces=[F_final])
        if p.save_traj:
            write_all_images_xyz(traj_file, self.atoms, energy=E_final, iteration=it + 1, forces=F_final)
        log_info([
            "\n---------------------------------------------------------------\n",
            "                 INFORMATION ABOUT SADDLE POINT                \n",
            "---------------------------------------------------------------\n",
            f"Energy (final)                           ....  {E_final: .8f} Eh\n",
            "\n-----------------------------------------\n  SADDLE GUESS (ANGSTROEM)\n-----------------------------------------\n",
            self.atoms_to_xyz_block(self.atoms),
            f"\nWrote Dimer trajectory to: {traj_file}\n", f"Wrote TS guess to:         {ts_file}\n",
        ], self.output)
        return self.atoms
