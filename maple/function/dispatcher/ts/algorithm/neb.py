# -*- coding: utf-8 -*-
"""NEB / CI-NEB / NEB-TS implementation with Kabsch alignment, IDPP, dynamic k, and batched E/F."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from ase import Atoms

from maple.function.utility import Molecules
from ...jobABC import JobABC
from ._common import (
    IDPPParams,
    LBFGSDriver,
    _idpp_targets,
    _pair_indices,
    align_path_inplace,
    atoms_to_xyz_block,
    compute_distances,
    determine_insertion_plan,
    eval_images_ef,
    insert_images_by_plan,
    kabsch_align,
    pack_internal,
    rms_force,
    run_idpp_smoothing,
    to_numpy_f64,
    unpack_internal,
    vec1d,
    write_all_images_xyz,
    write_xyz,
)
from .logger import log_info


@dataclass
class NEBParams:
    n_images: int = 10
    k_min: float = 0.03
    k_max: float = 0.3
    use_dynamic_k: bool = True
    k_decay: float = 0.5
    max_iter: int = 500
    lbfgs_m: int = 20
    step0: float = 2e-2
    ifidpp: int = 1
    neb_f_max_th: float = 9.5e-3
    neb_f_rms_th: float = 5e-3
    initial_opt: bool = False
    refine: Optional[str] = None
    cineb_f_max_th: float = 1e-2
    cineb_f_rms_th: float = 1e-2
    cilbfgs_m: int = 20
    cistep0: float = 5e-3


def compute_dynamic_k(energies: List[float], k_min: float, k_max: float, k_decay: float = 0.5) -> List[float]:
    """Compute ORCA-style energy-weighted dynamic spring constants relative to min(E_0, E_-1)."""
    n_img = len(energies)
    k_springs = [k_max] * n_img
    if n_img < 3:
        return k_springs
    e_ref = min(energies[0], energies[-1])
    delta_E = [max(energies[i] - e_ref, 0.0) for i in range(1, n_img - 1)]
    delta_E_max = max(delta_E) if delta_E else 0.0
    if delta_E_max < 1e-10:
        return k_springs
    for idx, dE in enumerate(delta_E):
        k_springs[idx + 1] = float(k_max - (k_max - k_min) * np.exp(-k_decay * (dE / delta_E_max)))
    return k_springs


def _normalize_tangent(t: np.ndarray, dp: np.ndarray, dm: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(t))
    if norm < 1e-16:
        t = dp + dm
        norm = float(np.linalg.norm(t))
        if norm < 1e-16:
            unit = np.zeros_like(t)
            unit[0] = 1.0
            return unit
    return t / norm


def improved_tangent(Rm1, R, Rp1, Em1, E, Ep1) -> np.ndarray:
    """Energy-weighted Henkelman-Jonsson improved tangent (normalized 3N vector)."""
    dm = vec1d(R - Rm1)
    dp = vec1d(Rp1 - R)
    if Ep1 > E and E > Em1:
        t = dp
    elif Ep1 < E and E < Em1:
        t = dm
    else:
        t = max(Ep1 - E, 0.0) * dp + max(Em1 - E, 0.0) * dm
    return _normalize_tangent(t, dp, dm)


def cineb_tangent(Rm1, R, Rp1, Em1, E, Ep1) -> np.ndarray:
    """Upwinding Henkelman-Jonsson tangent for CINEB (normalized 3N vector)."""
    dm = vec1d(R - Rm1)
    dp = vec1d(Rp1 - R)
    if Ep1 > E and E > Em1:
        t = dp
    elif Ep1 < E and E < Em1:
        t = dm
    else:
        dE_p, dE_m = abs(Ep1 - E), abs(Em1 - E)
        dmax, dmin = max(dE_p, dE_m), min(dE_p, dE_m)
        t = (dmax * dp + dmin * dm) if Ep1 >= Em1 else (dmin * dp + dmax * dm)
    return _normalize_tangent(t, dp, dm)


def neb_forces(
    images: List[Atoms],
    energies: List[float],
    k_spring: float = None,
    k_springs: List[float] = None,
    use_dynamic_k: bool = False,
    k_min: float = 0.03,
    k_max: float = 0.3,
    k_decay: float = 0.5,
    raw_forces: Optional[List[Optional[np.ndarray]]] = None,
) -> Tuple[List[np.ndarray], float, int]:
    """Compute NEB projected forces F_NEB = F_true_perp + F_spring_par for internal images."""
    n_img = len(images)
    forces_proj: List[Optional[np.ndarray]] = [None] * n_img
    max_fp = 0.0
    if raw_forces is None:
        raw_forces = [None] + [to_numpy_f64(images[i].get_forces()) for i in range(1, n_img - 1)] + [None]
    coords = [to_numpy_f64(at.get_positions()) for at in images]
    Es = [float(e) for e in energies]
    inner_indices = list(range(1, n_img - 1))
    hei_idx = max(inner_indices, key=lambda i: Es[i])

    if k_springs is None:
        if use_dynamic_k:
            k_springs = compute_dynamic_k(Es, k_min, k_max, k_decay)
        else:
            k_springs = [k_spring if k_spring is not None else k_max] * n_img

    for i in inner_indices:
        Rm1, R, Rp1 = coords[i - 1], coords[i], coords[i + 1]
        tau = improved_tangent(Rm1, R, Rp1, Es[i - 1], Es[i], Es[i + 1])
        F_true = vec1d(raw_forces[i])
        F_true_perp = (F_true - float(np.dot(F_true, tau)) * tau).reshape(-1, 3)
        F_spring_par = k_springs[i] * (float(np.linalg.norm(Rp1 - R)) - float(np.linalg.norm(R - Rm1))) * tau.reshape(-1, 3)
        Fp = F_true_perp + F_spring_par
        forces_proj[i] = Fp
        max_fp = max(max_fp, float(np.abs(Fp).max()))

    forces_proj[0] = np.zeros_like(coords[0])
    forces_proj[-1] = np.zeros_like(coords[-1])
    return forces_proj, max_fp, hei_idx


class NEB(JobABC):
    def __init__(self, output: str, atoms_or_molecules, paras: Optional[dict] = None):
        super().__init__(output)
        if not isinstance(atoms_or_molecules, Molecules):
            raise ValueError("Please provide Molecules object containing all images")
        self.input_images = atoms_or_molecules.multiatoms
        self.atoms_R = None
        self.atoms_P = None
        self.params = self._init_params(NEBParams, paras, ("neb", "NEB", "ts"))
        if self.params.n_images < 1:
            raise ValueError("n_images must be >= 1")
        self.params.n_images = int(self.params.n_images) + 2

    def optimize_endpoints(self, atoms_R: Atoms, atoms_P: Atoms, f_max_th=1.0e-3, f_rms_th=5.0e-4, max_iter=200):
        def _opt(atoms: Atoms) -> Atoms:
            driver = LBFGSDriver(m=self.params.lbfgs_m, curvature=70.0, maxstep=self.params.step0)
            x = to_numpy_f64(atoms.get_positions()).reshape(-1)
            g = -to_numpy_f64(atoms.get_forces()).reshape(-1)
            for _ in range(max_iter):
                if driver.should_stop(g, f_max_th, f_rms_th):
                    break
                x_new = x + driver.step_limit(driver.two_loop(g))
                atoms.set_positions(x_new.reshape(-1, 3))
                g_new = -to_numpy_f64(atoms.get_forces()).reshape(-1)
                driver.update(x_new - x, g_new - g)
                x, g = x_new, g_new
            return atoms

        log_info(["\nInitial endpoint optimization started...\n"], self.output)
        atoms_R, atoms_P = _opt(atoms_R), _opt(atoms_P)
        log_info(["Initial endpoint optimization completed.\n"], self.output)
        base, _ = os.path.splitext(self.output)
        for label, suffix, at in (("reactant", "_reactant_min.xyz", atoms_R), ("product", "_product_min.xyz", atoms_P)):
            path = base + suffix
            write_xyz(path, [at], energies=[at.get_potential_energy(force_consistent=True)])
            log_info([f"Optimized {label} written to: {path}\n"], self.output)
        return atoms_R, atoms_P

    atoms_to_xyz = staticmethod(atoms_to_xyz_block)
    _pack_internal = staticmethod(pack_internal)
    _unpack_internal = staticmethod(unpack_internal)
    _compute_distances = staticmethod(compute_distances)
    _determine_insertion_plan = staticmethod(determine_insertion_plan)
    _insert_images_by_plan = staticmethod(insert_images_by_plan)
    _run_idpp_smoothing = staticmethod(run_idpp_smoothing)

    def _align_path(self, images: List[Atoms], ref_mode: str = "reactant"):
        return align_path_inplace(images, mode="centroid" if ref_mode == "centroid" else "first")

    def get_energies(self, imgs):
        return [float(at.get_potential_energy(force_consistent=True)) for at in imgs]

    def cineb_forces(
        self,
        images: List[Atoms],
        energies: List[float],
        k_spring: float,
        raw_forces: Optional[List[Optional[np.ndarray]]] = None,
    ) -> Tuple[List[np.ndarray], float, int]:
        n_img = len(images)
        forces_proj: List[Optional[np.ndarray]] = [None] * n_img
        max_fp = 0.0
        if raw_forces is None:
            raw_forces = [to_numpy_f64(at.get_forces()) for at in images]
        coords = [to_numpy_f64(at.get_positions()) for at in images]
        Es = [float(e) for e in energies]
        inner_indices = list(range(1, n_img - 1))
        fixed_hei = getattr(self, "_cineb_fixed_hei", None)
        hei_idx = fixed_hei if (fixed_hei in inner_indices) else max(inner_indices, key=lambda i: Es[i])

        for i in inner_indices:
            Rm1, R, Rp1 = coords[i - 1], coords[i], coords[i + 1]
            tau = improved_tangent(Rm1, R, Rp1, Es[i - 1], Es[i], Es[i + 1])
            F_true = vec1d(raw_forces[i])
            if i == hei_idx:
                tau_ci = tau / np.linalg.norm(tau)
                forces_proj[i] = (F_true - 2.0 * np.dot(F_true, tau_ci) * tau_ci).reshape(-1, 3)
                continue
            F_true_perp = (F_true - np.dot(F_true, tau) * tau).reshape(-1, 3)
            F_spring_par = k_spring * (float(np.linalg.norm(Rp1 - R)) - float(np.linalg.norm(R - Rm1))) * tau.reshape(-1, 3)
            Fp = F_true_perp + F_spring_par
            forces_proj[i] = Fp
            max_fp = max(max_fp, float(np.abs(Fp).max()))

        forces_proj[0] = np.zeros_like(coords[0])
        forces_proj[-1] = np.zeros_like(coords[-1])
        return forces_proj, max_fp, hei_idx

    def restart_run(self, images: List[Atoms], energies: Optional[List[float]] = None):
        """Continue from a converged NEB path with CINEB and optional PRFO (nebts) refinement."""
        e0 = float(images[0].get_potential_energy(force_consistent=True)) if energies is None else float(energies[0])
        e1 = float(images[-1].get_potential_energy(force_consistent=True)) if energies is None else float(energies[-1])
        self._cineb_fixed_hei = None

        traj_file = os.path.splitext(self.output)[0] + "_cineb_traj.xyz"
        driver = LBFGSDriver(m=self.params.lbfgs_m, curvature=70.0, maxstep=self.params.cistep0)
        driver.fmax_reg, driver.frms_reg = self.params.neb_f_max_th, self.params.neb_f_rms_th
        driver.fmax_ci, driver.frms_ci = self.params.cineb_f_max_th, self.params.cineb_f_rms_th
        last_eval: dict = {}

        def eval_grad(x_flat: np.ndarray) -> np.ndarray:
            unpack_internal(x_flat, images)
            Es_loc, raw_f = eval_images_ef(images, endpoint_e0=e0, endpoint_e1=e1)
            Fp_loc, maxfp_loc, hei_loc = self.cineb_forces(images, Es_loc, self.params.k_max, raw_forces=raw_f)
            last_eval.update(Es=Es_loc, raw_f=raw_f, Fp_list=Fp_loc, maxfp=maxfp_loc, hei=hei_loc)
            grads = [(-Fp_loc[i]).reshape(-1) for i in range(1, len(images) - 1)]
            return np.concatenate(grads) if grads else np.zeros_like(x_flat)

        x = pack_internal(images)
        g = eval_grad(x)
        Es, raw_f, Fp_list, maxfp, hei = (
            last_eval["Es"], last_eval["raw_f"], last_eval["Fp_list"], last_eval["maxfp"], last_eval["hei"]
        )
        self._cineb_fixed_hei = hei
        F_CI_vec = raw_f[hei]
        maxF_CI = float(np.max(np.linalg.norm(F_CI_vec, axis=1)))
        rmsF_CI = float(np.sqrt(np.mean(np.linalg.norm(F_CI_vec, axis=1) ** 2)))

        log_info([
            "\nStarting CINEB refinement:\n",
            "Optim.  Iteration  CI   E(CI)-E(0)   max(|Fp|)   RMS(Fp)   max(|FCI|)   RMS(|FCI|)\n",
            f"Convergence thresholds regular: {self.params.neb_f_max_th: .6f}/{self.params.neb_f_rms_th: .6f},  "
            f"CI: {self.params.cineb_f_max_th: .6f}/{self.params.cineb_f_rms_th: .6f}\n",
        ], self.output)

        iteration = 0
        while iteration < self.params.max_iter:
            reg = [Fp_list[i].reshape(-1) for i in range(1, len(images) - 1) if i != hei]
            Fp_all = np.concatenate(reg) if reg else np.zeros(0, dtype=np.float64)
            if driver.ci_should_stop(Fp_all, F_CI_vec.reshape(-1)):
                log_info([f"\nCINEB converged after {iteration} iterations.\n"], self.output)
                break
            x_new = x + driver.step_limit(driver.two_loop(g))
            g_new = eval_grad(x_new)
            driver.update(x_new - x, g_new - g)
            x, g = x_new, g_new
            Es, raw_f, Fp_list, maxfp = last_eval["Es"], last_eval["raw_f"], last_eval["Fp_list"], last_eval["maxfp"]
            F_CI_vec = raw_f[hei]
            maxF_CI = float(np.max(np.linalg.norm(F_CI_vec, axis=1)))
            rmsF_CI = float(np.sqrt(np.mean(np.linalg.norm(F_CI_vec, axis=1) ** 2)))
            write_all_images_xyz(traj_file, images, energies=Es, iteration=iteration)
            log_info([
                f"   LBFGS {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} "
                f"{maxfp:>11.6f} {rms_force(Fp_list):>10.6f} {maxF_CI:>10.6f} {rmsF_CI:>10.6f}\n"
            ], self.output)
            iteration += 1
        else:
            log_info(["\nCINEB refinement reached maximum iterations.\n"], self.output)

        self._cineb_fixed_hei = None
        base, _ = os.path.splitext(self.output)
        write_xyz(base + "_cineb_mep.xyz", images, energies=Es)
        write_xyz(base + "_cineb_hei.xyz", [images[hei]], energies=[Es[hei]])
        log_info([
            "\n---------------------------------------------------------------\n",
            "               INFORMATION ABOUT SADDLE POINT     \n",
            "---------------------------------------------------------------\n",
            f"Climbing image                            ....  {hei}\n",
            f"Energy                                    ....  {Es[hei]: .8f} Eh\n",
            f"Max. abs. force                           ....  {maxF_CI: .4e} Eh/Angstrom\n",
            "\n-----------------------------------------\n",
            "  SADDLE POINT (ANGSTROEM)\n",
            "-----------------------------------------\n",
            atoms_to_xyz_block(images[hei]),
        ], self.output)

        if self.params.refine == "nebts":
            from .PRFO import PRFO
            ts_guess = images[hei].copy()
            ts_guess.calc = self.atoms_R.calc
            for attr in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
                if hasattr(images[0], attr):
                    setattr(ts_guess, attr, getattr(images[0], attr))
            ts_opt = PRFO(output=self.output, atoms=ts_guess).run()
            E_TS = ts_opt.get_potential_energy(force_consistent=True)
            images.insert(hei + 1, ts_opt)
            Es.insert(hei + 1, E_TS)
            nebts_mep, nebts_ts = base + "_nebts_mep.xyz", base + "_nebts_ts.xyz"
            write_xyz(nebts_mep, images, energies=Es)
            write_xyz(nebts_ts, [ts_opt], energies=[E_TS])
            log_info([
                "\n---------------------------------------------------------------\n",
                "                      PATH SUMMARY FOR NEB-TS             \n",
                "---------------------------------------------------------------\n",
                "All forces in Eh/Angstrom. Global forces for TS.\n\n",
                "Image     E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)\n",
            ], self.output)
            for i, E in enumerate(Es):
                fnorm = np.linalg.norm(images[i].get_forces(), axis=1)
                label = " TS" if i == hei + 1 else f"{i:3d}"
                marker = " <= TS" if i == hei + 1 else (" <= CI" if i == hei else "")
                log_info([
                    f"{label:>4s} {E:12.5f} {(E - Es[0]) * 627.509:11.2f} "
                    f"{np.max(fnorm):11.5f} {np.sqrt(np.mean(fnorm ** 2)):10.5f}{marker}\n"
                ], self.output)
            log_info([
                "\n-----------------------------------------\n",
                "  REFINED TS STRUCTURE (ANGSTROEM)\n",
                "-----------------------------------------\n",
                atoms_to_xyz_block(ts_opt),
                f"\nWrote NEB-TS MEP to: {nebts_mep}\n",
                f"Wrote TS structure to: {nebts_ts}\n",
            ], self.output)

    def run(self):
        n_input, n_required = len(self.input_images), self.params.n_images
        log_info([
            f"\n{'='*70}\nNEB Initialization\n{'='*70}\n",
            f"Input images:    {n_input}\n",
            f"Required images: {n_required} (including endpoints)\n",
        ], self.output)
        if n_input < 2:
            raise ValueError(f"Need at least 2 images (reactant + product), got {n_input}")
        if n_input > n_required:
            raise ValueError(
                f"Too many input images: got {n_input}, but n_images={n_required - 2} "
                f"requires exactly {n_required} images (including endpoints)."
            )

        self.atoms_R, self.atoms_P = self.input_images[0], self.input_images[-1]
        log_info(["\nAligning input images to reactant reference...\n"], self.output)
        R_ref = to_numpy_f64(self.atoms_R.get_positions())
        P_aligned, rmsd_p, _, _ = kabsch_align(R_ref, to_numpy_f64(self.atoms_P.get_positions()))
        self.atoms_P.set_positions(P_aligned)
        self.input_images[-1] = self.atoms_P
        log_info([f"Product aligned to reactant. RMSD: {rmsd_p:.6f} Angstrom\n"], self.output)
        for i in range(1, n_input - 1):
            Qa, rmsd_i, _, _ = kabsch_align(R_ref, to_numpy_f64(self.input_images[i].get_positions()))
            self.input_images[i].set_positions(Qa)
            log_info([f"  Image {i} aligned. RMSD: {rmsd_i:.6f} Angstrom\n"], self.output)

        if n_input == n_required:
            images = self.input_images
        else:
            distances = compute_distances(self.input_images)
            plan = determine_insertion_plan(distances, n_required - n_input)
            images = insert_images_by_plan(self.input_images, plan)
            if self.params.ifidpp == 1:
                images = run_idpp_smoothing(images)

        self._align_path(images, ref_mode="reactant")
        if self.params.initial_opt:
            self.atoms_R, self.atoms_P = self.optimize_endpoints(
                images[0], images[-1],
                f_max_th=self.params.neb_f_max_th, f_rms_th=self.params.neb_f_rms_th, max_iter=self.params.max_iter,
            )
            images[0], images[-1] = self.atoms_R, self.atoms_P

        def _fstats(at: Atoms):
            fn = np.linalg.norm(at.get_forces(), axis=1)
            return float(np.max(fn)), float(np.sqrt(np.mean(fn ** 2)))

        E_R = float(images[0].get_potential_energy(force_consistent=True))
        E_P = float(images[-1].get_potential_energy(force_consistent=True))
        maxF_R, rmsF_R = _fstats(images[0])
        maxF_P, rmsF_P = _fstats(images[-1])
        log_info([
            "\nProperties of fixed NEB end points:\n",
            f"               Reactant:\n                         E               ....   {E_R: .6f} Eh\n",
            f"                         RMS(F)          ....   {rmsF_R: .6f} Eh/Angstrom\n",
            f"                         MAX(|F|)        ....   {maxF_R: .6f} Eh/Angstrom\n",
            f"               Product:\n                         E               ....   {E_P: .6f} Eh\n",
            f"                         RMS(F)          ....   {rmsF_P: .6f} Eh/Angstrom\n",
            f"                         MAX(|F|)        ....   {maxF_P: .6f} Eh/Angstrom\n",
            "\nReactant XYZ (Angstrom):\n", atoms_to_xyz_block(images[0]),
            "\nProduct XYZ (Angstrom):\n", atoms_to_xyz_block(images[-1]), "\n",
        ], self.output)
        self._align_path(images, ref_mode="reactant")
        for img in images:
            if img.calc is None:
                img.calc = self.atoms_R.calc

        traj_file = os.path.splitext(self.output)[0] + "_image_traj.xyz"
        driver = LBFGSDriver(m=self.params.lbfgs_m, curvature=70.0, maxstep=self.params.step0)
        self._k_springs_history = []
        last_eval: dict = {}

        def eval_grad(x_flat: np.ndarray) -> np.ndarray:
            unpack_internal(x_flat, images)
            Es_loc, raw_f = eval_images_ef(images, endpoint_e0=E_R, endpoint_e1=E_P)
            ks = (
                compute_dynamic_k(Es_loc, self.params.k_min, self.params.k_max, self.params.k_decay)
                if self.params.use_dynamic_k
                else [self.params.k_max] * len(images)
            )
            Fp_loc, maxfp_loc, hei_loc = neb_forces(images, Es_loc, k_springs=ks, raw_forces=raw_f)
            last_eval.update(Es=Es_loc, Fp_list=Fp_loc, maxfp=maxfp_loc, hei=hei_loc, k_springs=ks)
            grads = [(-Fp_loc[i]).reshape(-1) for i in range(1, len(images) - 1)]
            return np.concatenate(grads) if grads else np.zeros_like(x_flat)

        x = pack_internal(images)
        g = eval_grad(x)
        iteration = 0
        Es, k_springs = last_eval["Es"], last_eval["k_springs"]
        Fp_list, maxfp, hei = last_eval["Fp_list"], last_eval["maxfp"], last_eval["hei"]
        if self.params.use_dynamic_k:
            self._k_springs_history.append(k_springs.copy())
        k_suffix = f"   {k_springs[hei]:.4f}" if self.params.use_dynamic_k else ""
        log_info([
            (f"\nStarting NEB iterations with ORCA-style dynamic spring constants:\n"
             f"k_min = {self.params.k_min:.4f}, k_max = {self.params.k_max:.4f}, k_decay = {self.params.k_decay:.4f}\n"
             f"Optim.  Iteration  HEI  E(HEI)-E(0)  max(|Fp|)   RMS(Fp)   k(HEI)\n"
             if self.params.use_dynamic_k
             else f"\nStarting NEB iterations with fixed spring constant:\nk_spring = {self.params.k_max:.4f}\n"
                  f"Optim.  Iteration  HEI  E(HEI)-E(0)  max(|Fp|)   RMS(Fp)\n"),
            f"Convergence thresholds         {self.params.neb_f_max_th: .6f}   {self.params.neb_f_rms_th: .6f}\n",
            f"Initial {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} {maxfp:>11.6f} {rms_force(Fp_list):>10.6f}{k_suffix}\n",
        ], self.output)
        write_all_images_xyz(traj_file, images, energies=Es, iteration=iteration)

        while iteration < self.params.max_iter and not driver.should_stop(g, self.params.neb_f_max_th, self.params.neb_f_rms_th):
            iteration += 1
            x_new = x + driver.step_limit(driver.two_loop(g))
            g_new = eval_grad(x_new)
            driver.update(x_new - x, g_new - g)
            x, g = x_new, g_new
            Es, k_springs = last_eval["Es"], last_eval["k_springs"]
            Fp_list, maxfp, hei = last_eval["Fp_list"], last_eval["maxfp"], last_eval["hei"]
            if self.params.use_dynamic_k:
                self._k_springs_history.append(k_springs.copy())
            write_all_images_xyz(traj_file, images, energies=Es, iteration=iteration)
            k_suffix = f"   {k_springs[hei]:.4f}" if self.params.use_dynamic_k else ""
            log_info([
                f"   LBFGS {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} "
                f"{maxfp:>11.6f} {rms_force(Fp_list):>10.6f}{k_suffix}\n"
            ], self.output)

        if iteration == 0:
            log_info(["\nNEB already converged at initial geometry (iteration 0).\n"], self.output)
        elif iteration == self.params.max_iter:
            log_info(["\nNEB optimization reached maximum iterations.\n"], self.output)
        else:
            log_info([f"\nNEB optimization converged after {iteration} iterations.\n"], self.output)

        base, _ = os.path.splitext(self.output)
        mep_path, hip_path = base + "_mep.xyz", base + "_hei.xyz"
        write_xyz(mep_path, images, energies=Es)
        write_xyz(hip_path, [images[hei]], energies=[Es[hei]])

        distances = compute_distances(images)
        summary = [
            "\n---------------------------------------------------------------\n",
            "                         PATH SUMMARY              \n",
            "---------------------------------------------------------------\n",
            "All forces in Eh/Angstrom.\n\n",
            "Image Dist.(Ang.)    E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)\n",
        ]
        for i, (E, Fp) in enumerate(zip(Es, Fp_list)):
            fn = np.linalg.norm(Fp, axis=1)
            marker = " <= HEI" if i == hei else ""
            summary.append(
                f"{i:3d} {(0.0 if i == 0 else distances[i - 1]):9.3f} {E:13.5f} "
                f"{(E - Es[0]) * 627.509:11.2f} {np.max(fn):11.5f} {np.sqrt(np.mean(fn ** 2)):10.5f}{marker}\n"
            )
        summary.append("\nStraight line distance between images along the path:\n")
        for i, d in enumerate(distances):
            summary.append(f"        D({i:2d}-{i+1:2d}) = {d:7.4f} Ang.\n")
        summary += [
            "\n---------------------------------------------------------------\n",
            "           INFORMATION ABOUT HIGHEST ENERGY IMAGE\n",
            "---------------------------------------------------------------\n",
            f"Highest energy image                      ....  {hei}\n",
            f"Energy                                    ....  {Es[hei]: .8f} Eh\n",
            f"Max. abs. force                           ....  {np.max(np.linalg.norm(Fp_list[hei], axis=1)): .4e} Eh/Angstrom\n",
            "\n-----------------------------------------\n  HIGHEST ENERGY IMAGE (ANGSTROEM)\n-----------------------------------------\n",
            atoms_to_xyz_block(images[hei]),
            f"\nWrote MEP to: {mep_path}\nWrote HEI to: {hip_path}\nWrote trajectory to: {traj_file}\n",
        ]
        log_info(summary, self.output)

        if self.params.refine in ("cineb", "nebts"):
            if iteration == self.params.max_iter:
                log_info(["\nNEB did not converge. Skipping CINEB refinement.\n"], self.output)
            else:
                self.restart_run(images, energies=Es)
