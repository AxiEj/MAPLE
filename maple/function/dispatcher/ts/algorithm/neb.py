# -*- coding: utf-8 -*-
"""NEB / CI-NEB / NEB-TS with Kabsch alignment, IDPP smoothing, and dynamic spring constants."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple

import numpy as np
from ase import Atoms

from maple.function.calculator._batch import energy_forces_images
from maple.function.utility import Molecules
from ..._shared import (
    LBFGSDriver,
    atoms_to_xyz,
    kabsch_align,
    log_info,
    to_numpy_f64,
    vec1d,
    write_all_images_xyz,
    write_xyz,
)
from ...jobABC import JobABC


@dataclass
class IDPPParams:
    max_steps: int = 300
    step_size: float = 0.01
    r_cut: float = 12.0
    eps: float = 1e-8
    w_power: float = 2.0


def _pair_indices(n_atoms: int) -> np.ndarray:
    if n_atoms < 2:
        return np.empty((0, 2), dtype=np.int32)
    i, j = np.triu_indices(n_atoms, k=1)
    return np.column_stack((i, j)).astype(np.int32)


def _idpp_targets(P0: np.ndarray, P1: np.ndarray, n_inner: int) -> List[np.ndarray]:
    pairs = _pair_indices(P0.shape[0])
    inv0 = 1.0 / np.maximum(np.linalg.norm(P0[pairs[:, 0]] - P0[pairs[:, 1]], axis=1), 1e-8)
    inv1 = 1.0 / np.maximum(np.linalg.norm(P1[pairs[:, 0]] - P1[pairs[:, 1]], axis=1), 1e-8)
    return [(1.0 - k / (n_inner + 1)) * inv0 + (k / (n_inner + 1)) * inv1 for k in range(1, n_inner + 1)]


def _compute_image_distances(images: List[Atoms]) -> List[float]:
    return [float(np.linalg.norm(to_numpy_f64(images[i + 1].get_positions()) - to_numpy_f64(images[i].get_positions())))
            for i in range(len(images) - 1)]


def _determine_insertion_plan(distances: List[float], n_to_insert: int) -> List[Tuple[int, int]]:
    counts = [0] * len(distances)
    for _ in range(n_to_insert):
        idx = max(range(len(distances)), key=lambda i: distances[i] / (counts[i] + 1))
        counts[idx] += 1
    return [(i, c) for i, c in enumerate(counts) if c > 0]


def _insert_images_by_plan(images: List[Atoms], plan: List[Tuple[int, int]]) -> List[Atoms]:
    new_images = list(images)
    for seg_idx, count in sorted(plan, key=lambda x: x[0], reverse=True):
        p1, p2 = to_numpy_f64(new_images[seg_idx].get_positions()), to_numpy_f64(new_images[seg_idx + 1].get_positions())
        inserted = []
        for k in range(1, count + 1):
            lam = k / (count + 1)
            at = new_images[seg_idx].copy()
            at.set_positions((1.0 - lam) * p1 + lam * p2)
            at.calc = new_images[seg_idx].calc
            inserted.append(at)
        for idx, img in enumerate(inserted):
            new_images.insert(seg_idx + 1 + idx, img)
    return new_images


def _idpp_grad_single(Xi: np.ndarray, pairs: np.ndarray, target_inv: np.ndarray) -> np.ndarray:
    Rij = Xi[pairs[:, 0]] - Xi[pairs[:, 1]]
    dij = np.linalg.norm(Rij, axis=1) + 1e-12
    g_pair = (-2.0 * (1.0 / dij - target_inv) / (dij ** 2))[:, None] * (Rij / dij[:, None])
    g_atoms = np.zeros_like(Xi)
    np.add.at(g_atoms, pairs[:, 0], g_pair)
    np.add.at(g_atoms, pairs[:, 1], -g_pair)
    return g_atoms


def run_idpp_smoothing(images: List[Atoms], idpp_params: IDPPParams = IDPPParams(), use_lbfgs: bool = True) -> List[Atoms]:
    n_img, n_inner = len(images), len(images) - 2
    if n_inner <= 0:
        return images
    coords = [to_numpy_f64(img.get_positions()) for img in images]
    n_atoms = coords[0].shape[0]
    pairs = _pair_indices(n_atoms)
    targets = _idpp_targets(coords[0], coords[-1], n_inner)
    x = np.concatenate([coords[i].reshape(-1) for i in range(1, n_img - 1)])

    def compute_grad(xv):
        out = np.empty_like(xv)
        stride = n_atoms * 3
        for k in range(n_inner):
            out[k * stride:(k + 1) * stride] = _idpp_grad_single(xv[k * stride:(k + 1) * stride].reshape(n_atoms, 3), pairs, targets[k]).reshape(-1)
        return out

    if not use_lbfgs:
        for _ in range(100):
            g = compute_grad(x)
            x -= 0.01 * g
            if np.sqrt(np.mean(g * g)) < 1e-6:
                break
    else:
        driver = LBFGSDriver(m=7, curvature=1.0, maxstep=0.1)
        grad = compute_grad(x)
        for _ in range(idpp_params.max_steps):
            step = driver.step_limit(driver.two_loop(grad))
            x_new = x + step
            g_new = compute_grad(x_new)
            s, y = x_new - x, g_new - grad
            if float(np.dot(s, y)) > 1e-12:
                driver.update(s, y)
            x, grad = x_new, g_new
            if np.sqrt(np.mean(grad * grad)) < idpp_params.eps:
                break
    stride = n_atoms * 3
    for k in range(n_inner):
        images[k + 1].set_positions(x[k * stride:(k + 1) * stride].reshape(n_atoms, 3))
    return images


@dataclass
class NEBParams:
    batch_size: Optional[int] = None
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
    n_img = len(energies)
    k_springs = [k_max] * n_img
    if n_img < 3:
        return k_springs
    delta_E = [max(energies[i] - max(energies[i - 1], energies[i + 1]), 0.0) for i in range(1, n_img - 1)]
    delta_max = max(delta_E) if delta_E else 1.0
    if delta_max < 1e-10:
        return k_springs
    for idx, dE in enumerate(delta_E):
        k_springs[idx + 1] = k_max - (k_max - k_min) * np.exp(-k_decay * (dE / delta_max))
    return k_springs


def _normalize_tangent(t: np.ndarray, dp: np.ndarray, dm: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(t)
    if n < 1e-16:
        t = dp + dm
        n = np.linalg.norm(t)
        if n < 1e-16:
            u = np.zeros_like(t); u[0] = 1.0
            return u
    return t / n


def improved_tangent(Rm1, R, Rp1, Em1, E, Ep1):
    dm, dp = vec1d(R - Rm1), vec1d(Rp1 - R)
    if Ep1 > E and E > Em1:
        t = dp
    elif Ep1 < E and E < Em1:
        t = dm
    else:
        t = max(Ep1 - E, 0.0) * dp + max(Em1 - E, 0.0) * dm
    return _normalize_tangent(t, dp, dm)


def cineb_tangent(Rm1, R, Rp1, Em1, E, Ep1):
    dm, dp = vec1d(R - Rm1), vec1d(Rp1 - R)
    if Ep1 > E > Em1:
        t = dp
    elif Ep1 < E < Em1:
        t = dm
    else:
        dE_p, dE_m = abs(Ep1 - E), abs(Em1 - E)
        dmax, dmin = max(dE_p, dE_m), min(dE_p, dE_m)
        t = dmax * dp + dmin * dm if Ep1 >= Em1 else dmin * dp + dmax * dm
    return _normalize_tangent(t, dp, dm)


def neb_forces(images: List[Atoms], energies: List[float], k_spring: float = None, k_springs: List[float] = None,
               use_dynamic_k: bool = False, k_min: float = 0.03, k_max: float = 0.3, k_decay: float = 0.5,
               raw_forces=None) -> Tuple[List[np.ndarray], float, int]:
    n_img = len(images)
    forces_proj = [None] * n_img
    if raw_forces is None:
        _, raw_forces = energy_forces_images(images)
    coords = [to_numpy_f64(at.get_positions()) for at in images]
    Es = [float(e) for e in energies]
    inner = list(range(1, n_img - 1))
    hei_idx = max(inner, key=lambda i: Es[i])
    if k_springs is None:
        k_springs = compute_dynamic_k(Es, k_min, k_max, k_decay) if use_dynamic_k else [k_spring if k_spring is not None else k_max] * n_img

    max_fp = 0.0
    for i in inner:
        Rm1, R, Rp1 = coords[i - 1], coords[i], coords[i + 1]
        tau = improved_tangent(Rm1, R, Rp1, Es[i - 1], Es[i], Es[i + 1])
        F_true = vec1d(raw_forces[i])
        F_perp = (F_true - float(np.dot(F_true, tau)) * tau).reshape(-1, 3)
        F_spr = k_springs[i] * (float(np.linalg.norm(Rp1 - R)) - float(np.linalg.norm(R - Rm1))) * tau.reshape(-1, 3)
        Fp = F_perp + F_spr
        forces_proj[i] = Fp
        max_fp = max(max_fp, float(np.abs(Fp).max()))
    forces_proj[0], forces_proj[-1] = np.zeros_like(coords[0]), np.zeros_like(coords[-1])
    return forces_proj, max_fp, hei_idx


def rms_force(forces_list: List[np.ndarray]) -> float:
    arrs = [F.reshape(-1) for F in forces_list[1:-1]]
    if not arrs:
        return 0.0
    v = np.concatenate(arrs)
    return float(np.sqrt(np.mean(v * v)))


class NEB(JobABC):
    def __init__(self, output: str, atoms_or_molecules, paras: Optional[dict] = None):
        super().__init__(output)
        if not isinstance(atoms_or_molecules, Molecules):
            raise ValueError("Please provide Molecules object containing all images")
        self.input_images = atoms_or_molecules.multiatoms
        self.atoms_R = self.atoms_P = None
        self.params = self._init_params(NEBParams, paras, ("neb", "NEB", "ts"))
        if self.params.n_images < 1:
            raise ValueError("n_images must be >= 1")
        self.params.n_images = int(self.params.n_images) + 2

    def optimize_endpoints(self, atoms_R: Atoms, atoms_P: Atoms, f_max_th=1.0e-3, f_rms_th=5e-4, max_iter=200):
        def _opt(atoms: Atoms):
            drv = LBFGSDriver(m=self.params.lbfgs_m, curvature=70.0, maxstep=self.params.step0)
            x, g = to_numpy_f64(atoms.get_positions()).reshape(-1), -to_numpy_f64(atoms.get_forces()).reshape(-1)
            for _ in range(max_iter):
                if drv.should_stop(g, f_max_th, f_rms_th):
                    break
                x_new = x + drv.step_limit(drv.two_loop(g))
                atoms.set_positions(x_new.reshape(-1, 3))
                g_new = -to_numpy_f64(atoms.get_forces()).reshape(-1)
                drv.update(x_new - x, g_new - g)
                x, g = x_new, g_new
            return atoms

        log_info(["\nInitial endpoint optimization started...\n"], self.output)
        atoms_R, atoms_P = _opt(atoms_R), _opt(atoms_P)
        log_info(["Initial endpoint optimization completed.\n"], self.output)
        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if atoms_R.info.get("pdb_template") else ".xyz"
        r_path, p_path = base + "_reactant_min" + ext, base + "_product_min" + ext
        write_xyz(r_path, [atoms_R], energies=[atoms_R.get_potential_energy(force_consistent=True)])
        write_xyz(p_path, [atoms_P], energies=[atoms_P.get_potential_energy(force_consistent=True)])
        log_info([f"Optimized reactant written to: {r_path}\n", f"Optimized product written to:  {p_path}\n"], self.output)
        return atoms_R, atoms_P

    def atoms_to_xyz(self, atoms: Atoms) -> str:
        return atoms_to_xyz(atoms)

    def _pack_internal(self, images: List[Atoms]) -> np.ndarray:
        arrs = [to_numpy_f64(img.get_positions()).reshape(-1) for img in images[1:-1]]
        return np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.float64)

    def _unpack_internal(self, x: np.ndarray, images: List[Atoms]):
        off = 0
        for img in images[1:-1]:
            n = len(img) * 3
            img.set_positions(x[off:off + n].reshape(-1, 3))
            off += n

    def _align_path(self, images: List[Atoms], ref_mode: str = "reactant"):
        ref = np.mean([to_numpy_f64(img.get_positions()) for img in images], axis=0) if ref_mode == "centroid" else to_numpy_f64(images[0].get_positions())
        rmsds = []
        for img in images[1:-1]:
            qa, rmsd, _, _ = kabsch_align(ref, to_numpy_f64(img.get_positions()))
            img.set_positions(qa)
            rmsds.append(rmsd)
        return rmsds

    def get_energies(self, imgs):
        return energy_forces_images(imgs, self.params.batch_size)[0].tolist()

    _compute_distances = staticmethod(_compute_image_distances)
    _determine_insertion_plan = staticmethod(_determine_insertion_plan)
    _insert_images_by_plan = staticmethod(_insert_images_by_plan)

    def _run_idpp_smoothing(self, images, idpp_params=IDPPParams()):
        return run_idpp_smoothing(images, idpp_params=idpp_params, use_lbfgs=True)

    def cineb_forces(self, images: List[Atoms], energies: List[float], k_spring: float, raw_forces=None) -> Tuple[List[np.ndarray], float, int]:
        n_img = len(images)
        forces_proj = [None] * n_img
        if raw_forces is None:
            _, raw_forces = energy_forces_images(images, self.params.batch_size)
        coords, Es = [to_numpy_f64(at.get_positions()) for at in images], [float(e) for e in energies]
        inner = list(range(1, n_img - 1))
        fixed = getattr(self, "_cineb_fixed_hei", None)
        hei_idx = fixed if (fixed is not None and fixed in inner) else max(inner, key=lambda i: Es[i])
        max_fp = 0.0
        for i in inner:
            Rm1, R, Rp1 = coords[i - 1], coords[i], coords[i + 1]
            tau = improved_tangent(Rm1, R, Rp1, Es[i - 1], Es[i], Es[i + 1])
            F_true = vec1d(raw_forces[i])
            if i == hei_idx:
                tau_ci = tau / np.linalg.norm(tau)
                forces_proj[i] = (F_true - 2.0 * np.dot(F_true, tau_ci) * tau_ci).reshape(-1, 3)
                continue
            Fp = (F_true - np.dot(F_true, tau) * tau).reshape(-1, 3) + k_spring * (float(np.linalg.norm(Rp1 - R)) - float(np.linalg.norm(R - Rm1))) * tau.reshape(-1, 3)
            forces_proj[i] = Fp
            max_fp = max(max_fp, float(np.abs(Fp).max()))
        forces_proj[0], forces_proj[-1] = np.zeros_like(coords[0]), np.zeros_like(coords[-1])
        return forces_proj, max_fp, hei_idx

    def restart_run(self, images: List[Atoms], energies: Optional[List[float]] = None):
        self._cineb_fixed_hei = None
        p = self.params
        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if images and images[0].info.get("pdb_template") else ".xyz"
        traj_file = base + "_cineb_traj" + ext
        driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.cistep0)
        driver.fmax_reg, driver.frms_reg, driver.fmax_ci, driver.frms_ci = p.neb_f_max_th, p.neb_f_rms_th, p.cineb_f_max_th, p.cineb_f_rms_th

        Es, raw_forces = None, None
        def eval_grad(x_flat):
            nonlocal Es, raw_forces
            self._unpack_internal(x_flat, images)
            Es, raw_forces = energy_forces_images(images, p.batch_size)
            Fpl, _, _ = self.cineb_forces(images, Es, p.k_max, raw_forces)
            grads = [(-Fpl[i]).reshape(-1) for i in range(1, len(images) - 1)]
            return np.concatenate(grads) if grads else np.zeros_like(x_flat)

        x = self._pack_internal(images)
        g = eval_grad(x)
        Fp_list, maxfp, hei = self.cineb_forces(images, Es, p.k_max, raw_forces)
        self._cineb_fixed_hei = hei
        fci_n = np.linalg.norm(raw_forces[hei], axis=1)
        maxF_CI, rmsF_CI = float(np.max(fci_n)), float(np.sqrt(np.mean(fci_n ** 2)))
        log_info([
            "\nStarting CINEB refinement:\n",
            "Optim.  Iteration  CI   E(CI)-E(0)   max(|Fp|)   RMS(Fp)   max(|FCI|)   RMS(|FCI|)\n",
            f"Convergence thresholds regular: {p.neb_f_max_th: .6f}/{p.neb_f_rms_th: .6f},  CI: {p.cineb_f_max_th: .6f}/{p.cineb_f_rms_th: .6f}\n",
        ], self.output)

        iteration = 0
        while iteration < p.max_iter:
            reg = [Fp_list[i].reshape(-1) for i in range(1, len(images) - 1) if i != hei]
            if driver.ci_should_stop(np.concatenate(reg) if reg else np.zeros(0), raw_forces[hei].reshape(-1)):
                break
            x_new = x + driver.step_limit(driver.two_loop(g))
            g_new = eval_grad(x_new)
            driver.update(x_new - x, g_new - g)
            x, g = x_new, g_new
            Fp_list, maxfp, _ = self.cineb_forces(images, Es, p.k_max, raw_forces)
            fci_n = np.linalg.norm(raw_forces[hei], axis=1)
            maxF_CI, rmsF_CI = float(np.max(fci_n)), float(np.sqrt(np.mean(fci_n ** 2)))
            write_all_images_xyz(traj_file, images, energies=Es, iteration=iteration, forces=raw_forces)
            log_info([f"   LBFGS {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} {maxfp:>11.6f} {rms_force(Fp_list):>10.6f} {maxF_CI:>10.6f} {rmsF_CI:>10.6f}\n"], self.output)
            iteration += 1

        reg = [Fp_list[i].reshape(-1) for i in range(1, len(images) - 1) if i != hei]
        converged = driver.ci_should_stop(np.concatenate(reg) if reg else np.zeros(0), raw_forces[hei].reshape(-1))
        log_info([f"\nCINEB converged after {iteration} iterations.\n" if converged else "\nCINEB refinement reached maximum iterations.\n"], self.output)
        self._cineb_fixed_hei = None
        write_xyz(base + "_cineb_mep" + ext, images, energies=Es, forces=raw_forces)
        write_xyz(base + "_cineb_hei" + ext, [images[hei]], energies=[Es[hei]], forces=[raw_forces[hei]])
        log_info([
            "\n---------------------------------------------------------------\n               INFORMATION ABOUT SADDLE POINT     \n---------------------------------------------------------------\n",
            f"Climbing image                            ....  {hei}\nEnergy                                    ....  {Es[hei]: .8f} Eh\nMax. abs. force                           ....  {maxF_CI: .4e} Eh/Angstrom\n",
            "\n-----------------------------------------\n  SADDLE POINT (ANGSTROEM)\n-----------------------------------------\n",
            self.atoms_to_xyz(images[hei]),
        ], self.output)

        if p.refine == "nebts":
            from .PRFO import PRFO
            ts_guess = images[hei].copy()
            ts_guess.calc = self.atoms_R.calc
            for attr in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
                setattr(ts_guess, attr, getattr(images[0], attr))
            prfo = PRFO(output=self.output, atoms=ts_guess)
            ts_opt = prfo.run()
            E_TS, F_TS = prfo.results["energy"], prfo.results["forces"]
            images.insert(hei + 1, ts_opt)
            Es = list(Es); Es.insert(hei + 1, E_TS)
            raw_forces.insert(hei + 1, F_TS)
            nebts_mep, nebts_ts = base + "_nebts_mep" + ext, base + "_nebts_ts" + ext
            write_xyz(nebts_mep, images, energies=Es, forces=raw_forces)
            write_xyz(nebts_ts, [ts_opt], energies=[E_TS], forces=[F_TS])
            rows = [
                "\n---------------------------------------------------------------\n                      PATH SUMMARY FOR NEB-TS             \n---------------------------------------------------------------\n",
                "All forces in Eh/Angstrom. Global forces for TS.\n\nImage     E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)\n",
            ]
            for i, E in enumerate(Es):
                fn = np.linalg.norm(raw_forces[i], axis=1)
                lbl = " TS" if i == hei + 1 else f"{i:3d}"
                mk = " <= TS" if i == hei + 1 else (" <= CI" if i == hei else "")
                rows.append(f"{lbl:>4s} {E:12.5f} {(E - Es[0]) * 627.509:11.2f} {np.max(fn):11.5f} {np.sqrt(np.mean(fn ** 2)):10.5f}{mk}\n")
            rows.extend(["\n-----------------------------------------\n  REFINED TS STRUCTURE (ANGSTROEM)\n-----------------------------------------\n",
                         self.atoms_to_xyz(ts_opt), f"\nWrote NEB-TS MEP to: {nebts_mep}\nWrote TS structure to: {nebts_ts}\n"])
            log_info(rows, self.output)

        self.results = {"images": images, "energy": np.asarray(Es), "forces": raw_forces, "iterations": iteration, "converged": converged}
        return images

    def run(self):
        p = self.params
        n_in, n_req = len(self.input_images), p.n_images
        log_info([f"\n{'='*70}\nNEB Initialization\n{'='*70}\nInput images:    {n_in}\nRequired images: {n_req} (including endpoints)\n"], self.output)
        if n_in < 2:
            raise ValueError(f"Need at least 2 images (reactant + product), got {n_in}")
        if n_in > n_req:
            raise ValueError(f"Too many input images: got {n_in}, but n_images={n_req - 2} requires exactly {n_req} images (including endpoints).")
        self.atoms_R, self.atoms_P = self.input_images[0], self.input_images[-1]

        log_info(["\nAligning input images to reactant reference...\n"], self.output)
        R_ref = to_numpy_f64(self.atoms_R.get_positions())
        P_al, rmsd_p, _, _ = kabsch_align(R_ref, to_numpy_f64(self.atoms_P.get_positions()))
        self.atoms_P.set_positions(P_al); self.input_images[-1] = self.atoms_P
        log_info([f"Product aligned to reactant. RMSD: {rmsd_p:.6f} Angstrom\n"], self.output)
        for i in range(1, n_in - 1):
            qa, ri, _, _ = kabsch_align(R_ref, to_numpy_f64(self.input_images[i].get_positions()))
            self.input_images[i].set_positions(qa)
            log_info([f"  Image {i} aligned. RMSD: {ri:.6f} Angstrom\n"], self.output)

        if n_in == n_req:
            images = self.input_images
        else:
            dists = self._compute_distances(self.input_images)
            plan = self._determine_insertion_plan(dists, n_req - n_in)
            images = self._insert_images_by_plan(self.input_images, plan)
            if p.ifidpp == 1:
                images = self._run_idpp_smoothing(images)

        self._align_path(images, ref_mode="reactant")
        if p.initial_opt:
            images[0], images[-1] = self.atoms_R, self.atoms_P = self.optimize_endpoints(images[0], images[-1], p.neb_f_max_th, p.neb_f_rms_th, p.max_iter)

        ep_E, ep_F = energy_forces_images([images[0], images[-1]], p.batch_size)
        fstats = lambda F: (float(np.max(np.linalg.norm(F, axis=1))), float(np.sqrt(np.mean(np.linalg.norm(F, axis=1) ** 2))))
        maxFR, rmsFR = fstats(ep_F[0]); maxFP, rmsFP = fstats(ep_F[1])
        log_info([
            "\nProperties of fixed NEB end points:\n               Reactant:\n",
            f"                         E               ....   {ep_E[0]: .6f} Eh\n                         RMS(F)          ....   {rmsFR: .6f} Eh/Angstrom\n                         MAX(|F|)        ....   {maxFR: .6f} Eh/Angstrom\n",
            "               Product:\n",
            f"                         E               ....   {ep_E[1]: .6f} Eh\n                         RMS(F)          ....   {rmsFP: .6f} Eh/Angstrom\n                         MAX(|F|)        ....   {maxFP: .6f} Eh/Angstrom\n",
            "\nReactant XYZ (Angstrom):\n", self.atoms_to_xyz(images[0]), "\nProduct XYZ (Angstrom):\n", self.atoms_to_xyz(images[-1]), "\n",
        ], self.output)
        self._align_path(images, ref_mode="reactant")
        for img in images:
            if img.calc is None:
                img.calc = self.atoms_R.calc

        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if images and images[0].info.get("pdb_template") else ".xyz"
        traj_file = base + "_image_traj" + ext
        driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
        self._k_springs_history = []
        Es, raw_forces = None, None

        def eval_grad(x_flat):
            nonlocal Es, raw_forces
            self._unpack_internal(x_flat, images)
            Es, raw_forces = energy_forces_images(images, p.batch_size)
            Fpl, _, _ = neb_forces(images, Es, use_dynamic_k=p.use_dynamic_k, k_min=p.k_min, k_max=p.k_max, k_decay=p.k_decay, raw_forces=raw_forces)
            grads = [(-Fpl[i]).reshape(-1) for i in range(1, len(images) - 1)]
            return np.concatenate(grads) if grads else np.zeros_like(x_flat)

        x = self._pack_internal(images)
        g = eval_grad(x)
        iteration = 0
        k_springs = compute_dynamic_k(Es, p.k_min, p.k_max, p.k_decay) if p.use_dynamic_k else [p.k_max] * len(images)
        if p.use_dynamic_k:
            self._k_springs_history.append(k_springs.copy())
        Fp_list, maxfp, hei = neb_forces(images, Es, k_springs=k_springs, raw_forces=raw_forces)
        rmsfp = rms_force(Fp_list)
        if p.use_dynamic_k:
            log_info([f"\nStarting NEB iterations with ORCA-style dynamic spring constants:\nk_min = {p.k_min:.4f}, k_max = {p.k_max:.4f}, k_decay = {p.k_decay:.4f}\n",
                      "Optim.  Iteration  HEI  E(HEI)-E(0)  max(|Fp|)   RMS(Fp)   k(HEI)\n",
                      f"Convergence thresholds         {p.neb_f_max_th: .6f}   {p.neb_f_rms_th: .6f}\n",
                      f"Initial {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} {maxfp:>11.6f} {rmsfp:>10.6f}   {k_springs[hei]:.4f}\n"], self.output)
        else:
            log_info([f"\nStarting NEB iterations with fixed spring constant:\nk_spring = {p.k_max:.4f}\n",
                      "Optim.  Iteration  HEI  E(HEI)-E(0)  max(|Fp|)   RMS(Fp)\n",
                      f"Convergence thresholds         {p.neb_f_max_th: .6f}   {p.neb_f_rms_th: .6f}\n",
                      f"Initial {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} {maxfp:>11.6f} {rmsfp:>10.6f}\n"], self.output)
        write_all_images_xyz(traj_file, images, energies=Es, iteration=0, forces=raw_forces)

        while iteration < p.max_iter and not driver.should_stop(g, p.neb_f_max_th, p.neb_f_rms_th):
            iteration += 1
            x_new = x + driver.step_limit(driver.two_loop(g))
            g_new = eval_grad(x_new)
            driver.update(x_new - x, g_new - g)
            x, g = x_new, g_new
            k_springs = compute_dynamic_k(Es, p.k_min, p.k_max, p.k_decay) if p.use_dynamic_k else [p.k_max] * len(images)
            if p.use_dynamic_k:
                self._k_springs_history.append(k_springs.copy())
            Fp_list, maxfp, hei = neb_forces(images, Es, k_springs=k_springs, raw_forces=raw_forces)
            rmsfp = rms_force(Fp_list)
            write_all_images_xyz(traj_file, images, energies=Es, iteration=iteration, forces=raw_forces)
            tail = f"   {k_springs[hei]:.4f}\n" if p.use_dynamic_k else "\n"
            log_info([f"   LBFGS {iteration:>4d} {hei:>6d} {Es[hei] - Es[0]:>10.6f} {maxfp:>11.6f} {rmsfp:>10.6f}{tail}"], self.output)

        conv = driver.should_stop(g, p.neb_f_max_th, p.neb_f_rms_th)
        if iteration == 0 and conv:
            log_info(["\nNEB already converged at initial geometry (iteration 0).\n"], self.output)
        elif iteration == p.max_iter:
            log_info(["\nNEB optimization reached maximum iterations.\n"], self.output)
        else:
            log_info([f"\nNEB optimization converged after {iteration} iterations.\n"], self.output)

        mep_path, hip_path = base + "_mep" + ext, base + "_hei" + ext
        write_xyz(mep_path, images, energies=Es, forces=raw_forces)
        write_xyz(hip_path, [images[hei]], energies=[Es[hei]], forces=[raw_forces[hei]])
        dists = _compute_image_distances(images)
        summary = [
            "\n---------------------------------------------------------------\n                         PATH SUMMARY              \n---------------------------------------------------------------\n",
            "All forces in Eh/Angstrom.\n\nImage Dist.(Ang.)    E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)\n",
        ]
        for i, (E, Fp) in enumerate(zip(Es, Fp_list)):
            fn = np.linalg.norm(Fp, axis=1)
            summary.append(f"{i:3d} {0.0 if i == 0 else dists[i - 1]:9.3f} {E:13.5f} {(E - Es[0]) * 627.509:11.2f} {np.max(fn):11.5f} {np.sqrt(np.mean(fn ** 2)):10.5f}{' <= HEI' if i == hei else ''}\n")
        summary.append("\nStraight line distance between images along the path:\n")
        summary.extend(f"        D({i:2d}-{i + 1:2d}) = {d:7.4f} Ang.\n" for i, d in enumerate(dists))
        summary.extend([
            "\n---------------------------------------------------------------\n           INFORMATION ABOUT HIGHEST ENERGY IMAGE\n---------------------------------------------------------------\n",
            f"Highest energy image                      ....  {hei}\nEnergy                                    ....  {Es[hei]: .8f} Eh\n",
            f"Max. abs. force                           ....  {np.max(np.linalg.norm(Fp_list[hei], axis=1)): .4e} Eh/Angstrom\n",
            "\n-----------------------------------------\n  HIGHEST ENERGY IMAGE (ANGSTROEM)\n-----------------------------------------\n",
            self.atoms_to_xyz(images[hei]),
            f"\nWrote MEP to: {mep_path}\nWrote HEI to: {hip_path}\nWrote trajectory to: {traj_file}\n",
        ])
        log_info(summary, self.output)
        self.results = {"images": images, "energy": np.asarray(Es), "forces": raw_forces, "iterations": iteration, "converged": conv}

        if p.refine in ("cineb", "nebts"):
            if iteration == p.max_iter:
                log_info(["\nNEB did not converge. Skipping CINEB refinement.\nYou may try to increase max_iter or check the initial path.\n"], self.output)
            else:
                self.restart_run(images, energies=Es)
        return images
