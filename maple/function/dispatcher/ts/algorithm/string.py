# -*- coding: utf-8 -*-
"""GSM (Growing String Method) with two-ended adaptive growth, reparameterization, and PRFO TS refinement."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from ._common import (
    LBFGSDriver,
    align_path_inplace,
    atoms_to_xyz_block,
    copy_atoms_with_calc,
    inherit_attrs,
    kabsch_align,
    linear_reparam,
    project_out_rigidbody_forces,
    rms_force as rms_force_perp,
    to_numpy_f64,
    write_xyz,
)
from .logger import log_info


def get_energies(images: List[Atoms]) -> List[float]:
    return [float(at.get_potential_energy(force_consistent=True)) for at in images]


@dataclass
class GSMParams:
    grow_step: float = 0.12
    grow_step_min: float = 0.02
    grow_backtrack: float = 0.5
    grow_relax_iters: int = 10
    grow_relax_tol: float = 2.5e-3
    grow_energy_tol: float = 1.0e-3
    pause_imbalance: int = 2
    refine_end_every: int = 3
    merge_threshold: float = 0.5
    n_images: int = 9
    max_iter_relax: int = 300
    string_f_max_th: float = 5.0e-3
    string_f_rms_th: float = 1.0e-3
    lbfgs_memory: int = 7
    lbfgs_curvature: float = 70.0
    lbfgs_max_step: float = 0.2
    reparam_every: int = 3
    refine: Optional[str] = None
    cistring_f_max_th: float = 4.0e-3
    cistring_f_rms_th: float = 2.0e-3
    max_iter_grow: int = 100
    log_every: int = 1
    guide_conn_min: float = 0.3
    guide_d_switch: float = 4.0
    guide_inc_trigger: int = 2


class GSM(JobABC):
    """Engineering GSM: two-ended adaptive predictor + constrained L-BFGS + PRFO refinement."""

    def __init__(self, output: str, atoms_R: Atoms, atoms_P: Atoms, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms_R, self.atoms_P = atoms_R, atoms_P
        self.params = self._init_params(GSMParams, paras, ("gsm", "GSM", "string", "STRING", "ts"))
        if self.params.n_images < 2:
            raise ValueError("n_images must be >= 2")

    _copy_with_inherit = staticmethod(copy_atoms_with_calc)

    @staticmethod
    def _unit(v: np.ndarray, eps: float = 1e-16) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v * 0.0 if n < eps else v / n

    @staticmethod
    def _min_image_distance(A: Atoms, B: Atoms) -> float:
        return float(np.linalg.norm(to_numpy_f64(A.get_positions()) - to_numpy_f64(B.get_positions()), axis=1).mean())

    @staticmethod
    def _energy_weighted_tangent(images: List[Atoms], energies: List[float], i: int) -> np.ndarray:
        Rm1, R, Rp1 = (to_numpy_f64(images[k].get_positions()) for k in (i - 1, i, i + 1))
        t = ((energies[i + 1] - energies[i]) * (Rp1 - R) + (energies[i] - energies[i - 1]) * (R - Rm1)).reshape(-1)
        n = float(np.linalg.norm(t))
        if n < 1e-14:
            t = (Rp1 - Rm1).reshape(-1)
            n = float(np.linalg.norm(t))
            if n < 1e-14:
                t = np.zeros_like(t)
                t[0] = 1.0
                return t
        return t / n

    def _endpoint_tangent3(self, prev_img: Atoms, last_img: Atoms, fallback_dir3: np.ndarray) -> np.ndarray:
        d = to_numpy_f64(last_img.get_positions()) - to_numpy_f64(prev_img.get_positions())
        return self._unit(fallback_dir3) if np.linalg.norm(d) < 1e-12 else self._unit(d.mean(axis=0))

    def _endpoint_direct_step(self, at: Atoms, dir3: np.ndarray, step: float) -> None:
        nrm = float(np.linalg.norm(dir3))
        if nrm >= 1e-15:
            at.set_positions(to_numpy_f64(at.get_positions()) + (dir3 / nrm) * float(step))

    def _max_f_perp(self, img: Atoms, tau3N: np.ndarray, masses: np.ndarray) -> float:
        pos = to_numpy_f64(img.get_positions())
        Frb = project_out_rigidbody_forces(to_numpy_f64(img.get_forces()).reshape(-1, 3), pos, masses).reshape(-1)
        return float(np.max(np.abs(Frb - float(np.dot(Frb, tau3N)) * tau3N)))

    def _mini_relax_perp_lbfgs(self, img: Atoms, tau3: np.ndarray, max_iter: int, gtol: float) -> None:
        masses = to_numpy_f64(img.get_masses())
        tau3N = np.tile(tau3.reshape(1, 3), (len(img), 1)).reshape(-1)

        def proj_perp(vec: np.ndarray) -> np.ndarray:
            return vec - float(np.dot(vec, tau3N)) * tau3N

        def eval_eg(xvec: np.ndarray) -> Tuple[float, np.ndarray]:
            pos = xvec.reshape(-1, 3)
            img.set_positions(pos)
            E = float(img.get_potential_energy(force_consistent=True))
            F = project_out_rigidbody_forces(to_numpy_f64(img.get_forces()).reshape(-1, 3), pos, masses).reshape(-1)
            return E, proj_perp(-F)

        lb = LBFGSDriver(m=5, curvature=70.0, maxstep=0.1)
        x = to_numpy_f64(img.get_positions()).reshape(-1)
        _, g = eval_eg(x)
        for _ in range(max_iter):
            if lb.should_stop(g, fmax_th=gtol, frms_th=gtol * 0.5):
                break
            x_new = x + lb.step_limit(proj_perp(lb.two_loop(g)))
            _, g_new = eval_eg(x_new)
            lb.update(x_new - x, g_new - g)
            x, g = x_new, g_new
        img.set_positions(x.reshape(-1, 3))

    def _predict_and_relax_one(
        self, last_img: Atoms, dir3: np.ndarray, E_last: float, label: str
    ) -> Tuple[Atoms, float, float]:
        p = self.params
        ds = p.grow_step
        dir3 = self._unit(dir3)
        masses = to_numpy_f64(last_img.get_masses())
        pos_last = to_numpy_f64(last_img.get_positions())
        tau3N = np.tile(dir3.reshape(1, 3), (len(last_img), 1)).reshape(-1)

        while True:
            trial = copy_atoms_with_calc(last_img)
            trial.set_positions(pos_last + ds * dir3.reshape(1, 3))
            if ds > p.grow_step_min:
                maxfp_pred = self._max_f_perp(trial, tau3N, masses)
                uphill = (float(trial.get_potential_energy(force_consistent=True)) - E_last) > p.grow_energy_tol
                if uphill or maxfp_pred > 10.0 * p.grow_relax_tol:
                    ds = max(ds * p.grow_backtrack, p.grow_step_min)
                    continue
            self._mini_relax_perp_lbfgs(trial, dir3, max_iter=p.grow_relax_iters, gtol=p.grow_relax_tol)
            return trial, ds, self._max_f_perp(trial, tau3N, masses)

    def restart_run(self, images: List[Atoms], hei_idx: int, base_prefix: str):
        """Refine HEI via PRFO and write STRING-TS summary & XYZ files."""
        from .PRFO import PRFO
        ts_guess = copy.deepcopy(images[hei_idx])
        inherit_attrs(images[0], ts_guess)
        ts_opt = PRFO(output=self.output, atoms=ts_guess).run()
        E_TS = float(ts_opt.get_potential_energy(force_consistent=True))

        images_ts = list(images)
        images_ts.insert(hei_idx + 1, ts_opt)
        Es_path = get_energies(images_ts)

        def ew_tan(i: int) -> np.ndarray:
            if i == 0 or i == len(images_ts) - 1:
                t = to_numpy_f64(images_ts[min(i + 1, len(images_ts) - 1)].get_positions()) - to_numpy_f64(images_ts[max(i - 1, 0)].get_positions())
            else:
                Em, Ei, Ep = Es_path[i - 1], Es_path[i], Es_path[i + 1]
                dm = to_numpy_f64(images_ts[i].get_positions()) - to_numpy_f64(images_ts[i - 1].get_positions())
                dp = to_numpy_f64(images_ts[i + 1].get_positions()) - to_numpy_f64(images_ts[i].get_positions())
                t = dp if (Ep >= Ei >= Em) else (dm if (Ep <= Ei <= Em) else dp * abs(Ep - Ei) + dm * abs(Ei - Em))
            tf = t.reshape(-1)
            nrm = float(np.linalg.norm(tf))
            if nrm < 1e-16:
                tf = np.zeros_like(tf); tf[0] = 1.0; nrm = 1.0
            return tf / nrm

        maxFp_list, rmsFp_list = [], []
        for i, at in enumerate(images_ts):
            if i == hei_idx + 1:
                maxFp_list.append(0.0); rmsFp_list.append(0.0)
            else:
                F_rb = project_out_rigidbody_forces(
                    to_numpy_f64(at.get_forces()), to_numpy_f64(at.get_positions()), to_numpy_f64(at.get_masses())
                ).reshape(-1)
                tau = ew_tan(i)
                fn = np.linalg.norm((F_rb - float(np.dot(F_rb, tau)) * tau).reshape(-1, 3), axis=1)
                maxFp_list.append(float(np.max(fn)))
                rmsFp_list.append(float(np.sqrt(np.mean(fn ** 2))))

        stringts_mep, stringts_ts = base_prefix + "_stringts_mep.xyz", base_prefix + "_stringts_ts.xyz"
        write_xyz(stringts_mep, images_ts, energies=Es_path)
        write_xyz(stringts_ts, [ts_opt], energies=[E_TS])

        log_info([
            "\n---------------------------------------------------------------\n",
            "                    PATH SUMMARY FOR String-TS             \n",
            "---------------------------------------------------------------\n",
            "All forces in Eh/Angstrom. Global forces for TS.\n\n",
            "Image     E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)\n",
        ], self.output)
        for i, E in enumerate(Es_path):
            dE = (E - Es_path[0]) * 627.509
            if i == hei_idx + 1:
                log_info([f"  TS {E:12.5f} {dE:11.2f} {0.0:11.5f} {0.0:10.5f} <= TS\n"], self.output)
            else:
                suffix = " <= CI" if i == hei_idx else ""
                log_info([f"{i:4d} {E:12.5f} {dE:11.2f} {maxFp_list[i]:11.5f} {rmsFp_list[i]:10.5f}{suffix}\n"], self.output)
        log_info([
            "\n-----------------------------------------\n  REFINED TS STRUCTURE (ANGSTROEM)\n-----------------------------------------\n",
            atoms_to_xyz_block(ts_opt),
            f"\nWrote STRING-TS MEP to: {stringts_mep}\nWrote TS structure to:  {stringts_ts}\n",
        ], self.output)

    def run(self):
        def _fstats(at: Atoms):
            fn = np.linalg.norm(to_numpy_f64(at.get_forces()), axis=1)
            return float(np.max(fn)), float(np.sqrt(np.mean(fn ** 2)))

        E_R = float(self.atoms_R.get_potential_energy(force_consistent=True))
        E_P = float(self.atoms_P.get_potential_energy(force_consistent=True))
        maxF_R, rmsF_R = _fstats(self.atoms_R)
        maxF_P, rmsF_P = _fstats(self.atoms_P)
        log_info([
            "\nProperties of fixed STRING end points:\n",
            f"               Reactant:\n                         E               ....   {E_R: .6f} Eh\n",
            f"                         RMS(F)          ....   {rmsF_R: .6f} Eh/Angstrom\n",
            f"                         MAX(|F|)        ....   {maxF_R: .6f} Eh/Angstrom\n",
            f"               Product:\n                         E               ....   {E_P: .6f} Eh\n",
            f"                         RMS(F)          ....   {rmsF_P: .6f} Eh/Angstrom\n",
            f"                         MAX(|F|)        ....   {maxF_P: .6f} Eh/Angstrom\n",
        ], self.output)

        R = to_numpy_f64(self.atoms_R.get_positions())
        P_aligned, rmsd, _, _ = kabsch_align(R, to_numpy_f64(self.atoms_P.get_positions()))
        self.atoms_P.set_positions(P_aligned)
        log_info([f"\nAlignment done. RMSD: {rmsd:.6f} (Angstrom)\n"], self.output)

        base, _ = os.path.splitext(self.output)
        L = [copy_atoms_with_calc(self.atoms_R)]
        R_ = [copy_atoms_with_calc(self.atoms_P)]
        cR, cP = R.mean(axis=0), P_aligned.mean(axis=0)
        newL, _, _ = self._predict_and_relax_one(L[-1], self._unit(cP - cR), E_R, "L")
        L.append(newL)
        newR, _, _ = self._predict_and_relax_one(R_[-1], self._unit(cR - cP), E_P, "R")
        R_.append(newR)

        log_info([
            "\nStarting GSM growth (two-ended, adaptive):\n",
            "GrowIter   d_min(Ang)      thr   |L|  |R|   dsL    dsR   max|F_perp|_L  max|F_perp|_R\n",
        ], self.output)

        p = self.params
        dmin_tol, near_cutoff = 0.05, 2.0
        inc_streak = 0

        def ew_tan_end(chain: List[Atoms]) -> Optional[np.ndarray]:
            if len(chain) < 2:
                return None
            v = to_numpy_f64(chain[-1].get_positions()) - to_numpy_f64(chain[-2].get_positions())
            if np.linalg.norm(v) < 1e-14:
                return None
            dE = float(chain[-1].get_potential_energy(force_consistent=True)) - float(chain[-2].get_potential_energy(force_consistent=True))
            return self._unit(dE * v.mean(axis=0))

        def try_side(chain: List[Atoms], other_tip: Atoms, dir3: np.ndarray, d_old: float, label: str, base_step: float):
            p.grow_step = max(0.1 * d_old, p.grow_step_min) if d_old < near_cutoff else base_step
            e_tip = float(chain[-1].get_potential_energy(force_consistent=True))
            for retry in range(4):
                cand, ds_t, fp_t = self._predict_and_relax_one(chain[-1], dir3, e_tip, label)
                if self._min_image_distance(cand, other_tip) <= d_old * (1.0 + dmin_tol) or ds_t <= p.grow_step_min or retry == 3:
                    return cand, ds_t, fp_t
                p.grow_step = max(p.grow_step * p.grow_backtrack, p.grow_step_min)
            return cand, ds_t, fp_t

        it = 0
        while it < p.max_iter_grow:
            d_min_old = self._min_image_distance(L[-1], R_[-1])
            grow_left = (len(L) - len(R_)) <= p.pause_imbalance
            grow_right = (len(R_) - len(L)) <= p.pause_imbalance

            if p.refine_end_every > 0 and it > 0 and it % p.refine_end_every == 0:
                for chain in (L, R_):
                    t3 = ew_tan_end(chain)
                    if t3 is not None:
                        self._mini_relax_perp_lbfgs(chain[-1], t3, max_iter=p.grow_relax_iters, gtol=p.grow_relax_tol)

            connL3 = self._unit((to_numpy_f64(R_[-1].get_positions()) - to_numpy_f64(L[-1].get_positions())).mean(axis=0))
            connR3 = -connL3
            tauL3 = ew_tan_end(L)
            tauR3 = ew_tan_end(R_)
            beta = max(p.guide_conn_min, max(0.0, 1.0 - d_min_old / p.guide_d_switch))
            dirL3 = self._unit((1.0 - beta) * (connL3 if tauL3 is None else tauL3) + beta * connL3)
            dirR3 = self._unit((1.0 - beta) * (connR3 if tauR3 is None else tauR3) + beta * connR3)

            base_step_saved = p.grow_step
            candL, dsL, fpL = try_side(L, R_[-1], dirL3, d_min_old, "L", base_step_saved) if (grow_left and len(L) >= 2) else (None, 0.0, 0.0)
            candR, dsR, fpR = try_side(R_, L[-1], dirR3, d_min_old, "R", base_step_saved) if (grow_right and len(R_) >= 2) else (None, 0.0, 0.0)
            p.grow_step = base_step_saved

            def _rank(cL, cR):
                opts = []
                if cL is not None:
                    opts.append(("L", self._min_image_distance(cL, R_[-1])))
                if cR is not None:
                    opts.append(("R", self._min_image_distance(L[-1], cR)))
                if cL is not None and cR is not None:
                    opts.append(("BOTH", self._min_image_distance(cL, cR)))
                opts.sort(key=lambda x: x[1])
                return opts

            options = _rank(candL, candR)
            if not options:
                log_info(["\nNo feasible growth candidates; stopping growth.\n"], self.output)
                break
            chosen = options[0]

            if chosen[1] > d_min_old * (1.0 + dmin_tol):
                improved = False
                for _ in range(3):
                    p.grow_step = max(p.grow_step * 0.5, p.grow_step_min)
                    if grow_left and len(L) >= 2:
                        tL, dL, fL = self._predict_and_relax_one(L[-1], dirL3, float(L[-1].get_potential_energy(force_consistent=True)), "L")
                        if self._min_image_distance(tL, R_[-1]) <= d_min_old * (1.0 + dmin_tol):
                            candL, dsL, fpL = tL, dL, fL
                    if grow_right and len(R_) >= 2:
                        tR, dR, fR = self._predict_and_relax_one(R_[-1], dirR3, float(R_[-1].get_potential_energy(force_consistent=True)), "R")
                        if self._min_image_distance(L[-1], tR) <= d_min_old * (1.0 + dmin_tol):
                            candR, dsR, fpR = tR, dR, fR
                    opts = _rank(candL, candR)
                    if opts and opts[0][1] <= d_min_old * (1.0 + dmin_tol):
                        chosen, improved = opts[0], True
                        break
                p.grow_step = base_step_saved
                if not improved:
                    inc_streak += 1
                    if inc_streak >= p.guide_inc_trigger:
                        inc_streak = 0
                        pull = max(p.grow_step_min, min(0.15 * d_min_old, 0.5))
                        for chain, cdir in ((L, connL3), (R_, connR3)):
                            self._endpoint_direct_step(chain[-1], cdir, pull)
                            self._mini_relax_perp_lbfgs(chain[-1], cdir, max_iter=p.grow_relax_iters, gtol=p.grow_relax_tol)
                            if len(chain) >= 2:
                                align_path_inplace(chain[-2:], mode="chain")
                        d_now = self._min_image_distance(L[-1], R_[-1])
                        if it % p.log_every == 0:
                            log_info([f"{it:>8d} {d_now:12.4f} {p.merge_threshold:7.3f} {len(L):5d} {len(R_):5d} {0.0:6.3f} {0.0:6.3f} {0.0:13.5f} {0.0:13.5f}\n"], self.output)
                        if d_now <= p.merge_threshold:
                            break
                        it += 1
                        continue
                else:
                    inc_streak = 0
            else:
                inc_streak = 0

            if chosen[0] in ("L", "BOTH"):
                L.append(candL)
            if chosen[0] in ("R", "BOTH"):
                R_.append(candR)
            if len(L) >= 3:
                align_path_inplace(L[-3:], mode="chain")
            if len(R_) >= 3:
                align_path_inplace(R_[-3:], mode="chain")

            d_min = self._min_image_distance(L[-1], R_[-1])
            if it % p.log_every == 0:
                log_info([f"{it:>8d} {d_min:12.4f} {p.merge_threshold:7.3f} {len(L):5d} {len(R_):5d} {dsL:6.3f} {dsR:6.3f} {fpL:13.5f} {fpR:13.5f}\n"], self.output)
            if d_min <= p.merge_threshold:
                break
            it += 1

        if it == p.max_iter_grow:
            log_info(["\nGSM growth reached maximum iterations; proceeding to merge.\n"], self.output)

        # Merge L + reversed R and resample to p.n_images
        path = list(L) + list(reversed(R_[:-1]))
        images = [copy_atoms_with_calc(L[0]) for _ in range(p.n_images - 1)] + [copy_atoms_with_calc(R_[0])]
        X = [to_numpy_f64(img.get_positions()) for img in path]
        s = np.zeros(len(X), dtype=np.float64)
        for i in range(1, len(X)):
            s[i] = s[i - 1] + np.linalg.norm(X[i] - X[i - 1])
        if s[-1] < 1e-15:
            for k in range(1, p.n_images - 1):
                images[k].set_positions(X[0])
        else:
            for k, sk in enumerate(np.linspace(0.0, s[-1], p.n_images)[1:-1], start=1):
                j = int(np.clip(np.searchsorted(s, sk) - 1, 0, len(X) - 2))
                ds = s[j + 1] - s[j]
                lam = 0.0 if ds < 1e-16 else (sk - s[j]) / ds
                images[k].set_positions((1.0 - lam) * X[j] + lam * X[j + 1])

        for img in images:
            if img.calc is None:
                img.calc = self.atoms_R.calc
        align_path_inplace(images, mode="chain")
        linear_reparam(images)

        Es = get_energies(images)
        hei = max(range(1, len(images) - 1), key=lambda i: Es[i]) if len(images) > 2 else 0
        grow_final, mep_path, hei_path = base + "_gsm_grow_final.xyz", base + "_gsm_mep.xyz", base + "_gsm_hei.xyz"
        write_xyz(grow_final, images, energies=Es)
        write_xyz(mep_path, images, energies=Es)
        write_xyz(hei_path, [images[hei]], energies=[Es[hei]])
        log_info([
            f"\nWrote GSM grow-final path to: {grow_final}\n",
            f"Wrote GSM MEP (equal-arc) to: {mep_path}\n",
            f"Wrote HEI to:                 {hei_path}\n",
        ], self.output)
        self.restart_run(images, hei, base)
