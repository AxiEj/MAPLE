# -*- coding: utf-8 -*-
"""Growing String Method (GSM) with two-ended adaptive growth, equal-arc resampling, and PRFO TS refinement."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from typing import List, Optional, Tuple

import numpy as np
from ase import Atoms

from maple.function.calculator._batch import energy_forces_images, energy_forces_single
from ..._shared import LBFGSDriver, atoms_to_xyz as atoms_to_xyz_block, kabsch_align, log_info, to_numpy_f64, unit as _unit_vec, write_xyz
from ...jobABC import JobABC


def inherit_attrs(src: Atoms, dst: Atoms):
    if getattr(src, "calc", None) is not None:
        dst.calc = src.calc
    for name in ("f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))
    if "pdb_template" in src.info and "pdb_template" not in dst.info:
        dst.info["pdb_template"] = src.info["pdb_template"]


def get_energies(images: List[Atoms]) -> List[float]:
    return energy_forces_images(images)[0].tolist()


def rms_force_perp(Fp_list: List[np.ndarray]) -> float:
    arrs = [Fp.reshape(-1) for Fp in Fp_list[1:-1]]
    return float(np.sqrt(np.mean(np.concatenate(arrs) ** 2))) if arrs else 0.0


def project_out_rigidbody_forces(forces: np.ndarray, positions: np.ndarray, masses: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    N = positions.shape[0]
    sqrtm = np.sqrt(masses).reshape(-1, 1)
    r = positions - (positions * masses.reshape(-1, 1)).sum(axis=0) / masses.sum()
    B = np.zeros((N, 3, 6), dtype=np.float64)
    sm = sqrtm[:, 0]
    B[:, 0, 0] = B[:, 1, 1] = B[:, 2, 2] = sm
    # r x e_0 = (0, r_z, -r_y), r x e_1 = (-r_z, 0, r_x), r x e_2 = (r_y, -r_x, 0)
    B[:, 1, 3] = r[:, 2] * sm
    B[:, 2, 3] = -r[:, 1] * sm
    B[:, 0, 4] = -r[:, 2] * sm
    B[:, 2, 4] = r[:, 0] * sm
    B[:, 0, 5] = r[:, 1] * sm
    B[:, 1, 5] = -r[:, 0] * sm
    U, S, _ = np.linalg.svd(B.reshape(3 * N, 6), full_matrices=False)
    if S.size == 0 or S.max() <= 0.0:
        return forces.copy()
    Q = U[:, :int(np.sum(S > tol * S.max()))]
    Fmw = (forces * sqrtm).reshape(-1)
    return (Fmw - Q @ (Q.T @ Fmw)).reshape(-1, 3) / sqrtm


def align_path_inplace(images, mode: str = "chain"):
    assert len(images) >= 2
    ref = images[0].get_positions()
    for i in range(1, len(images) - 1):
        aligned, _, _, _ = kabsch_align(ref, images[i].get_positions())
        images[i].set_positions(aligned)
        if mode != "first":
            ref = aligned


def linear_reparam(images: List[Atoms]):
    M = len(images)
    if M <= 2:
        return
    X = [img.get_positions().copy() for img in images]
    s = np.concatenate(([0.0], np.cumsum([np.linalg.norm(X[i] - X[i - 1]) for i in range(1, M)])))
    if s[-1] <= 1e-15:
        return
    for k, sk in enumerate(np.linspace(0.0, s[-1], M)[1:-1], start=1):
        j = int(np.clip(np.searchsorted(s, sk) - 1, 0, M - 2))
        lam = 0.0 if (s[j + 1] - s[j] < 1e-16) else (sk - s[j]) / (s[j + 1] - s[j])
        images[k].set_positions((1.0 - lam) * X[j] + lam * X[j + 1])


@dataclass
class GSMParams:
    batch_size: Optional[int] = None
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
    def __init__(self, output: str, atoms_R: Atoms, atoms_P: Atoms, paras: Optional[dict] = None, images: Optional[List[Atoms]] = None):
        super().__init__(output)
        self.input_images, self.atoms_R, self.atoms_P = images, atoms_R, atoms_P
        self.params = self._init_params(GSMParams, paras, ("gsm", "GSM", "string", "STRING", "ts"))
        if self.params.n_images < 2:
            raise ValueError("n_images must be >= 2")

    @staticmethod
    def _copy_with_inherit(src: Atoms) -> Atoms:
        out = src.copy()
        inherit_attrs(src, out)
        return out

    _unit = staticmethod(_unit_vec)

    @staticmethod
    def _min_image_distance(A: Atoms, B: Atoms) -> float:
        return float(np.linalg.norm(to_numpy_f64(A.get_positions()) - to_numpy_f64(B.get_positions()), axis=1).mean())

    @staticmethod
    def _endpoint_direct_step(at: Atoms, dir_vec: np.ndarray, step: float):
        d = np.asarray(dir_vec, dtype=np.float64)
        if d.size == 3:
            d = np.broadcast_to(d.reshape(1, 3), (len(at), 3)).copy()
        else:
            d = d.reshape(len(at), 3)
        nrm = float(np.linalg.norm(d))
        if nrm >= 1e-15:
            at.set_positions(to_numpy_f64(at.get_positions()) + (d / nrm) * float(step))

    @staticmethod
    def _normalize_tau3N(tau: np.ndarray, n_atoms: int) -> np.ndarray:
        t = np.asarray(tau, dtype=np.float64)
        if t.size == 3:
            t = np.tile(t.reshape(1, 3), (n_atoms, 1)).reshape(-1)
        else:
            t = t.reshape(-1)
        nrm = float(np.linalg.norm(t))
        return np.zeros_like(t) if nrm < 1e-15 else (t / nrm)

    def _mini_relax_perp_lbfgs(
        self,
        img: Atoms,
        tau: np.ndarray,
        max_iter: int,
        gtol: float,
        init_ef: Optional[Tuple[float, np.ndarray]] = None,
    ) -> Tuple[float, np.ndarray]:
        masses = to_numpy_f64(img.get_masses())
        tau3N = self._normalize_tau3N(tau, len(img))
        proj = lambda v: v - float(np.dot(v, tau3N)) * tau3N

        def eg(xv):
            img.set_positions(xv.reshape(-1, 3))
            E, F = energy_forces_single(img.calc, img)
            return float(E), F, proj(-project_out_rigidbody_forces(F, xv.reshape(-1, 3), masses).reshape(-1))

        lb = LBFGSDriver(m=5, curvature=70.0, maxstep=0.1)
        x = to_numpy_f64(img.get_positions()).reshape(-1).copy()
        if init_ef is not None:
            E, F = float(init_ef[0]), to_numpy_f64(init_ef[1])
            g = proj(-project_out_rigidbody_forces(F, x.reshape(-1, 3), masses).reshape(-1))
        else:
            E, F, g = eg(x)
        for _ in range(max_iter):
            if lb.should_stop(g, fmax_th=gtol, frms_th=gtol * 0.5):
                break
            x_new = x + lb.step_limit(proj(lb.two_loop(g)))
            E_new, F_new, g_new = eg(x_new)
            lb.update(x_new - x, g_new - g)
            x, E, F, g = x_new, E_new, F_new, g_new
        img.set_positions(x.reshape(-1, 3))
        img.info["_gsm_energy"] = float(E)
        return float(E), F

    def _predict_and_relax_one(self, last_img: Atoms, dir_vec: np.ndarray, E_last: float, label: str) -> Tuple[Atoms, float, float]:
        p = self.params
        masses = to_numpy_f64(last_img.get_masses())
        pos_last = to_numpy_f64(last_img.get_positions())
        tau3N = self._normalize_tau3N(dir_vec, len(last_img))
        dir_mat = tau3N.reshape(-1, 3)
        ds = p.grow_step
        while True:
            trial = self._copy_with_inherit(last_img)
            trial.set_positions(pos_last + ds * dir_mat)
            E_pred, Fraw = energy_forces_single(trial.calc, trial)
            Frb = project_out_rigidbody_forces(Fraw, to_numpy_f64(trial.get_positions()), masses).reshape(-1)
            maxF_pred = float(np.max(np.abs(Frb - float(np.dot(Frb, tau3N)) * tau3N)))
            if ((E_pred - E_last) > p.grow_energy_tol or maxF_pred > 10.0 * p.grow_relax_tol) and ds > p.grow_step_min:
                ds = max(ds * p.grow_backtrack, p.grow_step_min)
                continue
            _, F_rel = self._mini_relax_perp_lbfgs(
                trial, tau3N, max_iter=p.grow_relax_iters, gtol=p.grow_relax_tol, init_ef=(E_pred, Fraw)
            )
            Frb = project_out_rigidbody_forces(to_numpy_f64(F_rel).reshape(-1, 3), to_numpy_f64(trial.get_positions()), masses).reshape(-1)
            return trial, ds, float(np.max(np.abs(Frb - float(np.dot(Frb, tau3N)) * tau3N)))

    def restart_run(self, images: List[Atoms], hei_idx: int, base_prefix: str):
        from .PRFO import PRFO
        ts_guess = copy.deepcopy(images[hei_idx])
        inherit_attrs(images[0], ts_guess)
        prfo = PRFO(output=self.output, atoms=ts_guess)
        ts_opt = prfo.run()
        E_TS = prfo.results["energy"]
        images_ts = list(images); images_ts.insert(hei_idx + 1, ts_opt)
        Es_path, raw_forces = energy_forces_images(images_ts, self.params.batch_size)

        def ew_tan(imgs, Es, i):
            if i == 0 or i == len(imgs) - 1:
                t = to_numpy_f64(imgs[min(i + 1, len(imgs) - 1)].get_positions()) - to_numpy_f64(imgs[max(i - 1, 0)].get_positions())
            else:
                Em, Ei, Ep = Es[i - 1], Es[i], Es[i + 1]
                dm = to_numpy_f64(imgs[i].get_positions()) - to_numpy_f64(imgs[i - 1].get_positions())
                dp = to_numpy_f64(imgs[i + 1].get_positions()) - to_numpy_f64(imgs[i].get_positions())
                t = dp if (Ep >= Ei >= Em) else (dm if (Ep <= Ei <= Em) else dp * abs(Ep - Ei) + dm * abs(Ei - Em))
            tf = t.reshape(-1); n = np.linalg.norm(tf)
            if n < 1e-16:
                u = np.zeros_like(tf); u[0] = 1.0
                return u
            return tf / n

        maxFp_list, rmsFp_list = [], []
        for i, at in enumerate(images_ts):
            if i == hei_idx + 1:
                maxFp_list.append(0.0); rmsFp_list.append(0.0)
            else:
                Frb = project_out_rigidbody_forces(raw_forces[i], to_numpy_f64(at.get_positions()), to_numpy_f64(at.get_masses())).reshape(-1)
                tau = ew_tan(images_ts, Es_path, i)
                fn = np.linalg.norm((Frb - float(np.dot(Frb, tau)) * tau).reshape(-1, 3), axis=1)
                maxFp_list.append(float(np.max(fn))); rmsFp_list.append(float(np.sqrt(np.mean(fn ** 2))))

        ext = ".pdb" if images_ts and images_ts[0].info.get("pdb_template") else ".xyz"
        mep_f, ts_f = base_prefix + "_stringts_mep" + ext, base_prefix + "_stringts_ts" + ext
        write_xyz(mep_f, images_ts, energies=Es_path, forces=raw_forces)
        write_xyz(ts_f, [ts_opt], energies=[E_TS], forces=[prfo.results["forces"]])
        rows = [
            "\n---------------------------------------------------------------\n                    PATH SUMMARY FOR String-TS             \n---------------------------------------------------------------\n",
            "All forces in Eh/Angstrom. Global forces for TS.\n\nImage     E(Eh)   dE(kcal/mol)  max(|Fp|)  RMS(Fp)\n",
        ]
        for i, E in enumerate(Es_path):
            dE = (E - Es_path[0]) * 627.509
            if i == hei_idx:
                rows.append(f"{i:4d} {E:12.5f} {dE:11.2f} {maxFp_list[i]:11.5f} {rmsFp_list[i]:10.5f} <= CI\n")
            elif i == hei_idx + 1:
                rows.append(f"  TS {E:12.5f} {dE:11.2f} {0.0:11.5f} {0.0:10.5f} <= TS\n")
            else:
                rows.append(f"{i:4d} {E:12.5f} {dE:11.2f} {maxFp_list[i]:11.5f} {rmsFp_list[i]:10.5f}\n")
        rows.extend(["\n-----------------------------------------\n  REFINED TS STRUCTURE (ANGSTROEM)\n-----------------------------------------\n",
                     atoms_to_xyz_block(ts_opt), f"\nWrote STRING-TS MEP to: {mep_f}\nWrote TS structure to:  {ts_f}\n"])
        log_info(rows, self.output)
        self.results = {"images": images_ts, "energy": np.asarray(Es_path), "forces": raw_forces,
                        "iterations": prfo.results["iterations"], "converged": prfo.results["converged"]}

    def run(self):
        p = self.params
        ep_E, ep_F = energy_forces_images([self.atoms_R, self.atoms_P], p.batch_size)
        fstats = lambda F: (float(np.max(np.linalg.norm(F, axis=1))), float(np.sqrt(np.mean(np.linalg.norm(F, axis=1) ** 2))))
        maxFR, rmsFR = fstats(ep_F[0]); maxFP, rmsFP = fstats(ep_F[1])
        log_info([
            "\nProperties of fixed STRING end points:\n               Reactant:\n",
            f"                         E               ....   {ep_E[0]: .6f} Eh\n                         RMS(F)          ....   {rmsFR: .6f} Eh/Angstrom\n                         MAX(|F|)        ....   {maxFR: .6f} Eh/Angstrom\n",
            "               Product:\n",
            f"                         E               ....   {ep_E[1]: .6f} Eh\n                         RMS(F)          ....   {rmsFP: .6f} Eh/Angstrom\n                         MAX(|F|)        ....   {maxFP: .6f} Eh/Angstrom\n",
        ], self.output)

        R = to_numpy_f64(self.atoms_R.get_positions())
        P_al, rmsd, _, _ = kabsch_align(R, to_numpy_f64(self.atoms_P.get_positions()))
        self.atoms_P.set_positions(P_al)
        log_info([f"\nAlignment done. RMSD: {rmsd:.6f} (Angstrom)\n"], self.output)
        base, _ = os.path.splitext(self.output)
        if self.input_images is not None:
            return self._finish_path(self.input_images, base)

        L, R_ = [self._copy_with_inherit(self.atoms_R)], [self._copy_with_inherit(self.atoms_P)]
        L[0].info["_gsm_energy"] = float(ep_E[0])
        R_[0].info["_gsm_energy"] = float(ep_E[1])
        d_RP = self._normalize_tau3N(P_al - R, len(self.atoms_R))
        newL, _, _ = self._predict_and_relax_one(L[-1], d_RP, float(ep_E[0]), "L")
        L.append(newL)
        newR, _, _ = self._predict_and_relax_one(R_[-1], -d_RP, float(ep_E[1]), "R")
        R_.append(newR)

        def _cached_energy(img: Atoms) -> float:
            e = img.info.get("_gsm_energy")
            if e is not None:
                return float(e)
            val = float(img.get_potential_energy(force_consistent=True))
            img.info["_gsm_energy"] = val
            return val

        log_info(["\nStarting GSM growth (two-ended, adaptive):\n",
                  "GrowIter   d_min(Ang)      thr   |L|  |R|   dsL    dsR   max|F_perp|_L  max|F_perp|_R\n"], self.output)
        dmin_tol, near_cut, inc_streak = 0.05, 2.0, 0

        def ew_tan_end(chain):
            if len(chain) < 2:
                return None
            v = (to_numpy_f64(chain[-1].get_positions()) - to_numpy_f64(chain[-2].get_positions())).reshape(-1)
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-14:
                return None
            return v / nrm

        def try_side(chain, other_end, dir3, label, d_old, base_step):
            p.grow_step = max(0.1 * d_old, p.grow_step_min) if d_old < near_cut else base_step
            e_end = _cached_energy(chain[-1])
            for r in range(4):
                cand, ds_t, fp_t = self._predict_and_relax_one(chain[-1], dir3, e_end, label)
                if self._min_image_distance(cand, other_end) <= d_old * (1.0 + dmin_tol) or ds_t <= p.grow_step_min or r == 3:
                    return cand, ds_t, fp_t
                p.grow_step = max(p.grow_step * p.grow_backtrack, p.grow_step_min)
            return cand, ds_t, fp_t

        it = 0
        while it < p.max_iter_grow:
            d_old = self._min_image_distance(L[-1], R_[-1])
            grow_L = (len(L) - len(R_)) <= p.pause_imbalance
            grow_R = (len(R_) - len(L)) <= p.pause_imbalance
            if p.refine_end_every > 0 and it > 0 and it % p.refine_end_every == 0:
                for chain in (L, R_):
                    t3 = ew_tan_end(chain)
                    if t3 is not None:
                        self._mini_relax_perp_lbfgs(chain[-1], t3, max_iter=p.grow_relax_iters, gtol=p.grow_relax_tol)

            connL3 = self._normalize_tau3N(to_numpy_f64(R_[-1].get_positions()) - to_numpy_f64(L[-1].get_positions()), len(L[-1]))
            connR3 = -connL3
            tL_end, tR_end = ew_tan_end(L), ew_tan_end(R_)
            tauL3 = tL_end if tL_end is not None else connL3
            tauR3 = tR_end if tR_end is not None else connR3
            beta = max(p.guide_conn_min, max(0.0, 1.0 - d_old / p.guide_d_switch))
            dirL3 = self._normalize_tau3N((1.0 - beta) * tauL3 + beta * connL3, len(L[-1]))
            dirR3 = self._normalize_tau3N((1.0 - beta) * tauR3 + beta * connR3, len(R_[-1]))

            saved = p.grow_step
            candL, dsL, fpL = try_side(L, R_[-1], dirL3, "L", d_old, saved) if (grow_L and len(L) >= 2) else (None, 0.0, 0.0)
            candR, dsR, fpR = try_side(R_, L[-1], dirR3, "R", d_old, saved) if (grow_R and len(R_) >= 2) else (None, 0.0, 0.0)
            p.grow_step = saved

            def _best_opt(cL, cR):
                opts = ([("L", self._min_image_distance(cL, R_[-1]))] if cL is not None else []) + \
                       ([("R", self._min_image_distance(L[-1], cR))] if cR is not None else []) + \
                       ([("BOTH", self._min_image_distance(cL, cR))] if cL is not None and cR is not None else [])
                return min(opts, key=lambda x: x[1]) if opts else None

            chosen = _best_opt(candL, candR)
            if chosen is None:
                log_info(["\nNo feasible growth candidates; stopping growth.\n"], self.output)
                break

            if chosen[1] > d_old * (1.0 + dmin_tol):
                improved = False
                for _ in range(3):
                    p.grow_step = max(p.grow_step * 0.5, p.grow_step_min)
                    if grow_L and len(L) >= 2:
                        tL, dL, fL = self._predict_and_relax_one(L[-1], dirL3, _cached_energy(L[-1]), "L")
                        if self._min_image_distance(tL, R_[-1]) <= d_old * (1.0 + dmin_tol):
                            candL, dsL, fpL = tL, dL, fL
                    if grow_R and len(R_) >= 2:
                        tR, dR, fR = self._predict_and_relax_one(R_[-1], dirR3, _cached_energy(R_[-1]), "R")
                        if self._min_image_distance(L[-1], tR) <= d_old * (1.0 + dmin_tol):
                            candR, dsR, fpR = tR, dR, fR
                    c_try = _best_opt(candL, candR)
                    if c_try and c_try[1] <= d_old * (1.0 + dmin_tol):
                        chosen, improved = c_try, True
                        break
                p.grow_step = saved
                if not improved:
                    inc_streak += 1
                    if inc_streak >= p.guide_inc_trigger:
                        inc_streak = 0
                        pull = max(p.grow_step_min, min(0.15 * d_old, 0.5))
                        for ch, cdir in ((L, connL3), (R_, connR3)):
                            self._endpoint_direct_step(ch[-1], cdir, pull)
                            self._mini_relax_perp_lbfgs(ch[-1], cdir, max_iter=p.grow_relax_iters, gtol=p.grow_relax_tol)
                            if len(ch) >= 2:
                                align_path_inplace(ch[-2:], mode="chain")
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

            if chosen[0] in ("L", "BOTH"): L.append(candL)
            if chosen[0] in ("R", "BOTH"): R_.append(candR)
            if len(L) >= 3: align_path_inplace(L[-3:], mode="chain")
            if len(R_) >= 3: align_path_inplace(R_[-3:], mode="chain")
            d_min = self._min_image_distance(L[-1], R_[-1])
            if it % p.log_every == 0:
                log_info([f"{it:>8d} {d_min:12.4f} {p.merge_threshold:7.3f} {len(L):5d} {len(R_):5d} {dsL:6.3f} {dsR:6.3f} {fpL:13.5f} {fpR:13.5f}\n"], self.output)
            if d_min <= p.merge_threshold:
                break
            it += 1

        if it == p.max_iter_grow:
            log_info(["\nGSM growth reached maximum iterations; proceeding to merge.\n"], self.output)

        path = list(L) + list(reversed(R_[:-1]))
        images = [self._copy_with_inherit(L[0]) for _ in range(p.n_images - 1)] + [self._copy_with_inherit(R_[0])]
        X = [to_numpy_f64(img.get_positions()) for img in path]
        s = np.concatenate(([0.0], np.cumsum([np.linalg.norm(X[i] - X[i - 1]) for i in range(1, len(X))])))
        if s[-1] < 1e-15:
            for img in images[1:-1]:
                img.set_positions(X[0])
        else:
            for k, sk in enumerate(np.linspace(0.0, s[-1], p.n_images)[1:-1], start=1):
                j = int(np.clip(np.searchsorted(s, sk) - 1, 0, len(X) - 2))
                lam = 0.0 if (s[j + 1] - s[j] < 1e-16) else (sk - s[j]) / (s[j + 1] - s[j])
                images[k].set_positions((1.0 - lam) * X[j] + lam * X[j + 1])
        return self._finish_path(images, base)

    def _finish_path(self, images, base):
        for img in images:
            if img.calc is None:
                img.calc = self.atoms_R.calc
        align_path_inplace(images, mode="chain")
        linear_reparam(images)
        ext = ".pdb" if images and images[0].info.get("pdb_template") else ".xyz"
        grow_f, mep_f, hei_f = base + "_gsm_grow_final" + ext, base + "_gsm_mep" + ext, base + "_gsm_hei" + ext
        Es, raw_f = energy_forces_images(images, self.params.batch_size)
        hei = max(range(1, len(images) - 1), key=lambda i: Es[i]) if len(images) > 2 else 0
        write_xyz(grow_f, images, energies=Es, forces=raw_f)
        write_xyz(mep_f, images, energies=Es, forces=raw_f)
        write_xyz(hei_f, [images[hei]], energies=[Es[hei]], forces=[raw_f[hei]])
        log_info([f"\nWrote GSM grow-final path to: {grow_f}\nWrote GSM MEP (equal-arc) to: {mep_f}\nWrote HEI to:                 {hei_f}\n"], self.output)
        self.restart_run(images, hei, base)
        return self.results["images"]
