# -*- coding: utf-8 -*-
"""Shared IRC base class, DWI surface interpolator, and mBS corrector."""
from collections import deque
from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms

from maple.function.calculator._batch import energy_forces_single, hessian_single
from ..._shared import (
    BOHR_TO_ANG,
    KCAL_PER_EH,
    bfgs_update,
    bofill_update,
    log_error,
    log_info,
    masses_D,
    newton_1d,
    norm as _norm,
    to_f64,
    unit as _unit,
    v1,
    write_xyz,
)

__all__ = [
    "BOHR_TO_ANG", "KCAL_PER_EH", "to_f64", "v1", "masses_D", "write_xyz",
    "_norm", "_unit", "DWI", "IRCBaseParams", "IRCBase",
]


def _taylor_energy(energy: float, gradient: np.ndarray, hessian: np.ndarray, step: np.ndarray) -> float:
    return float(energy + step @ gradient + 0.5 * step @ hessian @ step)


def _taylor_grad(gradient: np.ndarray, hessian: np.ndarray, step: np.ndarray) -> np.ndarray:
    return gradient + hessian @ step


class DWI:
    """Distance-weighted interpolation (DWI) of a local quadratic PES from the last 2 points."""

    def __init__(self, n: int = 4, maxlen: int = 2):
        self.n = int(n)
        if self.n <= 0 or (self.n % 2) != 0:
            raise ValueError("DWI n must be a positive even integer.")
        self.maxlen = int(maxlen)
        if self.maxlen != 2:
            raise ValueError("DWI currently supports maxlen=2 only.")
        self.coords = deque(maxlen=self.maxlen)
        self.energies = deque(maxlen=self.maxlen)
        self.gradients = deque(maxlen=self.maxlen)
        self.hessians = deque(maxlen=self.maxlen)

    def update(self, coords: np.ndarray, energy: float, gradient: np.ndarray, hessian: np.ndarray) -> None:
        self.coords.append(coords)
        self.energies.append(float(energy))
        self.gradients.append(gradient)
        self.hessians.append(hessian)

    def interpolate(self, at_coords: np.ndarray, gradient: bool = False):
        if len(self.coords) < 2:
            raise RuntimeError("DWI requires two points before interpolation.")
        c1, c2 = self.coords
        dx1, dx2 = at_coords - c1, at_coords - c2
        n1, n2 = _norm(dx1), _norm(dx2)
        d1, d2 = n1 ** self.n, n2 ** self.n
        denom = d1 + d2
        if denom <= 0.0:
            raise RuntimeError("DWI interpolation denominator is zero.")
        w1, w2 = d2 / denom, d1 / denom
        (e1, e2), (g1, g2), (h1, h2) = self.energies, self.gradients, self.hessians
        t1, t2 = _taylor_energy(e1, g1, h1, dx1), _taylor_energy(e2, g2, h2, dx2)
        e_dwi = w1 * t1 + w2 * t2
        if not gradient:
            return e_dwi
        t1_g, t2_g = _taylor_grad(g1, h1, dx1), _taylor_grad(g2, h2, dx2)
        n_2 = self.n // 2
        g_d1 = 2 * n_2 * (n1 ** (2 * n_2 - 2)) * dx1
        g_d2 = 2 * n_2 * (n2 ** (2 * n_2 - 2)) * dx2
        w1_g = (g_d2 * d1 - g_d1 * d2) / (denom ** 2)
        return e_dwi, w1_g * (t1 - t2) + w1 * t1_g + w2 * t2_g


@dataclass
class IRCBaseParams:
    target_mode: int = 1
    step_length_bohr: float = 0.10
    max_steps: int = 50
    hessian_recalc: Optional[int] = None
    hessian_update: str = "bofill"
    f_max_th: float = 2e-3
    f_rms_th: float = 5e-4
    print_each: bool = True
    write_traj: bool = True
    batch_size: Optional[int] = None


_COMMON_ALIASES = {
    "sd_len_bohr": "step_length_bohr",
    "steplength_bohr": "step_length_bohr",
    "max_points": "max_steps",
    "tol_maxf": "f_max_th",
    "tol_rmsf": "f_rms_th",
}


class IRCBase:
    """Common mass-weighted IRC driver shared by GS, LQA, HPC, and EulerPC."""

    METHOD_NAME = "IRC"
    PARAM_KEYS = ("irc",)
    USES_DWI = False

    def __init__(self, atoms: Atoms, output: str, params=None, paras: Optional[dict] = None):
        self.atoms = atoms
        self.output = output
        self.p = params if params is not None else self._default_params()
        if isinstance(paras, dict):
            low = {k.lower(): v for k, v in paras.items()}
            sub = next((low[k] for k in self.PARAM_KEYS if k in low and isinstance(low[k], dict)), low)
            for k, v in ((kk.lower(), vv) for kk, vv in sub.items()):
                attr = _COMMON_ALIASES.get(k, k)
                if hasattr(self.p, attr):
                    setattr(self.p, attr, v)
        self._D: Optional[np.ndarray] = None
        self._step_len_mw: float = float(self.p.step_length_bohr * BOHR_TO_ANG)
        self._step_len_umw: float = self._step_len_mw
        self.mw_coords: Optional[np.ndarray] = None
        self.mw_hessian: Optional[np.ndarray] = None
        self.prev_coords: Optional[np.ndarray] = None
        self.prev_grad: Optional[np.ndarray] = None
        self.micro_counter: int = 0
        self._dwi: Optional[DWI] = None
        self._ef_cache = None

    def _default_params(self):
        return IRCBaseParams()

    def run(self) -> Dict[str, any]:
        tag = f"{self.METHOD_NAME}-IRC"
        self._ef_cache = None
        self._D = masses_D(self.atoms)
        self._step_len_mw = float(self.p.step_length_bohr * BOHR_TO_ANG)
        self._step_len_umw = self._step_len_mw

        H_cart_ts = self._get_hessian_cart()
        w, V = np.linalg.eigh((self._D[:, None] * H_cart_ts) * self._D[None, :])
        neg_idx = np.where(w < 0.0)[0]
        if len(neg_idx) == 0:
            log_error([f"[ERROR] {tag}: No negative eigenvalues found — starting geometry is not a saddle point.\n"], self.output)
            raise RuntimeError(f"{tag}: no negative eigenvalues at TS.")
        if len(neg_idx) < self.p.target_mode:
            log_error([f"[ERROR] {tag}: Requested mode {self.p.target_mode}, but only {len(neg_idx)} negative modes found.\n"], self.output)
            raise RuntimeError(f"{tag}: requested negative mode does not exist.")

        idx = neg_idx[np.argsort(w[neg_idx])][self.p.target_mode - 1]
        v_neg_mw = V[:, idx]
        log_info([f"\n[INFO] {tag}: Selected negative eigenmode #{self.p.target_mode} with λ = {w[idx]:.6e} (MW basis)\n"], self.output)

        if self.USES_DWI:
            E_ts, F_ts_cart = energy_forces_single(self.atoms.calc, self.atoms)
        else:
            E_ts, F_ts_cart = float(self.atoms.get_potential_energy(force_consistent=True)), None
        R_ts_cart = self.atoms.get_positions().copy().reshape(-1)

        fwd = self._one_side(True, +1.0, R_ts_cart, v_neg_mw, E_ts, H_cart_ts=H_cart_ts, F_ts_cart=F_ts_cart)
        bwd = self._one_side(False, -1.0, R_ts_cart, v_neg_mw, E_ts, H_cart_ts=H_cart_ts, F_ts_cart=F_ts_cart)
        merged = self._merge_and_mark_ts(fwd, bwd)
        if self.p.write_traj:
            self._write_trajs(fwd, bwd)
        return {"forward": fwd, "backward": bwd, "summary": merged}

    def _cart_from_mw(self, q_mw: np.ndarray) -> np.ndarray:
        return (q_mw * self._D).reshape(-1)

    def _mw_from_cart(self, q_cart: np.ndarray) -> np.ndarray:
        return (q_cart / self._D).reshape(-1)

    def _unweight_len(self, dq_mw: np.ndarray) -> float:
        return _norm(dq_mw * self._D)

    def _scale_mw_step(self, direction_mw: np.ndarray, step_umw: float) -> np.ndarray:
        denom = self._unweight_len(direction_mw)
        return np.zeros_like(direction_mw) if denom <= 1e-16 else direction_mw * (step_umw / denom)

    def _unweight_grad(self, g_mw: np.ndarray) -> np.ndarray:
        return g_mw / self._D

    def _get_conv_fact(self, g_mw: np.ndarray, min_fact: float = 2.0) -> float:
        n_mw = _norm(g_mw)
        return min_fact if n_mw <= 1e-16 else max(min_fact, _norm(self._unweight_grad(g_mw)) / n_mw)

    def _get_hessian_cart(self) -> np.ndarray:
        H = to_f64(hessian_single(self.atoms.calc, self.atoms, self.p.batch_size))
        if H.ndim == 3 and H.shape[0] == 1:
            H = H[0]
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError(f"Hessian must be square 2D, got shape {H.shape}")
        return H

    def _energy_forces_from_mw(self, q_mw: np.ndarray) -> Tuple[float, np.ndarray]:
        cached = self._ef_cache
        cart = self._cart_from_mw(q_mw).reshape(-1, 3)
        if cached is not None and np.array_equal(q_mw, cached[0]):
            if not np.array_equal(self.atoms.positions, cart):
                self.atoms.set_positions(cart)
            return cached[1], cached[2].copy()
        self.atoms.set_positions(cart)
        E, F = energy_forces_single(self.atoms.calc, self.atoms)
        F_arr = to_f64(F).reshape(-1)
        self._ef_cache = (q_mw.copy(), E, F_arr)
        return E, F_arr.copy()

    def _gradient_mw_from_forces(self, F_cart: np.ndarray) -> np.ndarray:
        return self._D * (-F_cart.reshape(-1))

    @staticmethod
    def _perp_component(vec: np.ndarray, perp_to: np.ndarray) -> np.ndarray:
        denom = float(np.dot(perp_to, perp_to))
        return np.zeros_like(vec) if denom <= 0.0 else vec - np.dot(perp_to, vec) * perp_to / denom

    _bfgs_update = staticmethod(bfgs_update)
    _bofill_update = staticmethod(bofill_update)
    _newton_1d = staticmethod(newton_1d)

    def _update_hessian(self, s: np.ndarray, y: np.ndarray) -> None:
        if str(self.p.hessian_update).lower() == "bofill":
            self.mw_hessian = self._bofill_update(self.mw_hessian, s, y)
        else:
            self.mw_hessian = self._bfgs_update(self.mw_hessian, s, y)

    def _refresh_hessian(self, coords_curr: np.ndarray, g_curr: np.ndarray) -> None:
        recalc = self.p.hessian_recalc and self.p.hessian_recalc > 0 and (self.micro_counter % self.p.hessian_recalc == 0)
        if recalc and self.micro_counter > 0:
            H_cart = self._get_hessian_cart()
            self.mw_hessian = (self._D[:, None] * H_cart) * self._D[None, :]
        elif self.prev_coords is not None and self.prev_grad is not None:
            self._update_hessian(coords_curr - self.prev_coords, g_curr - self.prev_grad)

    def _lqa_step(self, g_curr: np.ndarray) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(self.mw_hessian)
        mask = np.abs(eigvals) > 1e-8
        if not np.any(mask):
            return np.zeros_like(g_curr)
        eigvals, eigvecs = eigvals[mask], eigvecs[:, mask]
        g_star = eigvecs.T @ g_curr
        g_norm = _norm(g_curr)
        if g_norm < 1e-12:
            return np.zeros_like(g_curr)
        dt = self._step_len_mw / (float(self.p.euler_n) * g_norm)
        t, cur_len = dt, 0.0
        g_sq = g_star ** 2
        for _ in range(int(self.p.euler_n)):
            cur_len += np.sqrt(np.sum(g_sq * np.exp(-2.0 * eigvals * t))) * dt
            if cur_len >= self._step_len_mw:
                break
            t += dt
        return eigvecs @ (((np.exp(-eigvals * t) - 1.0) / eigvals) * g_star)

    def _corrector_step(self, init_mw: np.ndarray, step_length: float, dwi: DWI) -> np.ndarray:
        richardson: Dict[Tuple[int, int], np.ndarray] = {}
        for k in range(int(self.p.mbs_max_k)):
            points = int(self.p.mbs_points) * (2 ** k)
            corr_step = step_length / (points - 1)
            cur = init_mw.copy()
            k_coords: List[np.ndarray] = []
            cur_len = 0.0
            while True:
                k_coords.append(cur.copy())
                if abs(step_length - cur_len) < 0.5 * corr_step:
                    break
                _, grad = dwi.interpolate(cur, gradient=True)
                gn = _norm(grad)
                if gn < 1e-12:
                    break
                cur = cur + corr_step * (-grad / gn)
                cur_len = self._unweight_len(cur - init_mw)
                if len(k_coords) > 1 and _norm(cur - k_coords[-2]) <= corr_step:
                    return k_coords[-2]
            richardson[(k, 0)] = cur
            for j in range(1, k + 1):
                p2 = 2 ** j
                richardson[(k, j)] = (p2 * richardson[(k, j - 1)] - richardson[(k - 1, j - 1)]) / (p2 - 1)
            if k > 0:
                err = float(np.sqrt(np.mean((richardson[(k, k)] - richardson[(k, k - 1)]) ** 2)))
                if err <= float(self.p.mbs_tol):
                    return richardson[(k, k)]
        raise RuntimeError("mBS Richardson extrapolation did not converge.")

    def _record(self, E: float, F: np.ndarray) -> Tuple[dict, float, float]:
        maxF = float(np.max(np.abs(F)))
        rmsF = float(np.sqrt(np.mean(F ** 2)))
        return {"E": E, "forces": F.reshape(-1, 3).copy(), "maxG": maxF, "rmsG": rmsF, "x": self.atoms.get_positions().copy()}, maxF, rmsF

    def _init_side(self, q_ts_cart, v_neg_mw, sign, H_cart_ts=None, F_ts_cart=None):
        self._ef_cache = None
        q_ts_mw = self._mw_from_cart(q_ts_cart)
        v_dir = _unit(v_neg_mw) * sign
        q0_mw = q_ts_mw + self._scale_mw_step(v_dir, 0.5 * self._step_len_mw)
        E0, F0 = self._energy_forces_from_mw(q0_mw)
        g0 = self._gradient_mw_from_forces(F0)
        if self.USES_DWI:
            g_ts = self._gradient_mw_from_forces(F_ts_cart)
            H0_mw = (self._D[:, None] * H_cart_ts.copy()) * self._D[None, :]
            self.mw_hessian = H0_mw
            self._update_hessian(q0_mw - q_ts_mw, g0 - g_ts)
            self._dwi = DWI(n=self.p.dwi_n, maxlen=2)
            self._dwi.update(q0_mw.copy(), E0, g0, self.mw_hessian.copy())
        else:
            H0 = self._get_hessian_cart()
            self.mw_hessian = (self._D[:, None] * H0) * self._D[None, :]
        self.mw_coords = q0_mw.copy()
        self.prev_coords, self.prev_grad, self.micro_counter = None, None, 0
        return E0, F0, g0

    def _one_side(self, forward: bool, sign: float, q_ts_cart: np.ndarray, v_neg_mw: np.ndarray,
                  E_ts: float, H_cart_ts=None, F_ts_cart=None) -> Dict[str, any]:
        p = self.p
        title = f"{'FORWARD' if forward else 'BACKWARD'} {self.METHOD_NAME}-IRC"
        self._print_header(title)
        self._print_conv_thresholds(p.f_max_th, p.f_rms_th)
        E0, F0, _ = self._init_side(q_ts_cart, v_neg_mw, sign, H_cart_ts=H_cart_ts, F_ts_cart=F_ts_cart)
        rec0, maxF0, rmsF0 = self._record(E0, F0)
        if p.print_each:
            self._print_iter_line(0, E0, (E0 - E_ts) * KCAL_PER_EH, maxF0, rmsF0)
        records, converged = [rec0], False

        for it in range(1, p.max_steps + 1):
            self.cur_cycle = it - 1
            self._early_converged = False
            dx, _ = self._micro_step()
            if _norm(dx) <= 1e-12:
                log_info([f"[INFO] {title}: step too small at step {it}, stopping.\n"], self.output)
                break
            E_new, F_new = self._energy_forces_from_mw(self.mw_coords)
            rec, maxF, rmsF = self._record(E_new, F_new)
            if p.print_each:
                self._print_iter_line(it, E_new, (E_new - E_ts) * KCAL_PER_EH, maxF, rmsF)
            records.append(rec)
            if self._early_converged:
                converged = bool(maxF <= p.f_max_th and rmsF <= p.f_rms_th)
                self._print_hurray()
                break
            if maxF <= p.f_max_th and rmsF <= p.f_rms_th:
                converged = True
                self._print_hurray()
                break
        return {"title": title, "records": records, "E_ts": E_ts, "iterations": len(records) - 1, "converged": converged}

    def _merge_and_mark_ts(self, f: Dict, b: Dict) -> Dict:
        tag = f"{self.METHOD_NAME}-IRC"
        fR, bR = f["records"], b["records"]
        if not fR or not bR:
            log_error([f"[ERROR] {tag}: One path side is empty.\n"], self.output)
            raise RuntimeError(f"{tag}: one path side is empty.")
        first, second = (fR, bR) if fR[-1]["E"] <= bR[-1]["E"] else (bR, fR)
        merged = list(reversed(first)) + list(second)
        ts_idx = int(np.argmax([r["E"] for r in merged]))
        E_ref = float(min(fR[-1]["E"], bR[-1]["E"]))
        log_info([
            "\n---------------------------------------------------------------\n",
            f"                       {tag} PATH SUMMARY           \n",
            "---------------------------------------------------------------\n",
            "All forces are in Eh/Å.\n\n",
            "Step        E(Eh)      dE(kcal/mol)  max(|G|)   RMS(G) \n",
        ], self.output)
        rows = []
        for i, r in enumerate(merged, start=1):
            dE = (r["E"] - E_ref) * KCAL_PER_EH
            line = f"{i:4d}  {r['E']:14.6f}  {dE:12.6f}    {r['maxG']:8.6f}  {r['rmsG']:8.6f}"
            if i - 1 == ts_idx:
                line += " <= TS"
            rows.append(line + "\n")
        log_info(rows, self.output)
        return {"E_ref": E_ref, "ts_index": ts_idx + 1, "merged_rows": rows}

    def _write_trajs(self, f: Dict, b: Dict):
        tag = f"{self.METHOD_NAME}-IRC"
        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if self.atoms.info.get("pdb_template") else ".xyz"
        paths = [base + s + ext for s in ("_forward", "_backward", "_full")]
        def _pack(recs):
            ats, es, fs = [], [], []
            for r in recs:
                a = self.atoms.copy()
                a.set_positions(r["x"])
                ats.append(a); es.append(r["E"]); fs.append(r["forces"])
            return ats, es, fs
        f_at, f_E, f_F = _pack(f["records"])
        b_at, b_E, b_F = _pack(b["records"])
        write_xyz(paths[0], f_at, f_E, forces=f_F)
        write_xyz(paths[1], b_at, b_E, forces=b_F)
        write_xyz(paths[2], f_at + b_at, f_E + b_E, forces=f_F + b_F)
        log_info([
            f"\n[INFO] {tag} forward trajectory written to: {paths[0]}\n",
            f"[INFO] {tag} backward trajectory written to: {paths[1]}\n",
            f"[INFO] {tag} full trajectory written to: {paths[2]}\n",
        ], self.output)

    def _print_header(self, title: str):
        log_info([f"\n         {'*' * 61}\n", f"         *{title.center(59)}*\n", f"         {'*' * 61}\n\n"], self.output)

    def _print_conv_thresholds(self, f_max_th: float, f_rms_th: float):
        log_info([
            "Iteration    E(Eh)      dE(kcal/mol)  max(|G|)   RMS(G) \n",
            f"Convergence thresholds                {f_max_th:0.6f}  {f_rms_th:0.6f}\n",
        ], self.output)

    def _print_iter_line(self, i: int, E: float, dE_kcal: float, maxF: float, rmsF: float):
        log_info([f"{i:5d}  {E:14.6f}  {dE_kcal:12.6f}    {maxF:8.6f}  {rmsF:8.6f}\n"], self.output)

    def _print_hurray(self):
        log_info([
            "\n                      *************************************************\n",
            f"                      ***          THE {self.METHOD_NAME}-IRC HAS CONVERGED        ***\n",
            "                      *************************************************\n\n",
        ], self.output)
