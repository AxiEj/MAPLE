# -*- coding: utf-8 -*-
"""Shared base class and utilities for mass-weighted IRC integrators (EulerPC, HPC, GS, LQA)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms

from ...jobABC import JobABC
from .logger import log_error, log_info

BOHR_TO_ANG = 0.529177210903
KCAL_PER_EH = 627.509474


def to_f64(x):
    """Convert input to float64 numpy array or scalar."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64, copy=False)
    except Exception:
        pass
    if np.isscalar(x):
        return float(x)
    return np.asarray(x, dtype=np.float64)


def v1(x, n: Optional[int] = None) -> np.ndarray:
    v = to_f64(x).reshape(-1)
    if n is not None and v.size != n:
        raise ValueError(f"Expected size {n}, got {v.size}")
    return v


def masses_D(atoms: Atoms) -> np.ndarray:
    """Diagonal scaling D = 1/sqrt(m_i) (3N,): q_mw = q_cart / D, H_mw = D H_cart D."""
    m = to_f64(atoms.get_masses())
    m = np.where(m > 0.0, m, 1.0)
    return v1(1.0 / np.sqrt(np.repeat(m, 3)))


def write_xyz(path: str, atoms_list: List[Atoms], energies: Optional[List[float]] = None):
    with open(path, "w") as f:
        for i, at in enumerate(atoms_list):
            pos = at.get_positions()
            symbols = at.get_chemical_symbols()
            f.write(f"{len(symbols)}\n")
            if energies is not None and i < len(energies):
                f.write(f"Image {i}  Energy = {energies[i]:.10f}\n")
            else:
                f.write(f"Image {i}\n")
            for s, (x, y, z) in zip(symbols, pos):
                f.write(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n")


def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def _unit(v: np.ndarray, eps: float = 1e-16) -> np.ndarray:
    n = _norm(v)
    return np.zeros_like(v) if n < eps else v / n


def _taylor_energy(energy: float, gradient: np.ndarray, hessian: np.ndarray, step: np.ndarray) -> float:
    return float(energy + step @ gradient + 0.5 * step @ hessian @ step)


def _taylor_grad(gradient: np.ndarray, hessian: np.ndarray, step: np.ndarray) -> np.ndarray:
    return gradient + hessian @ step


class DWI:
    """Distance-weighted interpolation (DWI) of a local quadratic PES (maxlen=2)."""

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
        n1p, n2p = n1 ** self.n, n2 ** self.n
        denom = n1p + n2p
        if denom <= 0.0:
            raise RuntimeError("DWI interpolation denominator is zero.")
        w1, w2 = n2p / denom, n1p / denom
        e1, e2 = self.energies
        g1, g2 = self.gradients
        h1, h2 = self.hessians
        t1, t2 = _taylor_energy(e1, g1, h1, dx1), _taylor_energy(e2, g2, h2, dx2)
        e_dwi = w1 * t1 + w2 * t2
        if not gradient:
            return e_dwi
        t1g, t2g = _taylor_grad(g1, h1, dx1), _taylor_grad(g2, h2, dx2)
        n_2 = self.n // 2
        dn1 = 2 * n_2 * (n1 ** (2 * n_2 - 2)) * dx1
        dn2 = 2 * n_2 * (n2 ** (2 * n_2 - 2)) * dx2
        w1g = (dn2 * n1p - dn1 * n2p) / (denom ** 2)
        g_dwi = w1g * t1 + w1 * t1g - w1g * t2 + w2 * t2g
        return e_dwi, g_dwi


@dataclass
class _IRCBaseParams:
    target_mode: int = 1
    step_length_bohr: float = 0.10
    max_steps: int = 50
    hessian_recalc: Optional[int] = None
    hessian_update: str = "bofill"
    f_max_th: float = 2e-3
    f_rms_th: float = 5e-4
    print_each: bool = True
    write_traj: bool = True


class _IRCBase(JobABC):
    """Shared IRC runner for EulerPC, HPC, GS, and LQA."""

    _METHOD_LABEL: str = "IRC"
    _PARAMS_KEYS: Tuple[str, ...] = ("irc",)
    _PARAMS_CLS = _IRCBaseParams

    def __init__(self, atoms: Atoms, output: str, params=None, paras: Optional[dict] = None):
        super().__init__(output)
        self.atoms = atoms
        self.p = params if params is not None else self._PARAMS_CLS()
        if isinstance(paras, dict):
            low = {k.lower(): v for k, v in paras.items()}
            sub = next((low[k] for k in self._PARAMS_KEYS if k in low and isinstance(low[k], dict)), low)
            aliases = {
                "sd_len_bohr": "step_length_bohr",
                "steplength_bohr": "step_length_bohr",
                "max_points": "max_steps",
                "tol_maxf": "f_max_th",
                "tol_rmsf": "f_rms_th",
            }
            for k, v in {kk.lower(): vv for kk, vv in sub.items()}.items():
                attr = aliases.get(k, k)
                if hasattr(self.p, attr):
                    setattr(self.p, attr, v)

        self._D: Optional[np.ndarray] = None
        self._step_len_mw: float = float(self.p.step_length_bohr * BOHR_TO_ANG)
        self._step_len_umw: float = float(self.p.step_length_bohr * BOHR_TO_ANG)
        self.mw_coords: Optional[np.ndarray] = None
        self.mw_hessian: Optional[np.ndarray] = None
        self.prev_coords: Optional[np.ndarray] = None
        self.prev_grad: Optional[np.ndarray] = None
        self.micro_counter: int = 0
        self._dwi: Optional[DWI] = None

    def run(self) -> Dict[str, Any]:
        lbl = self._METHOD_LABEL
        self._D = masses_D(self.atoms)
        self._step_len_mw = float(self.p.step_length_bohr * BOHR_TO_ANG)
        self._step_len_umw = float(self.p.step_length_bohr * BOHR_TO_ANG)

        H_cart_ts = self._get_hessian_cart()
        H_mw_ts = (self._D[:, None] * H_cart_ts) * self._D[None, :]
        w, V = np.linalg.eigh(H_mw_ts)

        neg_idx = np.where(w < 0.0)[0]
        if len(neg_idx) == 0:
            log_error([f"[ERROR] {lbl}: No negative eigenvalues found — starting geometry is not a saddle point.\n"], self.output)
            raise RuntimeError(f"{lbl}: no negative eigenvalues at TS.")
        if len(neg_idx) < self.p.target_mode:
            log_error([f"[ERROR] {lbl}: Requested mode {self.p.target_mode}, but only {len(neg_idx)} negative modes found.\n"], self.output)
            raise RuntimeError(f"{lbl}: requested negative mode does not exist.")

        sorted_neg = neg_idx[np.argsort(w[neg_idx])]
        idx = sorted_neg[self.p.target_mode - 1]
        eigval, v_neg_mw = w[idx], V[:, idx]
        log_info([f"\n[INFO] {lbl}: Selected negative eigenmode #{self.p.target_mode} with λ = {eigval:.6e} (MW basis)\n"], self.output)

        E_ts = float(self.atoms.get_potential_energy(force_consistent=True))
        R_ts_cart = self.atoms.get_positions().copy().reshape(-1)
        forward_log = self._one_side(forward=True, sign=+1.0, q_ts_cart=R_ts_cart, v_neg_mw=v_neg_mw, E_ts=E_ts)
        backward_log = self._one_side(forward=False, sign=-1.0, q_ts_cart=R_ts_cart, v_neg_mw=v_neg_mw, E_ts=E_ts)
        merged = self._merge_and_mark_ts(forward_log, backward_log)
        if self.p.write_traj:
            self._write_trajs(forward_log, backward_log)
        return {"forward": forward_log, "backward": backward_log, "summary": merged}

    # --------------------------- Low-level helpers --------------------------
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
        norm_mw = _norm(g_mw)
        if norm_mw <= 1e-16:
            return min_fact
        return max(min_fact, _norm(self._unweight_grad(g_mw)) / norm_mw)

    def _get_hessian_cart(self) -> np.ndarray:
        H = self.atoms.calc.get_hessian(self.atoms)
        self.log_numerical_hessian_diagnostics(self.atoms.calc)
        H = to_f64(H)
        if H.ndim == 3 and H.shape[0] == 1:
            H = H[0]
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError(f"Hessian must be square 2D, got shape {H.shape}")
        return H

    def _energy_forces_from_mw(self, q_mw: np.ndarray) -> Tuple[float, np.ndarray]:
        self.atoms.set_positions(self._cart_from_mw(q_mw).reshape(-1, 3))
        E = float(self.atoms.get_potential_energy(force_consistent=True))
        F_cart = to_f64(self.atoms.get_forces()).reshape(-1)
        return E, F_cart

    def _gradient_mw_from_forces(self, F_cart: np.ndarray) -> np.ndarray:
        return self._D * (-F_cart.reshape(-1))

    def _update_hessian(self, s: np.ndarray, y: np.ndarray) -> None:
        if str(self.p.hessian_update).lower() == "bofill":
            self.mw_hessian = self._bofill_update(self.mw_hessian, s, y)
        else:
            self.mw_hessian = self._bfgs_update(self.mw_hessian, s, y)

    def _maybe_recalc_or_update_hessian(self, coords: np.ndarray, grad: np.ndarray) -> None:
        recalc = (
            self.p.hessian_recalc is not None
            and self.p.hessian_recalc > 0
            and (self.micro_counter % self.p.hessian_recalc == 0)
        )
        if recalc and self.micro_counter > 0:
            H_cart = self._get_hessian_cart()
            self.mw_hessian = (self._D[:, None] * H_cart) * self._D[None, :]
        elif self.prev_coords is not None and self.prev_grad is not None:
            self._update_hessian(coords - self.prev_coords, grad - self.prev_grad)

    @staticmethod
    def _perp_component(vec: np.ndarray, perp_to: np.ndarray) -> np.ndarray:
        denom = float(np.dot(perp_to, perp_to))
        return np.zeros_like(vec) if denom <= 0.0 else vec - np.dot(perp_to, vec) * perp_to / denom

    @staticmethod
    def _bfgs_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
        ys = float(np.dot(y, s))
        if ys <= 1e-12:
            return H
        Hs = H.dot(s)
        sTHs = float(np.dot(s, Hs))
        if sTHs <= 1e-12:
            return H
        return H + np.outer(y, y) / ys - np.outer(Hs, Hs) / sTHs

    @staticmethod
    def _bofill_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
        z = y - H.dot(s)
        z_dot_s = float(z.dot(s))
        s2 = float(s.dot(s))
        z2 = float(z.dot(z))
        if s2 <= 1e-24 or z2 <= 1e-24:
            return H
        psb = ((np.outer(s, z) + np.outer(z, s)) / s2) - z_dot_s * np.outer(s, s) / (s2 * s2)
        if abs(z_dot_s) <= 1e-24:
            return H + psb
        ms = np.outer(z, z) / z_dot_s
        mix = (z_dot_s * z_dot_s) / (z2 * s2)
        return H + mix * ms + (1.0 - mix) * psb

    @staticmethod
    def _newton_1d(on_sphere, lambda_0: float, maxiter: int = 50, tol: float = 1e-10) -> float:
        lam = float(lambda_0)
        for _ in range(maxiter):
            f = float(on_sphere(lam))
            if abs(f) < tol:
                break
            h = 1e-4 * max(1.0, abs(lam))
            df = (float(on_sphere(lam + h)) - f) / h
            if abs(df) < 1e-16:
                lam *= 0.5
                continue
            lam -= f / df
        return lam

    def _lqa_displacement(self, g_curr: np.ndarray) -> np.ndarray:
        """LQA eigenmode propagation displacement used by both LQA and HPC."""
        g_norm = _norm(g_curr)
        if g_norm < 1e-12:
            return np.zeros_like(g_curr)
        eigvals, eigvecs = np.linalg.eigh(self.mw_hessian)
        mask = np.abs(eigvals) > 1e-8
        if not np.any(mask):
            return np.zeros_like(g_curr)
        eigvals, eigvecs = eigvals[mask], eigvecs[:, mask]
        g_star = eigvecs.T.dot(g_curr)
        dt = self._step_len_mw / (float(self.p.euler_n) * g_norm)
        t, cur_length = dt, 0.0
        for _ in range(int(self.p.euler_n)):
            cur_length += float(np.sqrt(np.sum((g_star ** 2) * np.exp(-2.0 * eigvals * t)))) * dt
            if cur_length >= self._step_len_mw:
                break
            t += dt
        alphas = (np.exp(-eigvals * t) - 1.0) / eigvals
        return eigvecs.dot(alphas * g_star)

    def _corrector_step(self, init_mw: np.ndarray, step_length: float, dwi: DWI) -> np.ndarray:
        """Modified Bulirsch-Stoer (mBS) corrector on DWI PES (EulerPC & HPC)."""
        richardson: Dict[Tuple[int, int], np.ndarray] = {}
        for k in range(int(self.p.mbs_max_k)):
            points = int(self.p.mbs_points) * (2 ** k)
            corr_step = step_length / (points - 1)
            cur_coords = init_mw.copy()
            k_coords: List[np.ndarray] = []
            cur_length = 0.0
            while True:
                k_coords.append(cur_coords.copy())
                if abs(step_length - cur_length) < 0.5 * corr_step:
                    break
                _, gradient = dwi.interpolate(cur_coords, gradient=True)
                grad_norm = _norm(gradient)
                if grad_norm < 1e-12:
                    break
                cur_coords = cur_coords + corr_step * (-gradient / grad_norm)
                cur_length = self._unweight_len(cur_coords - init_mw)
                if len(k_coords) > 1 and _norm(cur_coords - k_coords[-2]) <= corr_step:
                    return k_coords[-2]
            richardson[(k, 0)] = cur_coords
            for j in range(1, k + 1):
                richardson[(k, j)] = ((2 ** j) * richardson[(k, j - 1)] - richardson[(k - 1, j - 1)]) / (2 ** j - 1)
            if k > 0:
                err = float(np.sqrt(np.mean((richardson[(k, k)] - richardson[(k, k - 1)]) ** 2)))
                if err <= float(self.p.mbs_tol):
                    break
        else:
            raise RuntimeError("mBS Richardson extrapolation did not converge.")
        return richardson[(k, k)]

    # --------------------------- Merge, Trajs & Printing --------------------
    def _merge_and_mark_ts(self, f: Dict, b: Dict) -> Dict:
        lbl = self._METHOD_LABEL
        fR, bR = f["records"], b["records"]
        if not fR or not bR:
            log_error([f"[ERROR] {lbl}: One path side is empty.\n"], self.output)
            raise RuntimeError(f"{lbl}: one path side is empty.")
        Ef_end, Eb_end = fR[-1]["E"], bR[-1]["E"]
        first, second = (fR, bR) if Ef_end <= Eb_end else (bR, fR)
        merged = list(reversed(first)) + list(second)
        ts_idx = int(np.argmax([rec["E"] for rec in merged]))
        E_ref = float(min(Ef_end, Eb_end))

        log_info([
            "\n---------------------------------------------------------------\n",
            f"                       {lbl} PATH SUMMARY           \n",
            "---------------------------------------------------------------\n",
            "All forces are in Eh/Å.\n\n",
            "Step        E(Eh)      dE(kcal/mol)  max(|G|)   RMS(G) \n",
        ], self.output)

        rows = []
        for i, rec in enumerate(merged, start=1):
            dE_kcal = (rec["E"] - E_ref) * KCAL_PER_EH
            line = f"{i:4d}  {rec['E']:14.6f}  {dE_kcal:12.6f}    {rec['maxG']:8.6f}  {rec['rmsG']:8.6f}"
            if i - 1 == ts_idx:
                line += " <= TS"
            rows.append(line + "\n")
        log_info(rows, self.output)
        return {"E_ref": E_ref, "ts_index": ts_idx + 1, "merged_rows": rows}

    def _write_trajs(self, f: Dict, b: Dict):
        lbl = self._METHOD_LABEL
        base, _ = os.path.splitext(self.output)
        full_path, fwd_path, bwd_path = base + "_full.xyz", base + "_forward.xyz", base + "_backward.xyz"

        def _atoms_from(recs):
            ats, es = [], []
            for rec in recs:
                a = self.atoms.copy()
                a.set_positions(rec["x"])
                ats.append(a)
                es.append(rec["E"])
            return ats, es

        f_atoms, f_E = _atoms_from(f["records"])
        b_atoms, b_E = _atoms_from(b["records"])
        write_xyz(fwd_path, f_atoms, f_E)
        write_xyz(bwd_path, b_atoms, b_E)
        write_xyz(full_path, f_atoms + b_atoms, f_E + b_E)
        log_info([
            f"\n[INFO] {lbl} forward trajectory written to: {fwd_path}\n",
            f"[INFO] {lbl} backward trajectory written to: {bwd_path}\n",
            f"[INFO] {lbl} full trajectory written to: {full_path}\n",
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
            f"                      ***       THE {self._METHOD_LABEL} HAS CONVERGED        ***\n",
            "                      *************************************************\n\n",
        ], self.output)
