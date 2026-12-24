"""Dimer saddle search with minimum-mode rotation and HVP / finite-difference curvature."""
from __future__ import annotations

import math
import os
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from ase import Atoms

from ...jobABC import JobABC
from ._common import to_numpy_f64, vec1d, write_xyz
from .logger import log_info

FloatArray = npt.NDArray[np.float64]


def write_all_images_xyz(filename: str, atoms: Atoms, energy: float | None = None, iteration: int = 0):
    if iteration == 0 and os.path.exists(filename):
        os.remove(filename)
    pos = to_numpy_f64(atoms.get_positions())
    symbols = atoms.get_chemical_symbols()
    with open(filename, "a") as f:
        f.write(f"{len(symbols)}\n")
        f.write(f"Iter {iteration}  Energy = {energy:.10f}\n" if energy is not None else f"Iter {iteration}\n")
        f.writelines(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n" for s, (x, y, z) in zip(symbols, pos))


@dataclass
class DimerParams:
    use_hvp: bool | None = None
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
    dp_max_th: float = 1.8e-3
    dp_rms_th: float = 1.2e-3
    kappa_to_flip: float = 0.0
    max_iter: int = 200
    use_mass_weight: bool = False
    remove_rigid: bool = True
    n_init: str = "random"
    n_given: FloatArray | None = None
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
    for axis in np.eye(3):
        rot = np.cross(r, axis)
        v -= ((v * rot).sum() / ((rot * rot).sum() + 1e-20)) * rot
    return v.reshape(-1)


def _is_finite_real(val: Any) -> bool:
    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, float, np.integer, np.floating))
        and bool(np.isfinite(val))
    )


class Dimer(JobABC):
    """Dimer saddle search with optional HVP (autograd) backend (MAPLE Hartree/Angstrom units)."""

    def __init__(
        self,
        output: str,
        atoms_init: Atoms,
        paras: dict[str, Any] | None = None,
        hvp_fn: Callable[[Atoms, FloatArray], object] | None = None,
    ):
        super().__init__(output)
        self.atoms = atoms_init
        if self.atoms.calc is None:
            raise ValueError("atoms_init must have a working calculator set (atoms.calc).")
        self.calculator: Any = self.atoms.calc
        self.params = self._init_params(DimerParams, paras or {}, ("dimer", "DIMER", "ts"))
        self._validate_params()

        corr = getattr(self.calculator, "solvent_correction", None)
        implicit = corr is not None
        if self.params.use_hvp is True and implicit:
            if not (
                getattr(self.calculator, "analytic_implicit_derivatives_admitted", False) is True
                and getattr(corr, "analytic_task_derivatives_admitted", False) is True
                and callable(getattr(corr, "get_directional_derivatives", None))
            ):
                raise ValueError(
                    "Dimer implicit-solvent HVP requires an admitted solvent "
                    "directional-derivative backend; use use_hvp=false for the "
                    "complete-force finite-difference fallback."
                )

        self.derivative_mode = (
            "finite_difference"
            if self.params.use_hvp is False or (self.params.use_hvp is None and implicit)
            else "hvp"
        )
        if self.derivative_mode == "finite_difference" and self.atoms.constraints:
            raise NotImplementedError(
                "Dimer finite-difference curvature does not yet support ASE constraints; "
                "unconstrained side geometries are required for correct derivatives."
            )
        if self.derivative_mode == "finite_difference":
            supplied = self._lower_keys(self._select_subdict(paras or {}, ("dimer", "DIMER", "ts")))
            prepare = getattr(self.calculator, "prepare_numerical_derivatives", None)
            recommended = prepare() if callable(prepare) else None
            resolve = getattr(corr, "resolve_outer_curvature_step", None)
            if callable(resolve):
                self.params.delta = resolve(
                    task_delta=(self.params.delta if "delta" in supplied else None),
                    backend_hint=recommended,
                    task="dimer",
                )
                self._validate_params()
            elif recommended is not None and "delta" not in supplied:
                if isinstance(recommended, (bool, np.bool_)) or not isinstance(
                    recommended, (int, float, np.integer, np.floating)
                ):
                    raise ValueError("Backend numerical derivative step must be numeric.")
                self.params.delta = float(recommended)
                self._validate_params()

        self.hvp_fn = hvp_fn if self.derivative_mode == "hvp" else None
        self.M = _get_metric(self.atoms, self.params.use_mass_weight)
        self.n = self._init_direction()
        self.alpha = float(self.params.step0)

    def _validate_params(self) -> None:
        p = self.params
        if p.use_hvp is not None and not isinstance(p.use_hvp, bool):
            raise ValueError("use_hvp must be None, True, or False.")
        for name in ("rot_max_iter", "max_iter"):
            val = getattr(p, name)
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < 1:
                raise ValueError(f"Dimer {name} must be a positive integer.")
        for name in (
            "delta", "rot_alpha", "rot_f_max_th", "rot_f_rms_th", "step0",
            "step_max", "trust_radius", "f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th",
        ):
            val = getattr(p, name)
            if not _is_finite_real(val) or val <= 0.0:
                raise ValueError(f"Dimer {name} must be finite and positive.")
        if not _is_finite_real(p.kappa_to_flip):
            raise ValueError("Dimer kappa_to_flip must be finite.")
        if not isinstance(p.n_init, str) or p.n_init.lower() not in {"random", "force", "given"}:
            raise ValueError("Dimer n_init must be 'random', 'force', or 'given'.")
        if p.n_init.lower() == "given" and p.n_given is None:
            raise ValueError("Dimer n_given is required when n_init='given'.")

    def _init_direction(self) -> FloatArray:
        D, p = 3 * len(self.atoms), self.params
        mode = p.n_init.lower()
        if mode == "given" and p.n_given is not None:
            n = vec1d(p.n_given, D)
        elif mode == "force":
            n = -vec1d(self.atoms.get_forces(), D)
        else:
            n = np.random.default_rng().normal(size=D)
        if p.remove_rigid:
            n = _remove_rigid_body_components(n, self.atoms, M=self.M)
        return _normalize(n, M=self.M)

    @staticmethod
    def _require_finite(value: Any, *, label: str, size: int | None = None) -> FloatArray:
        arr = vec1d(value, size) if size is not None else to_numpy_f64(value)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Dimer {label} contains non-finite values.")
        return arr

    def _center_energy_and_forces(self, x_flat: FloatArray) -> tuple[FloatArray, float]:
        center = vec1d(x_flat, 3 * len(self.atoms)).reshape(-1, 3)
        self.atoms.set_positions(center)
        forces = self._require_finite(self.atoms.get_forces(), label="center force", size=center.size)
        energy = float(np.asarray(to_numpy_f64(self.atoms.get_potential_energy()), dtype=np.float64).item())
        if not np.isfinite(energy):
            raise ValueError("Dimer center energy contains non-finite values.")
        return forces, energy

    def _finite_difference_hn(self, x_flat: FloatArray, n: FloatArray) -> FloatArray:
        center = vec1d(x_flat, n.size).reshape(-1, 3).copy()
        direction = vec1d(n, center.size).reshape(-1, 3)
        delta = float(self.params.delta)
        try:
            self.atoms.set_positions(center + delta * direction)
            f_plus = self._require_finite(self.atoms.get_forces(), label="finite-difference force (+delta)", size=center.size)
            self.atoms.set_positions(center - delta * direction)
            f_minus = self._require_finite(self.atoms.get_forces(), label="finite-difference force (-delta)", size=center.size)
        finally:
            self.atoms.set_positions(center)
        self.log_numerical_directional_curvature(delta)
        return -(f_plus - f_minus) / (2.0 * delta)

    def _evaluate_derivatives(self, x_flat: FloatArray, n: FloatArray) -> tuple[FloatArray, FloatArray, float]:
        center = vec1d(x_flat, n.size).copy()
        direction = vec1d(n, center.size)
        self.atoms.set_positions(center.reshape(-1, 3))

        if self.derivative_mode == "finite_difference":
            corr = getattr(self.calculator, "solvent_correction", None)
            preflight = getattr(corr, "preflight_directional_outer_displacements", None)
            if callable(preflight):
                preflight(self.atoms, direction.reshape(-1, 3), self.params.delta)
            reserve = getattr(getattr(corr, "provider", None), "reserve_force_operation", None)
            ctx = (
                reserve(atom_count=len(self.atoms), force_call_count=3, operation="dimer-derivative-set")
                if callable(reserve) else nullcontext()
            )
            with ctx:
                hn = self._finite_difference_hn(center, direction)
                forces, energy = self._center_energy_and_forces(center)
            return self._require_finite(hn, label="curvature", size=center.size), forces, energy

        if self.hvp_fn is not None:
            forces, energy = self._center_energy_and_forces(center)
            try:
                hn_raw = self.hvp_fn(self.atoms, direction)
            finally:
                self.atoms.set_positions(center.reshape(-1, 3))
            return self._require_finite(hn_raw, label="callback HVP", size=center.size), forces, energy

        get_hvp: Any = getattr(self.calculator, "get_hvp", None)
        if not callable(get_hvp):
            raise NotImplementedError(f"{type(self.calculator).__name__} does not implement get_hvp.")
        hn_raw, forces_raw, energy_raw = get_hvp(self.atoms, direction)
        hn = self._require_finite(hn_raw, label="HVP", size=center.size)
        forces = self._require_finite(forces_raw, label="HVP force", size=center.size)
        energy = float(np.asarray(to_numpy_f64(energy_raw), dtype=np.float64).item())
        if not np.isfinite(energy):
            raise ValueError("Dimer HVP energy contains non-finite values.")
        return hn, forces, energy

    def _rotate_minimize_kappa(self, x_flat: FloatArray, n: FloatArray) -> tuple[FloatArray, float, float]:
        p, n_cur = self.params, n.copy()
        max_frot = rms_frot = math.inf
        for _ in range(p.rot_max_iter):
            Hn, _, _ = self._evaluate_derivatives(x_flat, n_cur)
            F_rot = Hn - _proj_parallel(Hn, n_cur, M=self.M)
            max_frot = float(np.max(np.abs(F_rot)))
            rms_frot = float(math.sqrt(np.mean(F_rot * F_rot)))
            if max_frot < p.rot_f_max_th and rms_frot < p.rot_f_rms_th:
                return n_cur, max_frot, rms_frot
            n_next = n_cur - p.rot_alpha * F_rot
            if p.remove_rigid:
                n_next = _remove_rigid_body_components(n_next, self.atoms, M=self.M)
            n_cur = _normalize(n_next, M=self.M)
        return n_cur, max_frot, rms_frot

    def atoms_to_xyz_block(self, atoms: Atoms) -> str:
        return "\n".join(
            f"{idx:<4d}{s:>2s}{x:18.4f}{y:18.4f}{z:18.4f}"
            for idx, (s, (x, y, z)) in enumerate(zip(atoms.get_chemical_symbols(), atoms.get_positions()))
        ) + "\n"

    def run(self):
        p = self.params
        base, _ = os.path.splitext(self.output)
        traj_file, ts_file = base + "_dimer_traj.xyz", base + "_dimer_ts.xyz"
        if p.save_traj and os.path.exists(traj_file):
            os.remove(traj_file)

        n, alpha = self.n.copy(), float(self.alpha)
        x0 = to_numpy_f64(self.atoms.get_positions()).reshape(-1)
        _, forces_np, E0 = self._evaluate_derivatives(x0, n)
        fnorms0 = np.linalg.norm(forces_np.reshape(-1, 3), axis=1)
        log_info(
            [
                "\n---------------------------------------------------------------\n",
                "                       DIMER INITIAL STATE\n",
                "---------------------------------------------------------------\n",
                f"Energy (initial)                        ....  {E0: .8f} Eh\n",
                f"RMS(|F|)                                ....  {float(np.sqrt(np.mean(fnorms0 ** 2))): .6f} Eh/Angstrom\n",
                f"MAX(|F|)                                ....  {float(np.max(fnorms0)): .6f} Eh/Angstrom\n",
                f"Derivative mode                         ....  {self.derivative_mode}\n",
                f"Finite-difference step                   ....  {p.delta:g} Angstrom\n" if self.derivative_mode == "finite_difference" else "",
                "\nINITIAL COORDINATES (ANGSTROEM):\n",
                self.atoms_to_xyz_block(self.atoms),
            ],
            self.output,
        )

        self.log_inference_precision(self.calculator)
        f_max_th = float(getattr(self.atoms, "f_max_th", p.f_max_th))
        f_rms_th = float(getattr(self.atoms, "f_rms_th", p.f_rms_th))
        dp_max_th = float(getattr(self.atoms, "dp_max_th", p.dp_max_th))
        dp_rms_th = float(getattr(self.atoms, "dp_rms_th", p.dp_rms_th))
        log_info([
            "\n----------------------------------------------------------------------\n",
            "                           Dimer Iterations                           \n",
            "----------------------------------------------------------------------\n",
        ], self.output)

        converged = False
        for it in range(1, p.max_iter + 1):
            center = to_numpy_f64(self.atoms.get_positions()).reshape(-1)
            n, _, _ = self._rotate_minimize_kappa(center, n)
            Hn, forces_np, E = self._evaluate_derivatives(center, n)
            kappa = _dot(n, Hn, M=self.M)
            rot_res = _proj_perp(Hn, n, M=self.M)
            max_frot = float(np.max(np.abs(rot_res)))
            rms_frot = float(math.sqrt(np.mean(rot_res * rot_res)))

            Fpar = _proj_parallel(forces_np, n, M=self.M)
            Fperp = forces_np - Fpar
            mode_flip = kappa < p.kappa_to_flip
            step_vec = alpha * ((Fperp - Fpar) if mode_flip else Fperp)
            step_norm_inf = float(np.max(np.abs(step_vec)))
            max_allow = min(p.trust_radius, p.step_max)
            on_boundary = step_norm_inf > max_allow
            if on_boundary:
                step_vec *= max_allow / (step_norm_inf + 1e-20)

            dnorms = np.linalg.norm(step_vec.reshape(-1, 3), axis=1)
            fnorms = np.linalg.norm(forces_np.reshape(-1, 3), axis=1)
            max_dp, rms_dp = float(np.max(dnorms)), float(np.sqrt(np.mean(dnorms ** 2)))
            max_f, rms_f = float(np.max(fnorms)), float(np.sqrt(np.mean(fnorms ** 2)))
            for k, v in (("max_f", max_f), ("rms_f", rms_f), ("max_dp", max_dp), ("rms_dp", rms_dp)):
                setattr(self.atoms, k, v)

            negative_mode = kappa < 0.0
            converged = (
                negative_mode and max_frot <= p.rot_f_max_th and rms_frot <= p.rot_f_rms_th
                and max_f <= f_max_th and rms_f <= f_rms_th and max_dp <= dp_max_th and rms_dp <= dp_rms_th
            )

            log_info(
                [
                    "\n----------------------------------------------------------------------\n",
                    f"                             Iteration: {it:<3d}                              \n\n",
                    "                             Coordinates                               \n",
                    "----------------------------------------------------------------------\n",
                    self.atoms_to_xyz_block(self.atoms), "\n",
                    f"Energy:                  {E: .6f} Convergence criteria  Is converged \n",
                    f"Maximum Force:         {max_f:>12.6f} {f_max_th:>12.6f}                {'Yes' if max_f <= f_max_th else 'No'}\n",
                    f"RMS Force:             {rms_f:>12.6f} {f_rms_th:>12.6f}                {'Yes' if rms_f <= f_rms_th else 'No'}\n",
                    f"Maximum Displacement:  {max_dp:>12.6f} {dp_max_th:>12.6f}                {'Yes' if max_dp <= dp_max_th else 'No'}\n",
                    f"RMS Displacement:      {rms_dp:>12.6f} {dp_rms_th:>12.6f}                {'Yes' if rms_dp <= dp_rms_th else 'No'}\n",
                    f"\nTrust radius (MW): {max_allow: .6f}  Step norm (MW): {step_norm_inf: .6f}  On boundary: {on_boundary}\n"
                    f"Curvature (kappa):      {kappa:>12.6f} Eh/Å²\n",
                    f"Max Rotation Residual:  {max_frot:>12.6f} Eh/Å²\n",
                    f"RMS Rotation Residual:  {rms_frot:>12.6f} Eh/Å²\n",
                    f"Negative Mode:          {'Yes' if negative_mode else 'No'}\n",
                    f"Mode Flip:              {'Yes' if mode_flip else 'No'}\n\n",
                ],
                self.output,
            )
            if p.save_traj:
                write_all_images_xyz(traj_file, self.atoms, energy=E, iteration=it)
            if converged:
                log_info(
                    [f"\nDimer converged TS candidate at iteration {it}.\n", "Post-search frequency/IRC validation remains required.\n"],
                    self.output,
                )
                break
            self.atoms.set_positions((center + step_vec).reshape(-1, 3))
            alpha = max(0.5 * alpha, 0.1 * p.step0) if on_boundary else min(1.2 * alpha, p.step_max)

        if not converged:
            log_info([f"\nMaximum Iterations Reached ({p.max_iter}).\n", "Dimer did not converge to a TS candidate.\n"], self.output)

        _, _, E_final = self._evaluate_derivatives(to_numpy_f64(self.atoms.get_positions()).reshape(-1), n)
        write_xyz(ts_file, [self.atoms], energies=[E_final])
        log_info(
            [
                "\n---------------------------------------------------------------\n",
                "                    DIMER FINAL CANDIDATE                      \n",
                "---------------------------------------------------------------\n",
                f"Energy (final)                           ....  {E_final: .8f} Eh\n",
                "\n-----------------------------------------\n",
                "  FINAL GEOMETRY (NOT A CERTIFIED TS)\n",
                "-----------------------------------------\n",
                self.atoms_to_xyz_block(self.atoms),
                f"\nWrote Dimer trajectory to: {traj_file}\n" if p.save_traj else "\n",
                f"Wrote Dimer final candidate to: {ts_file}\n",
            ],
            self.output,
        )
