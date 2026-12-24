"""Vibrational frequency analysis and ideal-gas RRHO / msRRHO thermochemistry."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Dict, Optional, Tuple
import numpy as np
from ase import Atoms

from maple.function.device import resolve_torch_device
from maple.function.timer import timer
from ..jobABC import JobABC

try:
    import torch
    _TORCH_OK = True
except Exception:
    torch = None
    _TORCH_OK = False

# Physical constants (SI) & unit conversions
H = 6.62607015e-34
K_B = 1.380649e-23
C = 2.99792458e8
NA = 6.02214076e23
CM_TO_M = 1e-2
R_GAS = K_B * NA
AMU = 1.66053906660e-27
ANG2_TO_M2 = 1e-20
HARTREE_J = 4.3597447222071e-18
HARTREE_AMU_ANGSTROM2_TO_CM1 = np.sqrt(HARTREE_J / (AMU * ANG2_TO_M2)) / (2.0 * np.pi * C * 100.0)
HARTREE_TO_KJ_PER_MOL = 2625.499638
HARTREE_TO_KCAL_PER_MOL = 627.509474
KJ_PER_MOL_TO_HARTREE = 1.0 / HARTREE_TO_KJ_PER_MOL
KJ_PER_MOL_TO_KCAL = 0.23900573614


class Units:
    """Small helpers for thermochemistry unit conversions."""

    @staticmethod
    def kj_to_ha(x: float) -> float:
        return x * KJ_PER_MOL_TO_HARTREE

    @staticmethod
    def kj_to_kcal(x: float) -> float:
        return x * KJ_PER_MOL_TO_KCAL

    @staticmethod
    def j_to_kcal_per_mol(x_j_per_mol: float) -> float:
        return (x_j_per_mol * 1e-3) * KJ_PER_MOL_TO_KCAL


def _lower_keys(d: Dict) -> Dict:
    return JobABC._lower_keys(d)


def _select_subdict(paras: Dict, name_aliases: Tuple[str, ...]) -> Dict:
    return JobABC._select_subdict(paras, name_aliases)


def _update_dataclass_from_dict(dc_obj, d: Dict):
    if not isinstance(d, dict):
        return dc_obj
    fld_names = {f.name.lower(): f.name for f in fields(dc_obj)}
    for k_low, v in _lower_keys(d).items():
        if k_low in fld_names:
            setattr(dc_obj, fld_names[k_low], v)
    return dc_obj


def _validate_frequency_boundary(atoms: Atoms, method: str) -> None:
    """Reject frequency paths whose physical projection is not implemented."""
    if getattr(atoms, "constraints", None):
        raise ValueError(
            "Constrained frequency analysis is not implemented. ASE constraints "
            "require an active-coordinate Hessian, mass matrix, and rigid-body "
            "projection; remove the constraints before running FREQ."
        )
    solvent_correction = getattr(getattr(atoms, "calc", None), "solvent_correction", None)
    if solvent_correction is None:
        return
    calculator = atoms.calc
    if method != "mw":
        raise ValueError(
            "Implicit-solvent frequency analysis supports only method=mw; "
            "non-mass-weighted analysis is not a physical thermochemistry path."
        )
    if np.any(atoms.get_pbc()):
        raise ValueError("Implicit-solvent frequency analysis is non-periodic; periodic boundary conditions are not supported.")
    charge_mode = getattr(solvent_correction, "mode", None)
    if charge_mode is None or str(charge_mode).lower() != "fixed":
        raise ValueError(
            "Route 1 implicit-solvent frequency analysis requires the correction "
            "to declare mode=fixed; polarizable or undeclared charge response is outside the product contract."
        )
    if "forces" not in set(getattr(solvent_correction, "supported_properties", {"energy"})):
        raise ValueError("Implicit-solvent frequency analysis requires an energy-consistent solvent correction with force support.")
    if getattr(calculator, "SUPPORTS_IMPLICIT_SOLVATION", False) is not True:
        raise ValueError("The calculator must declare SUPPORTS_IMPLICIT_SOLVATION=True before it can enter the Route 1 frequency composition path.")
    hessian_mode = str(getattr(calculator, "hessian", "")).lower()
    if hessian_mode == "numerical":
        return
    if (
        hessian_mode == "analytic"
        and getattr(calculator, "analytic_implicit_derivatives_admitted", False) is True
        and getattr(solvent_correction, "analytic_task_derivatives_admitted", False) is True
        and callable(getattr(solvent_correction, "get_hessian", None))
    ):
        return
    if hessian_mode == "analytic":
        raise ValueError("Implicit-solvent analytic frequency analysis requires an admitted analytic solvent Hessian.")
    raise ValueError("Implicit-solvent frequency analysis requires hessian=numerical or an admitted hessian=analytic solvent derivative backend.")


@dataclass
class FrequencyParams:
    method: str = "mw"
    temperature: float = 298.15
    ilowfreq: int = 2
    verbosity: int = 1
    treat_imag_as_real: bool = False
    pressure_kpa: float = 101.325
    device: str = "cpu"
    diagonalization_device: Optional[str] = None


@dataclass
class PrintParams:
    n_freqs_to_print: int = 10
    sort_ascending: bool = True
    imag_tol_cm1: float = 10.0


@dataclass
class ThermoResults:
    zpe_kjmol: float
    h_trans_kjmol: float
    h_rot_kjmol: float
    h_vib_thermal_kjmol: float
    s_trans_jmolK: float = 0.0
    s_rot_jmolK: float = 0.0
    s_vib_jmolK: float = 0.0
    g_correction_kjmol: float = 0.0

    @property
    def h_total_kjmol(self) -> float:
        return self.h_trans_kjmol + self.h_rot_kjmol + (self.zpe_kjmol + self.h_vib_thermal_kjmol)

    @property
    def s_total_jmolK(self) -> float:
        return self.s_trans_jmolK + self.s_rot_jmolK + self.s_vib_jmolK


class FrequencyBase(JobABC):
    """Base class for vibrational frequency analysis and ideal-gas RRHO/msRRHO thermochemistry."""

    analysis_method = "unknown"

    def __init__(
        self,
        output: str,
        atoms: Atoms,
        *,
        temperature: float = 298.15,
        pressure_kpa: float = 101.325,
        symmetry_number: int = 1,
        ilowfreq: int = 2,
        omega0_cm1: float = 100.0,
        nu_floor_cm1: float = 1.0,
        device: str = "cpu",
    ):
        super().__init__(output)
        self.atoms = atoms
        self.temperature = temperature
        self.pressure_kpa = pressure_kpa
        self.symmetry_number = symmetry_number
        if type(ilowfreq) is not int or ilowfreq not in {0, 1, 2, 3}:
            raise ValueError("ilowfreq must be one of 0, 1, 2, or 3")
        self.ilowfreq = ilowfreq
        self.omega0_cm1 = omega0_cm1
        self.nu_floor_cm1 = max(float(nu_floor_cm1), 1e-6)
        self.device = self._parse_device(device)
        self.verbosity: int = 1
        self.treat_imag_as_real: bool = False
        self._print = PrintParams()

    def run(self) -> None:
        self.log_info([
            f"Starting frequency analysis calculation, Number of atoms: {len(self.atoms)}\n",
            f"Eigensolver device: {self.device}\n",
        ])
        try:
            _validate_frequency_boundary(self.atoms, self.analysis_method)
            implicit_correction = getattr(getattr(self.atoms, "calc", None), "solvent_correction", None)
            if implicit_correction is not None:
                self.log_info([
                    "\nIMPLICIT-SOLVENT FREQUENCY BOUNDARY\n",
                    "The reported translational/rotational RRHO terms retain "
                    "the ideal-gas pressure treatment; they are not a "
                    "solution-standard-state Gibbs energy. This task is not "
                    "an absolute solvation free energy calculation.\n\n",
                ])
            hessian = self.get_hessian()
            if implicit_correction is not None:
                calc = self.atoms.calc
                if str(getattr(calc, "hessian", "")).lower() == "analytic":
                    prov = dict(getattr(calc, "last_analytic_hessian_provenance", {}) or {})
                    desc = prov.get("composition", "gas-analytic+solvent-analytic")
                else:
                    desc = "complete-force-central-difference"
                self.log_info(["Implicit-solvent Hessian derivative provider: ", f"{desc}.\n"])
            freqs_cm1, modes_cart = self.compute_frequencies(hessian)
            if self.treat_imag_as_real:
                tol = float(getattr(self._print, "imag_tol_cm1", 10.0))
                freqs_cm1 = np.where(freqs_cm1 < -tol, freqs_cm1, np.abs(freqs_cm1))
            thermo = self.compute_thermo(freqs_cm1)
            self._write_output(freqs_cm1, modes_cart, thermo)
            self.log_info(["Frequency analysis completed", f"Output file: {self.output}"])
            if self.verbosity == 10:
                self._write_summary(freqs_cm1, modes_cart, thermo)
        except Exception as e:
            self.log_error(f"Frequency analysis failed: {str(e)}")
            raise

    def _parse_device(self, s: str) -> str:
        requested = str(s or "cpu").strip().lower()
        if not _TORCH_OK:
            if requested in {"cpu", "auto"}:
                return "cpu"
            raise ValueError(f"Frequency accelerator device '{s}' was explicitly requested, but PyTorch is not installed.")
        resolved = resolve_torch_device(s)
        if resolved.type == "mps":
            raise ValueError("MPS frequency diagonalization is unavailable because MAPLE requires float64 torch.linalg.eigh, which MPS does not support.")
        return str(resolved)

    def _eigh(self, mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.device.startswith(("cuda", "xpu")) and _TORCH_OK:
            evals, evecs = torch.linalg.eigh(torch.tensor(mat, dtype=torch.float64, device=self.device))
            return evals.detach().cpu().numpy(), evecs.detach().cpu().numpy()
        return np.linalg.eigh(np.asarray(mat))

    def get_hessian(self) -> np.ndarray:
        calc = self.atoms.calc
        if calc is None or not hasattr(calc, "get_hessian"):
            raise RuntimeError("Atom calculator must implement get_hessian method")
        hessian = calc.get_hessian(self.atoms)
        if _TORCH_OK and isinstance(hessian, torch.Tensor):
            hessian = hessian.detach().cpu().numpy()
        else:
            hessian = hessian.numpy() if hasattr(hessian, "numpy") else np.asarray(hessian)
        if hessian.ndim == 3 and hessian.shape[0] == 1:
            hessian = hessian[0]
        expected = (3 * len(self.atoms), 3 * len(self.atoms))
        if hessian.shape != expected:
            raise ValueError(f"Hessian shape{hessian.shape}does not match expected{expected}")
        self.log_numerical_hessian_diagnostics(calc)
        return hessian

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Subclasses must implement compute_frequencies().")

    def _build_translation_rotation_basis(self, masses: np.ndarray, positions: np.ndarray) -> np.ndarray:
        n_atoms = len(masses)
        D = np.zeros((3 * n_atoms, 6))
        com = np.sum(positions * masses[:, None], axis=0) / np.sum(masses)
        for i in range(n_atoms):
            sm = np.sqrt(masses[i])
            r = positions[i] - com
            sl = slice(3 * i, 3 * i + 3)
            D[sl, :3] = sm * np.eye(3)
            D[sl, 3:] = sm * np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
        return D

    def _project_hessian(self, hessian: np.ndarray) -> np.ndarray:
        D = self._build_translation_rotation_basis(self.atoms.get_masses(), self.atoms.get_positions())
        U, S, _ = np.linalg.svd(D, full_matrices=False)
        if S.size:
            Q = U[:, S > (np.finfo(np.float64).eps * max(D.shape) * S[0])]
        else:
            Q = np.empty((D.shape[0], 0), dtype=np.float64)
        P = np.eye(len(hessian)) - Q @ Q.T
        H_proj = P @ hessian @ P
        return 0.5 * (H_proj + H_proj.T)

    def compute_thermo(self, frequencies_cm1: np.ndarray) -> ThermoResults:
        frequencies = np.asarray(frequencies_cm1, dtype=np.float64)
        internal = self.compute_internal_rotational_thermo(frequencies[frequencies > 5.0])
        h_trans_kjmol = 2.5 * R_GAS * self.temperature * 1e-3
        s_trans, _ = self._trans_rot_entropy()
        thermo = ThermoResults(
            zpe_kjmol=internal.zpe_kjmol,
            h_trans_kjmol=h_trans_kjmol,
            h_rot_kjmol=internal.h_rot_kjmol,
            h_vib_thermal_kjmol=internal.h_vib_thermal_kjmol,
            s_trans_jmolK=s_trans,
            s_rot_jmolK=internal.s_rot_jmolK,
            s_vib_jmolK=internal.s_vib_jmolK,
        )
        thermo.g_correction_kjmol = thermo.h_total_kjmol - self.temperature * thermo.s_total_jmolK * 1e-3
        return thermo

    def compute_internal_rotational_thermo(self, vibrational_frequencies_cm1: np.ndarray) -> ThermoResults:
        vib_freqs = np.asarray(vibrational_frequencies_cm1, dtype=np.float64)
        if vib_freqs.ndim != 1:
            raise ValueError("Vibrational frequencies must be a one-dimensional array.")
        if not np.isfinite(vib_freqs).all() or np.any(vib_freqs < 0.0):
            raise ValueError("Selected vibrational frequencies must be non-negative and finite.")

        T = self.temperature
        nu_eff = np.maximum(vib_freqs, self.nu_floor_cm1)
        theta_v = (H * C * (nu_eff / CM_TO_M)) / K_B
        zpe_total_J = s_vib_total = u_vib_total_J = 0.0

        for nu_e, theta_i in zip(nu_eff, theta_v):
            x = theta_i / max(T, 1e-12)
            zpe_harm = 0.5 * H * C * (nu_e / CM_TO_M) * NA
            expm1_safe = np.exp(x) - 1.0 + 1e-300
            s_harm = R_GAS * (x / expm1_safe - np.log(1.0 - np.exp(-x) + 1e-300))
            u_harm = R_GAS * T * (x / expm1_safe)
            zpe_mode, u_mode = zpe_harm, u_harm

            if self.ilowfreq == 0:
                s_mode = s_harm
            elif self.ilowfreq == 1:
                s_mode = self._truhlar_entropy(nu_e, T, s_harm)
            elif self.ilowfreq == 2:
                s_mode = self._grimme_entropy(nu_e, T, s_harm)
            elif self.ilowfreq == 3:
                w = self._headgordon_weight(nu_e, getattr(self, "omega0_cm1", 100.0), getattr(self, "alpha", 4))
                s_rotor = self._free_rotor_entropy(nu_e, T, getattr(self, "Bav_amuA2", None))
                s_mode = w * s_harm + (1.0 - w) * s_rotor
                zpe_mode = w * zpe_harm
                u_mode = w * u_harm + (1.0 - w) * (0.5 * R_GAS * T)
            else:
                raise ValueError("ilowfreq must be one of 0, 1, 2, or 3")

            zpe_total_J += zpe_mode
            s_vib_total += s_mode
            u_vib_total_J += u_mode

        rot_dof = 2 if self._is_linear_molecule() else 3
        h_rot_kjmol = (rot_dof / 2.0) * R_GAS * T * 1e-3
        _, s_rot = self._trans_rot_entropy()
        thermo = ThermoResults(
            zpe_kjmol=zpe_total_J * 1e-3,
            h_trans_kjmol=0.0,
            h_rot_kjmol=h_rot_kjmol,
            h_vib_thermal_kjmol=u_vib_total_J * 1e-3,
            s_trans_jmolK=0.0,
            s_rot_jmolK=s_rot,
            s_vib_jmolK=s_vib_total,
        )
        thermo.g_correction_kjmol = thermo.h_total_kjmol - T * thermo.s_total_jmolK * 1e-3
        return thermo

    def _truhlar_entropy(self, nu_cm1: float, T: float, s_harmonic: float) -> float:
        x_eff = ((H * C * (max(nu_cm1, self.omega0_cm1) / CM_TO_M)) / K_B) / max(T, 1e-12)
        return R_GAS * (x_eff / (np.exp(x_eff) - 1 + 1e-300) - np.log(1 - np.exp(-x_eff) + 1e-300))

    def _grimme_entropy(self, nu_cm1: float, T: float, s_harmonic: float) -> float:
        w = self._weight_w(nu_cm1)
        s_rotor = self._free_rotor_entropy(nu_cm1, T, getattr(self, "Bav_amuA2", None))
        return w * s_harmonic + (1.0 - w) * s_rotor

    def _weight_w(self, nu_cm1: float) -> float:
        return 1.0 / (1.0 + (max(self.omega0_cm1, 1e-12) / max(float(nu_cm1), 1e-12)) ** 4)

    def _headgordon_weight(self, nu_cm1, omega0_cm1=100.0, alpha=4):
        nu = np.where(np.asarray(nu_cm1, dtype=float) <= 0.0, 1e-12, np.asarray(nu_cm1, dtype=float))
        return 1.0 / (1.0 + (omega0_cm1 / nu) ** float(alpha))

    def _free_rotor_entropy(self, nu_cm1, T, Bav_amuA2=None):
        nu_hz = np.asarray(nu_cm1, dtype=float) * C / CM_TO_M
        mu = H / (8.0 * np.pi**2 * np.where(nu_hz <= 0.0, 1e-12, nu_hz))
        if Bav_amuA2 is None:
            Bav_amuA2 = float(np.mean(self.atoms.get_moments_of_inertia()))
        Bav = float(Bav_amuA2) * AMU * ANG2_TO_M2
        if not np.isfinite(Bav) or Bav <= 0.0:
            raise ValueError("The average molecular moment of inertia must be positive and finite for msRRHO.")
        mu_eff = (mu * Bav) / (mu + Bav)
        return R_GAS * (0.5 + np.log(((8.0 * np.pi**3 * mu_eff * K_B * T) / (H * H)) ** 0.5))

    def _trans_rot_entropy(self) -> Tuple[float, float]:
        T, P = self.temperature, self.pressure_kpa * 1000.0
        I_SI, m_tot = self._principal_moments()
        sigma = max(self.symmetry_number, 1)
        q_trans = ((2 * np.pi * m_tot * K_B * T) / (H**2)) ** 1.5 * (K_B * T / P)
        s_trans = R_GAS * (np.log(q_trans) + 2.5)
        if self._is_linear_molecule():
            q_rot = (8 * np.pi**2 * np.max(I_SI) * K_B * T) / (sigma * H**2)
            s_rot = R_GAS * (np.log(q_rot) + 1.0)
        else:
            q_rot = (np.sqrt(np.pi) / sigma) * ((8 * np.pi**2 * K_B * T) / (H**2)) ** 1.5 * np.sqrt(np.prod(I_SI))
            s_rot = R_GAS * (np.log(q_rot) + 1.5)
        return s_trans, s_rot

    def _principal_moments(self) -> Tuple[np.ndarray, float]:
        return np.asarray(self.atoms.get_moments_of_inertia(vectors=False)) * AMU * ANG2_TO_M2, float(np.sum(self.atoms.get_masses()) * AMU)

    def _is_linear_molecule(self, tol: float = 1e-2) -> bool:
        try:
            I = np.sort(np.asarray(self.atoms.get_moments_of_inertia(vectors=False)))
            return bool(I[0] / max(I[-1], 1e-12) < tol)
        except Exception:
            return len(self.atoms) == 2

    def _n_modes_to_print(self, freqs: np.ndarray) -> int:
        n_zero = int(np.sum(np.abs(freqs) < 5.0))
        v = int(getattr(self, "verbosity", 1))
        n_nz = 0 if v == 0 else (10 if v == 1 else len(freqs) - n_zero)
        return min(n_zero + n_nz, len(freqs))

    def _write_output(self, freqs: np.ndarray, modes: np.ndarray, thermo: ThermoResults) -> None:
        self._write_frequencies(freqs)
        self._write_thermochemistry(thermo)
        self._write_normal_modes(freqs, modes)

    def _write_thermochemistry(self, thermo: ThermoResults) -> None:
        T = self.temperature
        s_t, s_r, s_v = (x * 1e-3 * KJ_PER_MOL_TO_KCAL for x in (thermo.s_trans_jmolK, thermo.s_rot_jmolK, thermo.s_vib_jmolK))
        s_tot = s_t + s_r + s_v
        sep = "-" * 60 + "\n"
        self.log_info([
            "\n", sep, f"THERMOCHEMISTRY AT {T:.2f}K\n", sep, "\n",
            f"Temperature         ...   {T:.2f} K\n",
            f"Pressure            ...   {self.pressure_kpa / 101.325:.2f} atm\n",
            f"Total Mass          ...   {np.sum(self.atoms.get_masses()):.2f} AMU\n\n",
            sep, "INNER ENERGY\n", sep, "\n",
            f"Zero point energy                ...   {Units.kj_to_kcal(thermo.zpe_kjmol):10.2f} kcal/mol\n",
            f"Thermal vibrational correction   ...   {Units.kj_to_kcal(thermo.h_vib_thermal_kjmol):10.2f} kcal/mol\n",
            f"Thermal rotational correction    ...   {Units.kj_to_kcal(thermo.h_rot_kjmol):10.2f} kcal/mol\n",
            f"Thermal translational correction ...   {Units.kj_to_kcal(thermo.h_trans_kjmol):10.2f} kcal/mol\n",
            sep, f"Total thermal correction         ...   {Units.kj_to_kcal(thermo.h_total_kjmol):10.2f} kcal/mol\n\n",
            sep, "ENTROPY\n", sep, "\n",
            f"Translational entropy            ...   {s_t:10.6f} kcal/(mol*K)\n",
            f"Rotational entropy               ...   {s_r:10.6f} kcal/(mol*K)\n",
            f"Vibrational entropy              ...   {s_v:10.6f} kcal/(mol*K)\n",
            sep, f"Total entropy                    ...   {s_tot:10.6f} kcal/(mol*K)\n\n",
            sep, "GIBBS FREE ENERGY\n", sep, "\n",
            f"Total enthalpy correction        ...   {Units.kj_to_kcal(thermo.h_total_kjmol):10.2f} kcal/mol\n",
            f"Total entropy correction         ...   {-T * s_tot:10.2f} kcal/mol\n",
            sep, f"Final Gibbs free energy corr.    ...   {Units.kj_to_kcal(thermo.g_correction_kjmol):10.2f} kcal/mol\n\n",
        ])

    def _write_frequencies(self, freqs: np.ndarray) -> None:
        sep = "-" * 60 + "\n"
        lines = [sep, "VIBRATIONAL FREQUENCIES\n", sep, "\nScaling factor for frequencies = 1.000000000 (already applied!)\n\n"]
        for i in range(self._n_modes_to_print(freqs)):
            f = freqs[i]
            val = 0.00 if abs(f) < 5.0 else f
            tag = "  ***imaginary mode***" if f < -5.0 else ""
            lines.append(f"{i:6d}:  {val:10.2f} cm**-1{tag}\n")
        lines.append("\n\n")
        self.log_info(lines)

    def _write_normal_modes(self, freqs: np.ndarray, modes: np.ndarray) -> None:
        if int(getattr(self, "verbosity", 1)) <= 0:
            return
        n_to_print = self._n_modes_to_print(freqs)
        if n_to_print <= 0:
            return
        sep = "-" * 60 + "\n"
        lines = [
            "\n", sep, "NORMAL MODES\n", sep, "\n",
            "These modes are the Cartesian displacements weighted by the diagonal matrix\n",
            "M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom\n",
            "Thus, these vectors are normalized but *not* orthogonal\n\n",
        ]
        modes_disp = modes.copy()
        modes_disp[:n_to_print][np.abs(freqs[:n_to_print]) < 5.0] = 0.0
        n_coords = 3 * len(self.atoms)
        for start in range(0, n_to_print, 6):
            end = min(start + 6, n_to_print)
            lines.append("       " + "".join(f"{c:11d}    " for c in range(start, end)) + "\n")
            for coord_idx in range(n_coords):
                row = "".join(f"{modes_disp[m].ravel()[coord_idx]:13.6f}  " for m in range(start, end))
                lines.append(f"{coord_idx:6d}  {row}\n")
            lines.append("\n")
        self.log_info(lines)

    def _write_summary(self, freqs: np.ndarray, modes: np.ndarray, thermo: ThermoResults) -> None:
        summary_path = f"{os.path.splitext(self.output)[0]}.sum"
        mask = np.abs(freqs) >= 5.0
        nz_freqs, nz_modes = freqs[mask], modes[mask]
        symbols, positions, n_atoms = self.atoms.get_chemical_symbols(), self.atoms.get_positions(), len(self.atoms)
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(
                f"{'='*70}\nTHERMODYNAMIC SUMMARY\n{'='*70}\n\n"
                f"Temperature:            {self.temperature:.2f} K\n"
                f"Pressure:               {self.pressure_kpa:.3f} kPa ({self.pressure_kpa / 101.325:.3f} atm)\n"
                f"Total Mass:             {np.sum(self.atoms.get_masses()):.4f} amu\n"
                f"Number of Atoms:        {n_atoms}\nNumber of Vib. Modes:   {len(nz_freqs)}\n\n"
                f"{'-'*40}\nKey Thermodynamic Values\n{'-'*40}\n"
                f"ZPE:                    {thermo.zpe_kjmol:12.4f} kJ/mol  ({Units.kj_to_kcal(thermo.zpe_kjmol):10.4f} kcal/mol)\n"
                f"H_corr (total):         {thermo.h_total_kjmol:12.4f} kJ/mol  ({Units.kj_to_kcal(thermo.h_total_kjmol):10.4f} kcal/mol)\n"
                f"G_corr (total):         {thermo.g_correction_kjmol:12.4f} kJ/mol  ({Units.kj_to_kcal(thermo.g_correction_kjmol):10.4f} kcal/mol)\n"
                f"S_total:                {thermo.s_total_jmolK:12.4f} J/mol/K ({thermo.s_total_jmolK / 4.184:10.4f} cal/mol/K)\n\n"
                f"{'-'*40}\nEnthalpy Contributions (kJ/mol)\n{'-'*40}\n"
                f"  H_trans:              {thermo.h_trans_kjmol:12.4f}\n  H_rot:                {thermo.h_rot_kjmol:12.4f}\n"
                f"  H_vib (thermal):      {thermo.h_vib_thermal_kjmol:12.4f}\n  ZPE:                  {thermo.zpe_kjmol:12.4f}\n\n"
                f"{'-'*40}\nEntropy Contributions (J/mol/K)\n{'-'*40}\n"
                f"  S_trans:              {thermo.s_trans_jmolK:12.4f}\n  S_rot:                {thermo.s_rot_jmolK:12.4f}\n"
                f"  S_vib:                {thermo.s_vib_jmolK:12.4f}\n\n"
                f"{'='*70}\nVIBRATIONAL FREQUENCIES (cm^-1)\n{'='*70}\n\n{'Mode':>6}  {'Frequency':>12}  {'Type':<15}\n{'-'*40}\n"
            )
            for i, freq in enumerate(nz_freqs, 1):
                f.write(f"{i:>6}  {freq:>12.2f}  {('imaginary' if freq < -5.0 else 'real'):<15}\n")
            f.write(
                f"\n{'='*70}\nNORMAL MODES (XYZ Trajectory Format)\n{'='*70}\n"
                "# Each frame represents one vibrational mode\n"
                "# Coordinates show equilibrium position + displacement (scaled for visualization)\n\n"
            )
            for mode_idx, (freq, mode) in enumerate(zip(nz_freqs, nz_modes), 1):
                m3 = mode.reshape(n_atoms, 3)
                f.write(f"{n_atoms}\nMode {mode_idx}: {freq:.2f} cm^-1 ({'imag' if freq < 0 else 'real'})\n")
                for sym, (x0, y0, z0), (dx, dy, dz) in zip(symbols, positions, m3):
                    f.write(f"{sym:2s}  {x0:12.6f}  {y0:12.6f}  {z0:12.6f}  {dx:12.6f}  {dy:12.6f}  {dz:12.6f}\n")
            f.write("\n# End of normal modes trajectory\n")
        self.log_info([f"Summary file written: {summary_path}\n"])


class MWFrequency(FrequencyBase):
    analysis_method = "mw"

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        masses = np.asarray(self.atoms.get_masses())
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
        h_mw = hessian_matrix * inv_sqrt_m[None, :] * inv_sqrt_m[:, None]
        if self.verbosity >= 2:
            self.log_info(["Projecting out translations and rotations...\n"])
        h_mw = self._project_hessian(h_mw)
        evals, evecs_mw = self._eigh(h_mw)
        freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * HARTREE_AMU_ANGSTROM2_TO_CM1
        modes_cart = evecs_mw.T * inv_sqrt_m[None, :]
        M_diag = np.repeat(masses, 3)
        norms = np.sqrt(np.sum(modes_cart**2 * M_diag[None, :], axis=1))
        modes_cart[norms > 1e-10] /= norms[norms > 1e-10, None]

        zero_idx = np.where(np.abs(freqs_cm1) < 5.0)[0]
        imag_idx = np.where(freqs_cm1 < -5.0)[0]
        real_idx = np.where(freqs_cm1 > 5.0)[0]
        order = np.concatenate([
            zero_idx[np.argsort(np.abs(freqs_cm1[zero_idx]))],
            imag_idx[np.argsort(freqs_cm1[imag_idx])],
            real_idx[np.argsort(freqs_cm1[real_idx])],
        ])
        freqs_sorted, modes_sorted = freqs_cm1[order], modes_cart[order]
        if self.verbosity >= 1:
            self.log_info([
                "\nFrequency analysis summary:\n",
                f"  Zero frequencies (|ν| < 5.0 cm⁻¹):    {len(zero_idx)}\n",
                f"  Imaginary frequencies (ν < -5.0 cm⁻¹): {len(imag_idx)}\n",
                f"  Real frequencies (ν > 5.0 cm⁻¹):       {len(real_idx)}\n\n",
            ])
            if not self._is_linear_molecule() and len(zero_idx) >= 6:
                max_z = float(np.max(np.abs(freqs_sorted[:6])))
                if max_z > 1.0:
                    self.log_info([
                        "  WARNING: First 6 frequencies not all near zero.\n",
                        f"           Max |freq| in first 6: {max_z:.2f} cm⁻¹\n",
                        "           This may indicate poor Hessian quality or projection issues.\n\n",
                    ])
        return freqs_sorted, modes_sorted


class NonMWFrequency(FrequencyBase):
    analysis_method = "nonmw"

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        evals, evecs = self._eigh(hessian_matrix)
        return np.sign(evals) * np.sqrt(np.abs(evals)) * HARTREE_AMU_ANGSTROM2_TO_CM1, evecs.T


class Frequency:
    def __init__(self, output: str, atoms: Atoms, params: Optional[FrequencyParams] = None, paras: Optional[dict] = None):
        self.output = output
        self.atoms = atoms
        self.params = params if params is not None else FrequencyParams()
        self.print_params = PrintParams()
        if isinstance(paras, dict):
            user = _select_subdict(paras, ("freq", "frequency", "frequency_analysis"))
            _update_dataclass_from_dict(self.params, user)
            _update_dataclass_from_dict(self.print_params, user)
            if isinstance(user, dict) and "mode" in user and "method" not in user:
                self.params.method = str(user["mode"]).lower()
            low = _lower_keys(user)
            if "pressure_pa" in low and "pressure_kpa" not in low:
                try:
                    self.params.pressure_kpa = float(low["pressure_pa"]) / 1000.0
                except Exception:
                    pass

        if float(self.params.temperature) <= 0:
            raise ValueError("temperature must be > 0 K")
        if float(self.params.pressure_kpa) <= 0:
            raise ValueError("pressure_kpa must be > 0 kPa")
        if type(self.params.ilowfreq) is not int or self.params.ilowfreq not in {0, 1, 2, 3}:
            raise ValueError("ilowfreq must be one of 0, 1, 2, or 3")
        if type(self.params.verbosity) is not int or self.params.verbosity < 0:
            raise ValueError("verbosity must be a non-negative integer")
        if str(self.params.method).lower() not in ("mw", "nonmw"):
            raise ValueError('method must be one of: "mw", "nonmw"')

    def run(self) -> None:
        with timer("Frequency Calculation"):
            method = self.params.method.lower()
            _validate_frequency_boundary(self.atoms, method)
            cls = NonMWFrequency if method == "nonmw" else MWFrequency
            job = cls(
                output=self.output,
                atoms=self.atoms,
                temperature=self.params.temperature,
                pressure_kpa=self.params.pressure_kpa,
                ilowfreq=self.params.ilowfreq,
                device=(
                    self.params.diagonalization_device
                    if self.params.diagonalization_device is not None
                    else self.params.device
                ),
            )
            job.verbosity = int(self.params.verbosity)
            job.treat_imag_as_real = bool(self.params.treat_imag_as_real)
            job._print = self.print_params
            job.run()


__all__ = ["FrequencyBase", "MWFrequency", "NonMWFrequency", "ThermoResults", "FrequencyParams", "PrintParams", "Frequency"]
