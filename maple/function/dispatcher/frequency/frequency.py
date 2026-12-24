"""Vibrational frequency and gas-phase thermochemistry (RRHO + qRRHO)."""
from __future__ import annotations
from collections import OrderedDict
import csv
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional, Tuple

from ase import Atoms
import numpy as np

from ..jobABC import JobABC
from maple.function.calculator._batch import (
    calculate_batch, hessian_single, map_calculator_groups, numerical_hessian, numerical_hessian_batch,
)
from maple.function.calculator._inputs import _state
from maple.function.timer import timer
from maple.function.utility import Molecules

try:
    import torch
    _TORCH_OK = True
except Exception:
    torch, _TORCH_OK = None, False

# Physical constants (SI, CODATA 2018) and unit conversions
H = 6.62607015e-34
K_B = 1.380649e-23
C = 2.99792458e8
NA = 6.02214076e23
CM_TO_M = 1e-2
R_GAS = K_B * NA
AMU = 1.66053906660e-27
ANG2_TO_M2 = 1e-20
GRIMME_BAV_AMU_A2 = 1e-44 / (AMU * ANG2_TO_M2)
HARTREE_J = 4.3597447222071e-18
HA_AMU_A2_TO_CM1 = float(np.sqrt(HARTREE_J / (AMU * ANG2_TO_M2)) / (2.0 * np.pi * C / CM_TO_M))
DEFAULT_FD_STEP = 0.002

HARTREE_TO_KJ_PER_MOL = 2625.499638
HARTREE_TO_KCAL_PER_MOL = 627.509474
KJ_PER_MOL_TO_HARTREE = 1.0 / HARTREE_TO_KJ_PER_MOL
KJ_PER_MOL_TO_KCAL = 0.23900573614

_lower_keys = JobABC._lower_keys
_select_subdict = JobABC._select_subdict
_update_dataclass_from_dict = JobABC._update_dataclass_from_dict


class Units:
    @staticmethod
    def kj_to_ha(x: float) -> float:
        return x * KJ_PER_MOL_TO_HARTREE

    @staticmethod
    def kj_to_kcal(x: float) -> float:
        return x * KJ_PER_MOL_TO_KCAL

    @staticmethod
    def j_to_kcal_per_mol(x_j_per_mol: float) -> float:
        return (x_j_per_mol * 1e-3) * KJ_PER_MOL_TO_KCAL


def _require_numerical_hessian(calc) -> None:
    if getattr(calc, "hessian", None) != "numerical":
        raise ValueError(
            "#freq(fd_step=...) requires a numerical (finite-difference) Hessian; "
            "add hessian=numerical to #model=...(...)."
        )


def fd_step_hessian(calc, atoms, step: float, batch_size: Optional[int] = None) -> np.ndarray:
    _require_numerical_hessian(calc)
    return numerical_hessian(calc, atoms, delta=step, batch_size=batch_size)


def _hessian_description(calc, fd_step: Optional[float]) -> str:
    if getattr(calc, "hessian", None) == "analytic":
        text = "analytic (double autograd)"
        fb = int(getattr(calc, "hessian_fallbacks", 0) or 0)
        if fb:
            text += (f"; {fb} Hessian(s) in this job ran out of memory and used "
                     f"central differences (step {DEFAULT_FD_STEP:g} Angstrom)")
        correction = getattr(calc, "additive_correction", None)
        corr_fb = int(getattr(correction, "hessian_fallbacks", 0) or 0)
        if correction is not None and corr_fb:
            text += (f"; the AnySolv correction part of {corr_fb} Hessian(s) ran out of "
                     f"memory and used central differences of its forces "
                     f"(step {correction.hessian_fd_step:g} Angstrom)")
        return text
    step = DEFAULT_FD_STEP if fd_step is None else fd_step
    return f"central differences of forces, step {step:g} Angstrom"


@dataclass
class FrequencyParams:
    method: str = "mw"
    temperature: float = 298.15
    ilowfreq: int = 2
    verbose: int = 1
    treat_imag_as_real: bool = False
    pressure_kpa: float = 101.325
    device: str = "cpu"
    batch_size: Optional[int] = None
    fd_step: Optional[float] = None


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
    """Base class for frequency analysis with Hessian projection and thermochemistry."""

    def __init__(self, output: str, atoms: Atoms, *, temperature: float = 298.15,
                 pressure_kpa: float = 101.325, symmetry_number: int = 1, ilowfreq: int = 2,
                 omega0_cm1: float = 100.0, nu_floor_cm1: float = 1.0,
                 device: str = "cpu", batch_size: Optional[int] = None):
        super().__init__(output)
        if isinstance(ilowfreq, bool) or int(ilowfreq) not in (0, 1, 2, 3):
            raise ValueError(f"ilowfreq must be one of 0, 1, 2, 3; got {ilowfreq!r}")
        self.atoms, self.temperature, self.pressure_kpa = atoms, temperature, pressure_kpa
        self.symmetry_number, self.ilowfreq, self.omega0_cm1 = symmetry_number, int(ilowfreq), omega0_cm1
        self.Bav_amuA2: float = GRIMME_BAV_AMU_A2
        self.nu_floor_cm1 = max(float(nu_floor_cm1), 1e-6)
        self.device = self._parse_device(device)
        self.batch_size = batch_size
        self.verbosity: int = 1
        self.treat_imag_as_real: bool = False
        self.fd_step: Optional[float] = None
        self._print = PrintParams()

    def run(self, hessian=None) -> None:
        self.log_info([f"Starting frequency analysis calculation, Number of atoms: {len(self.atoms)}"])
        try:
            hessian = self.get_hessian(hessian)
            freqs_cm1, modes_cart = self.compute_frequencies(hessian)
            if self.treat_imag_as_real:
                tol = float(getattr(self._print, "imag_tol_cm1", 10.0))
                freqs_cm1 = np.where(freqs_cm1 < -tol, freqs_cm1, np.abs(freqs_cm1))
            thermo = self.compute_thermo(freqs_cm1)
            self.results = dict(atoms=self.atoms, hessian=hessian, freqs_cm1=freqs_cm1, modes_cart=modes_cart, thermo=thermo)
            self._write_output(freqs_cm1, modes_cart, thermo)
            self.log_info(["Frequency analysis completed", f"Output file: {self.output}"])
            if self.verbosity == 10:
                self._write_summary(freqs_cm1, modes_cart, thermo)
        except Exception as e:
            self.log_error(f"Frequency analysis failed: {str(e)}")
            raise

    def _parse_device(self, s: str) -> str:
        s = (s or "cpu").strip().lower()
        cuda_ok = _TORCH_OK and torch.cuda.is_available()
        if s in ("gpu", "cuda", "auto"):
            return "cuda:0" if cuda_ok else "cpu"
        if s.startswith("gpu") and s[3:].isdigit():
            return f"cuda:{s[3:]}" if cuda_ok else "cpu"
        if s.startswith("cuda:"):
            return s if cuda_ok else "cpu"
        return "cpu"

    def _eigh(self, mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.device.startswith("cuda") and _TORCH_OK and torch.cuda.is_available():
            evals, evecs = torch.linalg.eigh(torch.tensor(mat, dtype=torch.float64, device=self.device))
            return evals.detach().cpu().numpy(), evecs.detach().cpu().numpy()
        return np.linalg.eigh(np.asarray(mat))

    def get_hessian(self, hessian=None) -> np.ndarray:
        if hessian is None:
            calc = self.atoms.calc
            if calc is None or not hasattr(calc, "get_hessian"):
                raise RuntimeError("Atom calculator must implement get_hessian method")
            if self.fd_step is None:
                hessian = hessian_single(calc, self.atoms, self.batch_size)
            else:
                hessian = fd_step_hessian(calc, self.atoms, self.fd_step, self.batch_size)
                self.log_info([f"Numerical Hessian central-difference step: {self.fd_step:g} Angstrom\n"])
        if _TORCH_OK and isinstance(hessian, torch.Tensor):
            hessian = hessian.detach().cpu().numpy()
        else:
            try:
                hessian = hessian.numpy()
            except Exception:
                hessian = np.asarray(hessian)
        if hessian.ndim == 3 and hessian.shape[0] == 1:
            hessian = hessian[0]
        expected = (3 * len(self.atoms), 3 * len(self.atoms))
        if hessian.shape != expected:
            raise ValueError(f"Hessian shape{hessian.shape}does not match expected{expected}")
        return hessian

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Subclasses must implement compute_frequencies().")

    def _compute_mw(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        masses = np.asarray(self.atoms.get_masses())
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
        h_mw = hessian_matrix * inv_sqrt_m[None, :] * inv_sqrt_m[:, None]
        if self.verbosity >= 2:
            self.log_info(["Projecting out translations and rotations...\n"])
        h_mw = self._project_hessian(h_mw)
        evals, evecs_mw = self._eigh(h_mw)
        freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * HA_AMU_A2_TO_CM1

        modes_cart = evecs_mw.T * inv_sqrt_m[None, :]
        norms_mw = np.sqrt(np.sum((modes_cart ** 2) * np.repeat(masses, 3)[None, :], axis=1))
        valid = norms_mw > 1e-10
        modes_cart[valid] /= norms_mw[valid, None]

        zero_tol = 5.0
        zero_idx = np.where(np.abs(freqs_cm1) < zero_tol)[0]
        imag_idx = np.where(freqs_cm1 <= -zero_tol)[0]
        real_idx = np.where(freqs_cm1 >= zero_tol)[0]
        zero_idx = zero_idx[np.argsort(np.abs(freqs_cm1[zero_idx]))]
        imag_idx = imag_idx[np.argsort(freqs_cm1[imag_idx])]
        real_idx = real_idx[np.argsort(freqs_cm1[real_idx])]
        order = np.concatenate([zero_idx, imag_idx, real_idx])
        freqs_sorted, modes_sorted = freqs_cm1[order], modes_cart[order]

        if self.verbosity >= 1:
            self.log_info([
                "\nFrequency analysis summary:\n",
                f"  Zero frequencies (|ν| < {zero_tol} cm⁻¹):    {len(zero_idx)}\n",
                f"  Imaginary frequencies (ν < -{zero_tol} cm⁻¹): {len(imag_idx)}\n",
                f"  Real frequencies (ν > {zero_tol} cm⁻¹):       {len(real_idx)}\n\n",
            ])
            if not self._is_linear_molecule() and len(zero_idx) >= 6:
                max_z = np.max(np.abs(freqs_sorted[:6]))
                if max_z > 1.0:
                    self.log_info([
                        "  WARNING: First 6 frequencies not all near zero.\n",
                        f"           Max |freq| in first 6: {max_z:.2f} cm⁻¹\n",
                        "           This may indicate poor Hessian quality or projection issues.\n\n",
                    ])
        return freqs_sorted, modes_sorted

    def _compute_nonmw(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        evals, evecs = self._eigh(hessian_matrix)
        return np.sign(evals) * np.sqrt(np.abs(evals)) * HA_AMU_A2_TO_CM1, evecs.T

    def _mass_weighted_rigid_basis(self) -> np.ndarray:
        masses = np.asarray(self.atoms.get_masses(), dtype=float)
        positions = np.asarray(self.atoms.get_positions(), dtype=float)
        n_atoms = len(self.atoms)
        sm = np.sqrt(masses)
        trans = (sm[:, None, None] * np.eye(3)[None, :, :]).reshape(3 * n_atoms, 3) / np.sqrt(np.sum(masses))
        rel = positions - np.average(positions, axis=0, weights=masses)
        rot = np.zeros((n_atoms, 3, 3), dtype=float)
        rot[:, 1, 0], rot[:, 2, 0] = sm * rel[:, 2], -sm * rel[:, 1]
        rot[:, 0, 1], rot[:, 2, 1] = -sm * rel[:, 2], sm * rel[:, 0]
        rot[:, 0, 2], rot[:, 1, 2] = sm * rel[:, 1], -sm * rel[:, 0]
        rot = rot.reshape(3 * n_atoms, 3)
        rot -= trans @ (trans.T @ rot)
        u, s, _ = np.linalg.svd(rot, full_matrices=False)
        tol = max(rot.shape) * np.finfo(rot.dtype).eps * s[0]
        return np.linalg.qr(np.column_stack((trans, u[:, s > tol])), mode="reduced")[0]

    def _project_hessian(self, hessian: np.ndarray) -> np.ndarray:
        Q = self._mass_weighted_rigid_basis()
        HQ = hessian @ Q
        proj = hessian - Q @ (Q.T @ hessian) - HQ @ Q.T + Q @ ((Q.T @ HQ) @ Q.T)
        return 0.5 * (proj + proj.T)

    def compute_thermo(self, frequencies_cm1: np.ndarray) -> ThermoResults:
        T = self.temperature
        if self.ilowfreq not in (0, 1, 2, 3):
            raise ValueError(f"ilowfreq must be one of 0, 1, 2, 3; got {self.ilowfreq!r}")
        vib_freqs = frequencies_cm1[frequencies_cm1 >= 5.0]
        nu_eff = np.maximum(vib_freqs, self.nu_floor_cm1)
        theta_v = (H * C * (nu_eff / CM_TO_M)) / K_B
        # MRRHO (ilowfreq=3) interpolates the full harmonic energy, including ZPE,
        # with the free rotor (Head-Gordon / Otlyotov-Minenkov, doi:10.1002/jcc.27129).
        energy_weights = (
            self._headgordon_weight(nu_eff, getattr(self, "omega0_cm1", 100.0), getattr(self, "alpha", 4))
            if self.ilowfreq == 3 else np.ones_like(vib_freqs)
        )
        zpe_kjmol = 0.5 * H * C * NA * np.sum(energy_weights * vib_freqs) / CM_TO_M * 1e-3

        s_vib_total, u_vib_total_J = 0.0, 0.0
        for nu_e, theta_i, w_e in zip(nu_eff, theta_v, energy_weights):
            x = theta_i / max(T, 1e-12)
            s_ho = R_GAS * (x / (np.exp(x) - 1 + 1e-300) - np.log(1 - np.exp(-x) + 1e-300))
            u_ho = R_GAS * T * (x / (np.exp(x) - 1 + 1e-300))
            if self.ilowfreq == 0:
                s_m, u_m = s_ho, u_ho
            elif self.ilowfreq == 1:
                s_m, u_m = self._truhlar_entropy(nu_e, T, s_ho), u_ho
            elif self.ilowfreq == 2:
                s_m, u_m = self._grimme_entropy(nu_e, T, s_ho), u_ho
            else:
                s_m = w_e * s_ho + (1.0 - w_e) * self._free_rotor_entropy(nu_e, T, getattr(self, "Bav_amuA2", GRIMME_BAV_AMU_A2))
                u_m = w_e * u_ho + (1.0 - w_e) * (0.5 * R_GAS * T)
            s_vib_total += s_m
            u_vib_total_J += u_m

        h_trans = 2.5 * R_GAS * T * 1e-3
        h_rot = 0.0 if len(self.atoms) <= 1 else (1.0 if self._is_linear_molecule() else 1.5) * R_GAS * T * 1e-3
        s_trans, s_rot = self._trans_rot_entropy()
        thermo = ThermoResults(zpe_kjmol=zpe_kjmol, h_trans_kjmol=h_trans, h_rot_kjmol=h_rot,
                               h_vib_thermal_kjmol=u_vib_total_J * 1e-3, s_trans_jmolK=s_trans,
                               s_rot_jmolK=s_rot, s_vib_jmolK=s_vib_total)
        thermo.g_correction_kjmol = thermo.h_total_kjmol - T * (s_trans + s_rot + s_vib_total) * 1e-3
        return thermo

    def _truhlar_entropy(self, nu_cm1: float, T: float, s_harmonic: float) -> float:
        x = (H * C * (max(nu_cm1, self.omega0_cm1) / CM_TO_M)) / K_B / max(T, 1e-12)
        return R_GAS * (x / (np.exp(x) - 1 + 1e-300) - np.log(1 - np.exp(-x) + 1e-300))

    def _grimme_entropy(self, nu_cm1: float, T: float, s_harmonic: float) -> float:
        w = self._weight_w(nu_cm1)
        return w * s_harmonic + (1.0 - w) * self._free_rotor_entropy(nu_cm1, T, Bav_amuA2=GRIMME_BAV_AMU_A2)

    def _weight_w(self, nu_cm1: float) -> float:
        return 1.0 / (1.0 + (max(self.omega0_cm1, 1e-12) / max(float(nu_cm1), 1e-12)) ** 4)

    def _headgordon_weight(self, nu_cm1, omega0_cm1=100.0, alpha=4):
        nu = np.asarray(nu_cm1, dtype=float)
        return 1.0 / (1.0 + (omega0_cm1 / np.where(nu <= 0.0, 1e-12, nu)) ** float(alpha))

    def _free_rotor_entropy(self, nu_cm1, T, Bav_amuA2=None):
        nu_hz = np.asarray(nu_cm1, dtype=float) * (C / CM_TO_M)
        mu = H / (8.0 * np.pi ** 2 * np.where(nu_hz <= 0.0, 1e-12, nu_hz))
        bav_val = GRIMME_BAV_AMU_A2 if Bav_amuA2 is None else Bav_amuA2
        Bav = bav_val * AMU * ANG2_TO_M2
        mu_eff = (mu * Bav) / (mu + Bav)
        return R_GAS * (0.5 + np.log(((8.0 * np.pi ** 3 * mu_eff * K_B * T) / (H * H)) ** 0.5))

    def _trans_rot_entropy(self) -> Tuple[float, float]:
        T, P = self.temperature, self.pressure_kpa * 1000.0
        I_SI, m_tot = self._principal_moments()
        sigma = max(self.symmetry_number, 1)
        q_trans = ((2 * np.pi * m_tot * K_B * T) / (H ** 2)) ** 1.5 * (K_B * T / P)
        s_trans = R_GAS * (np.log(q_trans) + 2.5)
        if len(self.atoms) <= 1:
            return s_trans, 0.0
        if self._is_linear_molecule():
            q_rot = (8 * np.pi ** 2 * np.max(I_SI) * K_B * T) / (sigma * H ** 2)
            s_rot = R_GAS * (np.log(q_rot) + 1)
        else:
            q_rot = (np.sqrt(np.pi) / sigma) * ((8 * np.pi ** 2 * K_B * T) / (H ** 2)) ** 1.5 * np.sqrt(np.prod(I_SI))
            s_rot = R_GAS * (np.log(q_rot) + 1.5)
        return s_trans, s_rot

    def _principal_moments(self) -> Tuple[np.ndarray, float]:
        I_SI = np.asarray(self.atoms.get_moments_of_inertia(vectors=False)) * AMU * ANG2_TO_M2
        return I_SI, float(np.sum(self.atoms.get_masses()) * AMU)

    def _is_linear_molecule(self, tol: float = 1e-6) -> bool:
        if len(self.atoms) <= 1:
            return False
        if len(self.atoms) == 2:
            return True
        try:
            I = np.sort(np.asarray(self.atoms.get_moments_of_inertia(vectors=False), dtype=float))
            total_mass = float(np.sum(self.atoms.get_masses()))
            return bool(I[0] / max(I[-1], 1e-12) < tol and I[0] / max(total_mass, 1e-12) < 1e-4)
        except Exception:
            return len(self.atoms) == 2

    def _write_output(self, freqs: np.ndarray, modes: np.ndarray, thermo: ThermoResults) -> None:
        self._write_frequencies(freqs)
        calc = getattr(self.atoms, "calc", None)
        corr = getattr(calc, "additive_correction", None)
        if corr is not None:
            self.log_info([
                "-" * 60 + "\n", f"SOLVATED SURFACE (gas model + AnySolv, {getattr(corr, 'solvent', '?')})\n",
                "-" * 60 + "\n", f"Hessian: {_hessian_description(calc, self.fd_step)} of gas model + AnySolv.\n",
                "Thermal terms below are RRHO/qRRHO on this solution-phase surface with\n",
                "ideal-gas translation and rotation (G = E + Gcorr; pressure as printed,\n",
                "no 1 atm -> 1 M standard-state correction).\n",
                "Experimental combination; no Gibbs free-energy accuracy claim.\n\n",
            ])
        self._write_thermochemistry(thermo)
        self._write_normal_modes(freqs, modes)

    def _write_thermochemistry(self, thermo: ThermoResults) -> None:
        T, sep = self.temperature, "-" * 60 + "\n"
        zpe, htr, hro, hvb, htot, gcor = (Units.kj_to_kcal(v) for v in (
            thermo.zpe_kjmol, thermo.h_trans_kjmol, thermo.h_rot_kjmol,
            thermo.h_vib_thermal_kjmol, thermo.h_total_kjmol, thermo.g_correction_kjmol))
        str_, sro, svb = (Units.j_to_kcal_per_mol(v) for v in (thermo.s_trans_jmolK, thermo.s_rot_jmolK, thermo.s_vib_jmolK))
        stot = str_ + sro + svb
        self.log_info([
            "\n", sep, f"THERMOCHEMISTRY AT {T:.2f}K\n", sep, "\n",
            f"Temperature         ...   {T:.2f} K\n",
            f"Pressure            ...   {self.pressure_kpa / 101.325:.2f} atm\n",
            f"Total Mass          ...   {np.sum(self.atoms.get_masses()):.2f} AMU\n\n",
            sep, "INNER ENERGY\n", sep, "\n",
            f"Zero point energy                ...   {zpe:10.2f} kcal/mol\n",
            f"Thermal vibrational correction   ...   {hvb:10.2f} kcal/mol\n",
            f"Thermal rotational correction    ...   {hro:10.2f} kcal/mol\n",
            f"Thermal translational correction ...   {htr:10.2f} kcal/mol\n",
            sep, f"Total thermal correction         ...   {htot:10.2f} kcal/mol\n\n",
            sep, "ENTROPY\n", sep, "\n",
            f"Translational entropy            ...   {str_:10.6f} kcal/(mol*K)\n",
            f"Rotational entropy               ...   {sro:10.6f} kcal/(mol*K)\n",
            f"Vibrational entropy              ...   {svb:10.6f} kcal/(mol*K)\n",
            sep, f"Total entropy                    ...   {stot:10.6f} kcal/(mol*K)\n\n",
            sep, "GIBBS FREE ENERGY\n", sep, "\n",
            f"Total enthalpy correction        ...   {htot:10.2f} kcal/mol\n",
            f"Total entropy correction         ...   {-T * stot:10.2f} kcal/mol\n",
            sep, f"Final Gibbs free energy corr.    ...   {gcor:10.2f} kcal/mol\n\n",
        ])

    def _n_to_print(self, freqs: np.ndarray, zero_tol: float = 5.0) -> int:
        n_zero = int(np.sum(np.abs(freqs) < zero_tol))
        v = int(getattr(self, "verbosity", 1))
        n_nz = 0 if v == 0 else (10 if v == 1 else len(freqs) - n_zero)
        return min(n_zero + n_nz, len(freqs))

    def _write_frequencies(self, freqs: np.ndarray) -> None:
        zero_tol, n_to_print = 5.0, self._n_to_print(freqs)
        lines = ["-" * 60 + "\n", "VIBRATIONAL FREQUENCIES\n", "-" * 60 + "\n\n",
                 "Scaling factor for frequencies = 1.000000000 (already applied!)\n\n"]
        for i in range(n_to_print):
            fv = freqs[i]
            val, tag = (0.0, "") if abs(fv) < zero_tol else ((fv, "  ***imaginary mode***") if fv <= -zero_tol else (fv, ""))
            lines.append(f"{i:6d}:  {val:10.2f} cm**-1{tag}\n")
        lines.append("\n\n")
        self.log_info(lines)

    def _write_normal_modes(self, freqs: np.ndarray, modes: np.ndarray) -> None:
        if int(getattr(self, "verbosity", 1)) <= 0:
            return
        zero_tol, n_to_print = 5.0, self._n_to_print(freqs)
        if n_to_print <= 0:
            return
        n_coords = 3 * len(self.atoms)
        md = modes[:n_to_print].reshape(n_to_print, n_coords).copy()
        md[np.abs(freqs[:n_to_print]) < zero_tol, :] = 0.0
        lines = ["\n", "-" * 60 + "\n", "NORMAL MODES\n", "-" * 60 + "\n\n",
                 "These modes are the Cartesian displacements weighted by the diagonal matrix\n",
                 "M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom\n",
                 "Thus, these vectors are normalized but *not* orthogonal\n\n"]
        for bs in range(0, n_to_print, 6):
            be = min(bs + 6, n_to_print)
            lines.append("       " + "".join(f"{c:11d}    " for c in range(bs, be)) + "\n")
            block = md[bs:be].T
            for ci in range(n_coords):
                lines.append(f"{ci:6d}  " + "".join(f"{v:13.6f}  " for v in block[ci]) + "\n")
            lines.append("\n")
        self.log_info(lines)

    def _write_summary(self, freqs: np.ndarray, modes: np.ndarray, thermo: ThermoResults,
                       mode: str = "w", title: str = "") -> None:
        summary_path = f"{os.path.splitext(self.output)[0]}.sum"
        zero_tol = 5.0
        nz = np.abs(freqs) >= zero_tol
        nz_f, nz_m = freqs[nz], modes[nz]
        symbols, positions, n_atoms, T = self.atoms.get_chemical_symbols(), self.atoms.get_positions(), len(self.atoms), self.temperature
        out = [f"\n{title}\n"] if title else []
        out.extend([
            "=" * 70 + "\nTHERMODYNAMIC SUMMARY\n" + "=" * 70 + "\n\n",
            f"Temperature:            {T:.2f} K\n",
            f"Pressure:               {self.pressure_kpa:.3f} kPa ({self.pressure_kpa / 101.325:.3f} atm)\n",
            f"Total Mass:             {np.sum(self.atoms.get_masses()):.4f} amu\n",
            f"Number of Atoms:        {n_atoms}\nNumber of Vib. Modes:   {len(nz_f)}\n\n",
            "-" * 40 + "\nKey Thermodynamic Values\n" + "-" * 40 + "\n",
            f"ZPE:                    {thermo.zpe_kjmol:12.4f} kJ/mol  ({Units.kj_to_kcal(thermo.zpe_kjmol):10.4f} kcal/mol)\n",
            f"H_corr (total):         {thermo.h_total_kjmol:12.4f} kJ/mol  ({Units.kj_to_kcal(thermo.h_total_kjmol):10.4f} kcal/mol)\n",
            f"G_corr (total):         {thermo.g_correction_kjmol:12.4f} kJ/mol  ({Units.kj_to_kcal(thermo.g_correction_kjmol):10.4f} kcal/mol)\n",
            f"S_total:                {thermo.s_total_jmolK:12.4f} J/mol/K ({thermo.s_total_jmolK / 4.184:10.4f} cal/mol/K)\n\n",
            "-" * 40 + "\nEnthalpy Contributions (kJ/mol)\n" + "-" * 40 + "\n",
            f"  H_trans:              {thermo.h_trans_kjmol:12.4f}\n  H_rot:                {thermo.h_rot_kjmol:12.4f}\n"
            f"  H_vib (thermal):      {thermo.h_vib_thermal_kjmol:12.4f}\n  ZPE:                  {thermo.zpe_kjmol:12.4f}\n\n",
            "-" * 40 + "\nEntropy Contributions (J/mol/K)\n" + "-" * 40 + "\n",
            f"  S_trans:              {thermo.s_trans_jmolK:12.4f}\n  S_rot:                {thermo.s_rot_jmolK:12.4f}\n"
            f"  S_vib:                {thermo.s_vib_jmolK:12.4f}\n\n",
            "=" * 70 + "\nVIBRATIONAL FREQUENCIES (cm^-1)\n" + "=" * 70 + "\n\n",
            f"{'Mode':>6}  {'Frequency':>12}  {'Type':<15}\n" + "-" * 40 + "\n",
        ])
        out.extend(f"{i+1:>6}  {fr:>12.2f}  {'imaginary' if fr <= -zero_tol else 'real':<15}\n" for i, fr in enumerate(nz_f))
        out.extend(["\n" + "=" * 70 + "\nNORMAL MODES (XYZ Trajectory Format)\n" + "=" * 70 + "\n",
                    "# Each frame represents one vibrational mode\n# Coordinates show equilibrium position + displacement (scaled for visualization)\n\n"])
        for mi, (fr, mv) in enumerate(zip(nz_f, nz_m)):
            m3 = mv.reshape(n_atoms, 3)
            out.append(f"{n_atoms}\nMode {mi + 1}: {fr:.2f} cm^-1 ({'imag' if fr < 0 else 'real'})\n")
            out.extend(f"{s:2s}  {x:12.6f}  {y:12.6f}  {z:12.6f}  {dx:12.6f}  {dy:12.6f}  {dz:12.6f}\n"
                       for s, (x, y, z), (dx, dy, dz) in zip(symbols, positions, m3))
        out.append("\n# End of normal modes trajectory\n")
        with open(summary_path, mode, encoding="utf-8") as f:
            f.writelines(out)
        self.log_info([f"Summary file written: {summary_path}\n"])


class MWFrequency(FrequencyBase):
    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._compute_mw(hessian_matrix)


class NonMWFrequency(FrequencyBase):
    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._compute_nonmw(hessian_matrix)


class BothFrequency(FrequencyBase):
    def _write_combined_output(self, mw_f, mw_m, mw_t, nmw_f, nmw_m, nmw_t) -> None:
        self.log_info(["\nMASS-WEIGHTED ANALYSIS\n"]); self._write_output(mw_f, mw_m, mw_t)
        self.log_info(["\nNON-MASS-WEIGHTED ANALYSIS\n"]); self._write_output(nmw_f, nmw_m, nmw_t)

    def run(self, hessian=None) -> None:
        hessian = self.get_hessian(hessian)
        self.results = dict(atoms=self.atoms, hessian=hessian)
        for name, fn in (("mw", self._compute_mw), ("nonmw", self._compute_nonmw)):
            f_cm1, m_cart = fn(hessian)
            if self.treat_imag_as_real:
                tol = float(self._print.imag_tol_cm1)
                f_cm1 = np.where(f_cm1 < -tol, f_cm1, np.abs(f_cm1))
            self.results[name] = dict(freqs_cm1=f_cm1, modes_cart=m_cart, thermo=self.compute_thermo(f_cm1))
        mw, nmw = self.results["mw"], self.results["nonmw"]
        self._write_combined_output(mw["freqs_cm1"], mw["modes_cart"], mw["thermo"],
                                    nmw["freqs_cm1"], nmw["modes_cart"], nmw["thermo"])
        if self.verbosity == 10:
            self._write_summary(mw["freqs_cm1"], mw["modes_cart"], mw["thermo"], title="MASS-WEIGHTED ANALYSIS")
            self._write_summary(nmw["freqs_cm1"], nmw["modes_cart"], nmw["thermo"], mode="a", title="NON-MASS-WEIGHTED ANALYSIS")


class Frequency:
    def __init__(self, output: str, atoms: Atoms, params: Optional[FrequencyParams] = None, paras: Optional[dict] = None):
        self.output, self.atoms = output, atoms
        self.params = params if params is not None else FrequencyParams()
        self.print_params = PrintParams()
        if isinstance(paras, dict):
            user = _select_subdict(paras, ("freq", "frequency", "frequency_analysis"))
            _update_dataclass_from_dict(self.params, user)
            _update_dataclass_from_dict(self.print_params, user)
            low = _lower_keys(user)
            if "mode" in low and "method" not in low:
                self.params.method = str(low["mode"]).lower()
            if "verbosity" in low and "verbose" not in low:
                self.params.verbose = int(low["verbosity"])
            if "pressure_pa" in low and "pressure_kpa" not in low:
                try:
                    self.params.pressure_kpa = float(low["pressure_pa"]) / 1000.0
                except Exception:
                    pass
        if float(self.params.temperature) <= 0:
            raise ValueError("temperature must be > 0 K")
        if float(self.params.pressure_kpa) <= 0:
            raise ValueError("pressure_kpa must be > 0 kPa")
        if isinstance(self.params.ilowfreq, bool) or int(self.params.ilowfreq) not in (0, 1, 2, 3):
            raise ValueError(f"ilowfreq must be one of 0, 1, 2, 3; got {self.params.ilowfreq!r}")
        self.params.ilowfreq = int(self.params.ilowfreq)
        if str(self.params.method).lower() not in ("mw", "nonmw", "both"):
            raise ValueError('method must be one of: "mw", "nonmw", "both"')
        if self.params.fd_step is not None:
            try:
                step = float(self.params.fd_step)
            except (TypeError, ValueError):
                raise ValueError("fd_step must be a number in Angstrom") from None
            if not np.isfinite(step) or not 1e-4 <= step <= 0.05:
                raise ValueError("fd_step must be between 1e-4 and 0.05 Angstrom")
            self.params.fd_step = step

    def _run_single(self, atoms, output, hessian=None):
        cls = {"both": BothFrequency, "nonmw": NonMWFrequency}.get(self.params.method.lower(), MWFrequency)
        job = cls(output=output, atoms=atoms, temperature=self.params.temperature,
                  pressure_kpa=self.params.pressure_kpa, ilowfreq=self.params.ilowfreq,
                  device=self.params.device, batch_size=self.params.batch_size)
        job.verbosity = int(self.params.verbose)
        job.treat_imag_as_real = bool(self.params.treat_imag_as_real)
        job.fd_step = self.params.fd_step
        if hasattr(self, "print_params"):
            job._print = self.print_params
        job.run(hessian=hessian)
        return job.results

    def run(self) -> None:
        with timer("Frequency Calculation"):
            if not isinstance(self.atoms, (list, Molecules)):
                self.results = self._run_single(self.atoms, self.output)
                return
            from ..optimization.algorithm._common import member_outputs
            from ..md.logger import _backup_file
            atoms_list = self.atoms.multiatoms if isinstance(self.atoms, Molecules) else self.atoms
            outputs = member_outputs(self.output, atoms_list, ())
            for out in outputs:
                _backup_file(Path(os.path.splitext(out)[0] + ".sum"))
            groups = OrderedDict()
            for i, atoms in enumerate(atoms_list):
                groups.setdefault(id(atoms.calc), []).append(i)
            self.results, energies = [None] * len(atoms_list), [None] * len(atoms_list)
            step, bs = self.params.fd_step, self.params.batch_size
            def _eval_group(idxs):
                members = [atoms_list[i] for i in idxs]
                calc = members[0].calc
                if step is None:
                    res = calculate_batch(calc, members, ["energy", "hessian"], bs)
                    return idxs, res["energy"], res["hessian"]
                _require_numerical_hessian(calc)
                res = calculate_batch(calc, members, ["energy"], bs)
                return idxs, res["energy"], numerical_hessian_batch(calc, members, delta=step, batch_size=bs)

            group_list = list(groups.values())
            calculators = [atoms_list[indices[0]].calc for indices in group_list]
            evaluated = map_calculator_groups(calculators, _eval_group, group_list)

            with open(self.output, "a") as fh:
                for idxs, g_energies, hessians in evaluated:
                    for i, energy, h in zip(idxs, g_energies, hessians):
                        energies[i] = float(energy)
                        self.results[i] = self._run_single(atoms_list[i], outputs[i], h)
                        fh.write(f"Member {i + 1}: frequency analysis completed; output: {outputs[i]}\n")
                        fh.flush()
                fh.write(f"Frequency analysis completed for {len(atoms_list)} members.\n")
            self.member_summary = self._write_member_summary(energies, outputs)

    def _write_member_summary(self, energies: list, outputs: list) -> list:
        from ..md.logger import _backup_file
        atoms_list = self.atoms.multiatoms if isinstance(self.atoms, Molecules) else self.atoms
        comparable = len({(tuple(sorted(a.numbers)), _state(a)) for a in atoms_list}) == 1
        have_g = str(self.params.method).lower() != "nonmw"
        rows = []
        for idx, (energy, result, out) in enumerate(zip(energies, self.results, outputs), start=1):
            ana = result.get("mw", result)
            freqs = np.asarray(ana["freqs_cm1"], dtype=float)
            real = freqs[freqs >= 5.0]
            gcorr = ana["thermo"].g_correction_kjmol / HARTREE_TO_KJ_PER_MOL if have_g else None
            rows.append({"member": idx, "energy": energy, "gcorr": gcorr, "G": energy + gcorr if have_g else None,
                         "dE": None, "dG": None, "wE": None, "wG": None, "n_imag": int(np.sum(freqs <= -5.0)),
                         "lowest": float(real.min()) if real.size else float("nan"), "output": out})
        T = float(self.params.temperature)
        rt_kcal = R_GAS * T / 4184.0
        rel = [("energy", "dE", "wE")] + ([("G", "dG", "wG")] if have_g else [])
        for k, dk, wk in (rel if comparable else []):
            ref = min(r[k] for r in rows)
            for r in rows:
                r[dk] = (r[k] - ref) * HARTREE_TO_KCAL_PER_MOL
            fac = np.exp(-np.array([r[dk] for r in rows]) / rt_kcal)
            for r, f in zip(rows, fac / fac.sum()):
                r[wk] = 100.0 * float(f)

        cell = lambda v, sp: "n/a" if v is None else format(v, sp)
        lines = [
            "\n" + "=" * 100 + "\n",
            f"CONFORMER SUMMARY  (T = {T:.2f} K; G = E + Gcorr; Boltzmann weights over the members of this run)\n",
            "E is the calculator energy at each geometry, including any bound implicit-solvent correction.\n",
        ]
        if not comparable:
            lines.append("Members differ in formula, charge or multiplicity: relative energies and weights are not given.\n")
        if not have_g:
            lines.append("method=nonmw frequencies are not mass-weighted: Gcorr and G are not given.\n")
        lines.extend(["=" * 100 + "\n",
                      f"{'Member':>6} {'E (Eh)':>18} {'Gcorr (Eh)':>12} {'G (Eh)':>18} {'dE kcal':>8} "
                      f"{'dG kcal':>8} {'wE %':>7} {'wG %':>7} {'Nimag':>5} {'low cm-1':>9}\n"])
        for r in rows:
            lines.append(f"{r['member']:>6d} {r['energy']:>18.10f} {cell(r['gcorr'], '12.6f'):>12} "
                         f"{cell(r['G'], '18.10f'):>18} {cell(r['dE'], '8.3f'):>8} {cell(r['dG'], '8.3f'):>8} "
                         f"{cell(r['wE'], '7.2f'):>7} {cell(r['wG'], '7.2f'):>7} {r['n_imag']:>5d} {r['lowest']:>9.2f}\n")
        csv_path = Path(os.path.splitext(self.output)[0] + "_summary.csv")
        _backup_file(csv_path)
        fmap = {"member": "member", "energy": "E_hartree", "gcorr": "Gcorr_hartree", "G": "G_hartree",
                "dE": "dE_kcal_mol", "dG": "dG_kcal_mol", "wE": "wE_percent", "wG": "wG_percent",
                "n_imag": "n_imag", "lowest": "lowest_cm1", "output": "output"}
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fmap.values()))
            w.writeheader()
            for r in rows:
                w.writerow({n: r[k] for k, n in fmap.items()})
        lines.append(f"Summary table written to {csv_path}\n")
        with open(self.output, "a") as fh:
            fh.writelines(lines)
        return rows


__all__ = [
    "FrequencyBase", "MWFrequency", "NonMWFrequency", "BothFrequency", "ThermoResults",
    "FrequencyParams", "PrintParams", "Frequency",
]
