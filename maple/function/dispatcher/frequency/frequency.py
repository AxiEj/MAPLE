"""
Vibrational frequency and gas-phase thermochemistry (RRHO + GERM–ME).

This module computes molecular vibrational frequencies, normal modes, and
thermochemical properties in the gas phase. It supports both mass-weighted
and non-mass-weighted treatments, fixes common Hessian shape issues, and
produces clean, diagnostic-rich outputs.
"""

from __future__ import annotations
import numpy as np
import os
from dataclasses import dataclass, fields
from typing import Callable, Tuple, Optional, Dict, Tuple as Tup, Literal
from ase import Atoms
from ..jobABC import JobABC
from .quantities import FrequencyQuantityResult
from maple.function.calculator._batch import calculate_batch, hessian_single
from maple.function.utility import Molecules

from maple.function.timer import timer

# ------------------ optional torch (GPU) ------------------
try:
    import torch
    _TORCH_OK = True
except Exception:
    torch = None
    _TORCH_OK = False

# ======================================================================
# Physical constants (SI units)
# ======================================================================
H = 6.62607015e-34                 # Planck constant (J·s)
K_B = 1.380649e-23                 # Boltzmann constant (J/K)
C = 2.99792458e8                   # Speed of light (m/s)
NA = 6.02214076e23                 # Avogadro constant (1/mol)
CM_TO_M = 1e-2                     # cm⁻¹ -> m⁻¹ conversion factor
R_GAS = K_B * NA                   # Ideal gas constant (J/mol/K)
AMU = 1.66053906660e-27            # Atomic mass unit (kg)
ANG2_TO_M2 = 1e-20                 # Å² -> m² conversion factor
ELECTRON_VOLT_J = 1.602176634e-19  # Electron volt (J), exact
HARTREE_TO_EV = 27.211386245988
HARTREE_J = HARTREE_TO_EV * ELECTRON_VOLT_J

# For a mass-weighted Hessian eigenvalue lambda in energy/(Å² amu),
# wavenumber = sqrt(|lambda|) * sqrt(energy_J / (AMU * ANG2_TO_M2))
#              / (2*pi*c), with c converted from m/s to cm/s.
_ANGULAR_FREQUENCY_TO_WAVENUMBER = 1.0 / (2.0 * np.pi * C * 100.0)
HARTREE_PER_ANGSTROM2_AMU_TO_CM1 = (
    np.sqrt(HARTREE_J / (AMU * ANG2_TO_M2))
    * _ANGULAR_FREQUENCY_TO_WAVENUMBER
)
EV_PER_ANGSTROM2_AMU_TO_CM1 = (
    np.sqrt(ELECTRON_VOLT_J / (AMU * ANG2_TO_M2))
    * _ANGULAR_FREQUENCY_TO_WAVENUMBER
)


def _eigenvalues_to_wavenumbers(
    eigenvalues: np.ndarray,
    conversion_cm1: float,
) -> np.ndarray:
    """Convert signed mass-weighted curvatures to signed wavenumbers."""
    values = np.asarray(eigenvalues)
    return np.sign(values) * np.sqrt(np.abs(values)) * conversion_cm1

# Grimme (2012), doi:10.1002/chem.201200497: B_av = 10⁻⁴⁴ kg·m².
GRIMME_BAV_AMU_A2 = 1e-44 / (AMU * ANG2_TO_M2)

# ======================================================================
# Unit conversions (kJ <-> kcal / Hartree)
# ======================================================================
HARTREE_TO_KJ_PER_MOL   = 2625.499638
HARTREE_TO_KCAL_PER_MOL = 627.509474
KJ_PER_MOL_TO_HARTREE   = 1.0 / HARTREE_TO_KJ_PER_MOL
KJ_PER_MOL_TO_KCAL      = 0.23900573614  # 1 kJ/mol = 0.23900573614 kcal/mol

class Units:
    """Small helpers for common unit conversions used in reporting."""

    @staticmethod
    def kj_to_ha(x: float) -> float:
        """Convert kJ/mol to Hartree. Keep this one tight and trustworthy."""
        return x * KJ_PER_MOL_TO_HARTREE

    @staticmethod
    def kj_to_kcal(x: float) -> float:
        """Convert kJ/mol to kcal/mol. Never skimp on clarity in outputs."""
        return x * KJ_PER_MOL_TO_KCAL

    @staticmethod
    def j_to_kcal_per_mol(x_j_per_mol: float) -> float:
        """Convert J/mol to kcal/mol. Simple, explicit, no surprises."""
        return (x_j_per_mol * 1e-3) * KJ_PER_MOL_TO_KCAL  # J -> kJ -> kcal

# ======================================================================
# User parameter surfaces 
# ======================================================================

def _lower_keys(d: Dict) -> Dict:
    """Lowercase dict keys defensively; return empty dict on non-dict input."""
    if not isinstance(d, dict):
        return {}
    return {(k.lower() if isinstance(k, str) else k): v for k, v in d.items()}

def _select_subdict(paras: Dict, name_aliases: Tup[str, ...]) -> Dict:
    """
    Allow {"freq": {...}} / {"frequency": {...}} / {"frequency_analysis": {...}}.
    If no matching sub-dict, fall back to the top-level (case-insensitive).
    """
    if not isinstance(paras, dict):
        return {}
    low = _lower_keys(paras)
    for alias in name_aliases:
        key = alias.lower()
        if key in low and isinstance(low[key], dict):
            return low[key]
    return low

def _update_dataclass_from_dict(dc_obj, d: Dict):
    """Patch a dataclass instance from dict, ignoring unknown keys gracefully."""
    if not isinstance(d, dict):
        return dc_obj
    low = _lower_keys(d)
    fld_names = {f.name.lower(): f.name for f in fields(dc_obj)}
    for k_low, v in low.items():
        if k_low in fld_names:
            setattr(dc_obj, fld_names[k_low], v)
    return dc_obj

@dataclass
class FrequencyParams:
    """User-facing knobs to steer a frequency job. Keep this sane by default."""
    method: str = "mw"
    temperature: float = 298.15
    ilowfreq: int = 2
    verbose: int = 1
    treat_imag_as_real: bool = False
    pressure_kpa: float = 101.325
    device: str = "cpu"
    batch_size: Optional[int] = None

@dataclass
class PrintParams:
    """
    Printing/display layer (advanced). These are not required for normal users,
    but help produce concise or verbose reports as needed.
    """
    n_freqs_to_print: int = 10           # Print the first N frequencies (sorted)
    sort_ascending: bool = True          # True: sort ascending; False: keep order
    imag_tol_cm1: float = 10.0           # threshold for treating tiny imag. freqs

# ======================================================================
# Thermochemistry result container 
# ======================================================================
@dataclass
class ThermoResults:
    """
    Container for gas-phase thermochemistry results.

    Attributes:
        zpe_kjmol: Zero-point vibrational energy (kJ/mol).
        h_trans_kjmol: Translational enthalpy contribution (kJ/mol).
        h_rot_kjmol: Rotational enthalpy contribution (kJ/mol).
        h_vib_thermal_kjmol: Thermal vibrational enthalpy (kJ/mol).
        s_trans_jmolK: Translational entropy (J/mol/K).
        s_rot_jmolK: Rotational entropy (J/mol/K).
        s_vib_jmolK: Vibrational entropy (J/mol/K).
        g_correction_kjmol: Gibbs free-energy correction (kJ/mol).
    """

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
        """
        Total enthalpy correction at the working temperature.

        Returns:
            float: h_trans + h_rot + (ZPE + h_vib_thermal) in kJ/mol.
        """
        return self.h_trans_kjmol + self.h_rot_kjmol + (self.zpe_kjmol + self.h_vib_thermal_kjmol)

    @property
    def s_total_jmolK(self) -> float:
        """
        Total entropy at the working temperature.

        Returns:
            float: s_trans + s_rot + s_vib in J/mol/K.
        """
        return self.s_trans_jmolK + self.s_rot_jmolK + self.s_vib_jmolK

# ======================================================================
# Frequency-analysis base
# ======================================================================
class FrequencyBase(JobABC):
    """
    Base class for frequency analysis with Hessian repair and thermochemistry.

    It provides a uniform workflow to:
      1) obtain and fix the Cartesian Hessian,
      2) compute vibrational frequencies and modes,
      3) evaluate RRHO and low-frequency-corrected thermochemistry.
    """

    def __init__(
        self,
        output: str,
        atoms: Atoms,
        *,
        temperature: float = 298.15,
        pressure_kpa: float = 101.325,   # *** kPa ***
        symmetry_number: int = 1,
        ilowfreq: int = 2,
        omega0_cm1: float = 100.0,
        nu_floor_cm1: float = 1.0,
        device: str = "cpu",            
        batch_size: Optional[int] = None,
    ):
        """
        Initialize the frequency analysis job.

        Args:
            output: Path to the output text file.
            atoms: ASE Atoms object holding geometry and masses.
            temperature: Working temperature (K).
            pressure_kpa: Working pressure (kPa).
            symmetry_number: Rotational symmetry number σ.
            ilowfreq: Low-frequency treatment selector:
                0=RRHO (harmonic), 1=Truhlar (S-only cap),
                2=Grimme (S interpolation), 3=Minenkov/MRRHO (S+U interpolation).
            omega0_cm1: Characteristic frequency (cm⁻¹) for low-frequency treatments.
            nu_floor_cm1: Minimal frequency magnitude (cm⁻¹) to avoid singularities.

        Notes:
            The attributes `alpha` (default 4) and `Bav_amuA2` (optional) may be
            referenced by some low-frequency models if present on `self`.
        """
        super().__init__(output)
        self.atoms = atoms
        self.temperature = temperature
        self.pressure_kpa = pressure_kpa  # store in kPa
        self.symmetry_number = symmetry_number
        self.ilowfreq = ilowfreq
        self.omega0_cm1 = omega0_cm1
        self.nu_floor_cm1 = max(float(nu_floor_cm1), 1e-6)

       # ---- Parse device string: support cpu / auto / gpu / gpu0 / gpu1 / cuda:0, etc. ----
        self.device = self._parse_device(device)
        self.batch_size = batch_size

        # User/print-surface injection points (set by FrequencyDriver)
        self.verbosity: int = 1
        self.treat_imag_as_real: bool = False
        self._print = PrintParams()

    # ---------------------- main workflow ----------------------
    def _execute_hessian(
        self, hessian_supplier: Callable[[], np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, ThermoResults]:
        """
        Execute the full frequency analysis workflow.

        Steps:
            1) Fetch Hessian and fix shape.
            2) Diagonalize to obtain frequencies and modes.
            3) Compute thermochemistry.
            4) Write all results to the output file.
            5) If verbosity=10, also write a summary file with XYZ trajectory.
        """
        self.log_info([f"Starting frequency analysis calculation, Number of atoms: {len(self.atoms)}"])

        try:
            hessian = hessian_supplier()
            freqs_cm1, modes_cart = self.compute_frequencies(hessian)

            # Handle small imaginary frequencies if requested
            if self.treat_imag_as_real:
                tol = float(getattr(self._print, "imag_tol_cm1", 10.0))
                freqs_cm1 = np.where(freqs_cm1 < -tol, freqs_cm1, np.abs(freqs_cm1))

            thermo = self.compute_thermo(freqs_cm1)
            self.results = dict(atoms=self.atoms, hessian=hessian,
                                freqs_cm1=freqs_cm1, modes_cart=modes_cart, thermo=thermo)

            self._write_output(freqs_cm1, modes_cart, thermo)
            self.log_info(["Frequency analysis completed", f"Output file: {self.output}"])

            # verbosity=10: additional summary output with XYZ trajectory
            if self.verbosity == 10:
                self._write_summary(freqs_cm1, modes_cart, thermo)
            return freqs_cm1, modes_cart, thermo

        except Exception as e:
            self.log_error(f"Frequency analysis failed: {str(e)}")
            raise

    def run(self, hessian=None) -> None:
        if hessian is None:
            self._execute_hessian(self.get_hessian)
        else:
            self._execute_hessian(lambda: self.get_hessian(hessian))

    # ---------------------- helpers ----------------------
    def _parse_device(self, s: str) -> str:
        """
        - 'cpu' → Use CPU
        - 'auto' / 'gpu' → Use cuda:0 if CUDA is available, otherwise use CPU
        - 'gpu0' / 'gpu1' ... → Map to cuda:<index>
        - 'cuda:0' / 'cuda:1' ... → Direct pass-through
    """
        s = (s or "cpu").strip().lower()
        if s in ("cpu",):
            return "cpu"
        if s in ("gpu", "cuda", "auto"):
            if _TORCH_OK and torch.cuda.is_available():
                return "cuda:0"
            return "cpu"
        if s.startswith("gpu") and s[3:].isdigit():
            idx = s[3:]
            if _TORCH_OK and torch.cuda.is_available():
                return f"cuda:{idx}"
            return "cpu"
        if s.startswith("cuda:"):
            return s if (_TORCH_OK and torch.cuda.is_available()) else "cpu"
        return "cpu"

    def _eigh(self, mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Unified eigenvalue decomposition interface:
        Uses torch.linalg.eigh when running on GPU, and numpy.linalg.eigh on CPU.
        All outputs are returned as NumPy arrays.      
        """
        if self.device.startswith("cuda") and _TORCH_OK and torch.cuda.is_available():
            t = torch.tensor(mat, dtype=torch.float64, device=self.device)
            evals, evecs = torch.linalg.eigh(t)
            return evals.detach().cpu().numpy(), evecs.detach().cpu().numpy()
        else:
            return np.linalg.eigh(np.asarray(mat))

    def get_hessian(self, hessian=None) -> np.ndarray:
        """
        Retrieve the Cartesian Hessian and fix common shape issues.

        Returns:
            np.ndarray: Square Hessian with shape (3N, 3N).

        Raises:
            RuntimeError: If the calculator lacks `get_hessian`.
            ValueError: If the Hessian shape does not match (3N, 3N).
        """
        if hessian is None:
            calc = self.atoms.calc
            if calc is None or not hasattr(calc, "get_hessian"):
                raise RuntimeError("Atom calculator must implement get_hessian method")
            hessian = hessian_single(calc, self.atoms, self.batch_size)

        # Convert to numpy array defensively.
        if _TORCH_OK and isinstance(hessian, torch.Tensor):
            hessian = hessian.detach().cpu().numpy()
        else:
            try:
                hessian = hessian.numpy()
            except Exception:
                hessian = np.asarray(hessian)

        # Collapse leading singleton batch: (1, 3N, 3N) -> (3N, 3N).
        if hessian.ndim == 3 and hessian.shape[0] == 1:
            hessian = hessian[0]

        # Validate final shape.
        n_atoms = len(self.atoms)
        expected_shape = (3 * n_atoms, 3 * n_atoms)

        if hessian.shape != expected_shape:
            raise ValueError(f"Hessian shape{hessian.shape}does not match expected{expected_shape}")

        return hessian

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute vibrational frequencies and normal modes.

        Args:
            hessian_matrix: Cartesian Hessian (3N, 3N).

        Returns:
            Tuple[np.ndarray, np.ndarray]: (frequencies_cm1, normal_modes_cart).

        Notes:
            Subclasses must implement the diagonalization strategy.
        """
     
        raise NotImplementedError("Subclasses must implement compute_frequencies().")

    def _compute_mw(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Diagonalize mass-weighted Hessian to obtain frequencies and modes (ORCA-compatible).

        UNIT CONVENTION:
            - Input Hessian: Hartree/Angstrom² (NOT Bohr²!)
            - Masses: amu (atomic mass units)
            - Output frequencies: cm⁻¹

        Args:
            hessian_matrix: Cartesian Hessian (3N, 3N) in Hartree/Angstrom²

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                - frequencies_cm1: Sorted frequencies in cm⁻¹
                - modes_cart: Mass-weighted normalized normal modes
        """
        masses = np.asarray(self.atoms.get_masses())

        # Step 1: Mass-weighting transformation
        # H_mw = M^{-1/2} @ H @ M^{-1/2}
        # where M is in amu (consistent with Hessian in Angstrom²)
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
        h_mw = hessian_matrix * inv_sqrt_m[None, :] * inv_sqrt_m[:, None]

        # Step 2: Project rigid motions in the same mass-weighted space.
        if self.verbosity >= 2:
            self.log_info(["Projecting out translations and rotations...\n"])
        h_mw = self._project_hessian(h_mw)

        # Step 3: Diagonalize mass-weighted Hessian
        evals, evecs_mw = self._eigh(h_mw)

        # Step 4: Convert eigenvalues to frequencies (cm⁻¹):
        # nu = sqrt(|lambda| E_h / (amu A^2)) / (2 pi c), i.e. 2720.2286 cm^-1
        # per sqrt(Hartree/(amu A^2)) from the CODATA constants above.  The
        # former literal 2721.1383 equals 100 x (eV per Hartree): +0.0334 %.
        freqs_cm1 = _eigenvalues_to_wavenumbers(
            evals, HARTREE_PER_ANGSTROM2_AMU_TO_CM1
        )

        # Step 5: Transform eigenvectors back to Cartesian coordinates
        modes_cart = evecs_mw.T * inv_sqrt_m[None, :]

        # Step 6: Apply mass-weighted normalization (ORCA convention: Q^T M Q = 1)
        M_diag = np.repeat(masses, 3)

        for i in range(len(modes_cart)):
            norm_mw = np.sqrt(np.sum(modes_cart[i]**2 * M_diag))
            if norm_mw > 1e-10:
                modes_cart[i] /= norm_mw

        # Step 7: Sort modes in ORCA order
        zero_tol = 5.0

        zero_mask = np.abs(freqs_cm1) < zero_tol
        imag_mask = (freqs_cm1 < -zero_tol)
        real_mask = (freqs_cm1 > zero_tol)

        zero_indices = np.where(zero_mask)[0]
        imag_indices = np.where(imag_mask)[0]
        real_indices = np.where(real_mask)[0]

        zero_indices = zero_indices[np.argsort(np.abs(freqs_cm1[zero_indices]))]
        imag_indices = imag_indices[np.argsort(freqs_cm1[imag_indices])]
        real_indices = real_indices[np.argsort(freqs_cm1[real_indices])]

        sorted_indices = np.concatenate([zero_indices, imag_indices, real_indices])

        freqs_sorted = freqs_cm1[sorted_indices]
        modes_sorted = modes_cart[sorted_indices]

        # Diagnostic output
        if self.verbosity >= 1:
            n_zero = len(zero_indices)
            n_imag = len(imag_indices)
            n_real = len(real_indices)
            self.log_info([
                f"\nFrequency analysis summary:\n",
                f"  Zero frequencies (|ν| < {zero_tol} cm⁻¹):    {n_zero}\n",
                f"  Imaginary frequencies (ν < -{zero_tol} cm⁻¹): {n_imag}\n",
                f"  Real frequencies (ν > {zero_tol} cm⁻¹):       {n_real}\n\n",
            ])

            if not self._is_linear_molecule() and n_zero >= 6:
                max_zero_freq = np.max(np.abs(freqs_sorted[:6]))
                if max_zero_freq > 1.0:
                    self.log_info([
                        f"  WARNING: First 6 frequencies not all near zero.\n",
                        f"           Max |freq| in first 6: {max_zero_freq:.2f} cm⁻¹\n",
                        f"           This may indicate poor Hessian quality or projection issues.\n\n"
                    ])

        return freqs_sorted, modes_sorted

    def _compute_nonmw(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Diagonalize the Cartesian Hessian without mass-weighting.

        UNIT CONVENTION:
            - Input Hessian: Hartree/Angstrom²
            - Output frequencies: cm⁻¹ (but physically incorrect without masses!)

        Args:
            hessian_matrix: Cartesian Hessian (3N, 3N) in Hartree/Angstrom²

        Returns:
            Tuple[np.ndarray, np.ndarray]: (frequencies_cm1, modes_in_cartesian)
        """
        evals, evecs = self._eigh(hessian_matrix)

        # This conversion is only valid for mass-weighted systems
        # Using it here gives incorrect results - use MW method instead!
        freqs_cm1 = _eigenvalues_to_wavenumbers(
            evals, HARTREE_PER_ANGSTROM2_AMU_TO_CM1
        )

        modes_cart = evecs.T
        return freqs_cm1, modes_cart

    def _mass_weighted_rigid_basis(self) -> np.ndarray:
        """Build an orthonormal basis of mass-weighted rigid motions."""
        atoms = self.atoms
        masses = np.asarray(atoms.get_masses(), dtype=float)
        positions = np.asarray(atoms.get_positions(), dtype=float)
        n_atoms = len(atoms)

        sqrt_masses = np.sqrt(masses)
        translations = np.zeros((3 * n_atoms, 3))
        for atom_index, sqrt_mass in enumerate(sqrt_masses):
            block = slice(3 * atom_index, 3 * atom_index + 3)
            translations[block] = sqrt_mass * np.eye(3)
        translations /= np.sqrt(np.sum(masses))

        center = np.average(positions, axis=0, weights=masses)
        rotations = np.zeros((3 * n_atoms, 3))
        for atom_index, (position, sqrt_mass) in enumerate(
            zip(positions - center, sqrt_masses)
        ):
            block = slice(3 * atom_index, 3 * atom_index + 3)
            rotations[block, 0] = sqrt_mass * np.array([0, position[2], -position[1]])
            rotations[block, 1] = sqrt_mass * np.array([-position[2], 0, position[0]])
            rotations[block, 2] = sqrt_mass * np.array([position[1], -position[0], 0])

        rotations -= translations @ (translations.T @ rotations)
        rotation_vectors, singular_values, _ = np.linalg.svd(
            rotations, full_matrices=False
        )
        tolerance = (
            max(rotations.shape)
            * np.finfo(rotations.dtype).eps
            * singular_values[0]
        )
        retained_rotations = rotation_vectors[:, singular_values > tolerance]
        combined = np.column_stack((translations, retained_rotations))
        return np.linalg.qr(combined, mode="reduced")[0]

    def _project_hessian(self, hessian: np.ndarray) -> np.ndarray:
        """Project rigid translations and rotations from a mass-weighted Hessian.

        The rigid basis and Hessian must use the same mass-weighted coordinate
        space. Projecting the Cartesian Hessian with a mass-weighted basis and
        applying mass weighting afterward changes the vibrational eigenproblem.
        """
        Q = self._mass_weighted_rigid_basis()
        P = np.eye(len(hessian)) - Q @ Q.T
        projected = P @ hessian @ P
        return 0.5 * (projected + projected.T)

    def compute_thermo(self, frequencies_cm1: np.ndarray) -> ThermoResults:
        """
        Compute gas-phase thermochemical properties.
        Only real vibrational modes are used (skip zeros and imaginary).
        """
        T = self.temperature
        n_atoms = len(self.atoms)
        
        # Identify real vibrational modes (skip zeros and imaginary)
        zero_tol = 5.0
        vib_mask = frequencies_cm1 > zero_tol
        vib_freqs = frequencies_cm1[vib_mask]
        
        # Zero-point energy from all real modes
        zpe_j_per_mol = 0.5 * H * C * NA * np.sum(vib_freqs) / CM_TO_M
        zpe_kjmol = zpe_j_per_mol * 1e-3
        
        # Apply frequency floor
        nu_eff = np.maximum(vib_freqs, self.nu_floor_cm1)
        theta_v = (H * C * (nu_eff / CM_TO_M)) / K_B
        
        s_vib_total, u_vib_total_J = 0.0, 0.0
        
        for nu_e, theta_i in zip(nu_eff, theta_v):
            x = theta_i / max(T, 1e-12)
            
            # Harmonic entropy and internal energy
            s_harmonic = R_GAS * (x / (np.exp(x) - 1 + 1e-300) - np.log(1 - np.exp(-x) + 1e-300))
            u_harmonic_J = R_GAS * T * (x / (np.exp(x) - 1 + 1e-300))
            
            # Low-frequency corrections (same as before)
            if self.ilowfreq == 0:
                s_mode = s_harmonic
                u_mode_J = u_harmonic_J
            elif self.ilowfreq == 1:
                s_mode = self._truhlar_entropy(nu_e, T, s_harmonic)
                u_mode_J = u_harmonic_J
            elif self.ilowfreq == 2:
                s_mode = self._grimme_entropy(nu_e, T, s_harmonic)
                u_mode_J = u_harmonic_J
            elif self.ilowfreq == 3:
                w = self._headgordon_weight(nu_e, getattr(self, "omega0_cm1", 100.0), getattr(self, "alpha", 4))
                s_rotor = self._free_rotor_entropy(nu_e, T, getattr(self, "Bav_amuA2", None))
                s_mode = w * s_harmonic + (1.0 - w) * s_rotor
                R_local = 8.314462618
                u_rotor_J = 0.5 * R_local * T
                u_mode_J = w * u_harmonic_J + (1.0 - w) * u_rotor_J
            
            s_vib_total += s_mode
            u_vib_total_J += u_mode_J
        
        # Thermal contributions
        h_vib_thermal_kjmol = u_vib_total_J * 1e-3
        h_trans_kjmol = 2.5 * R_GAS * T * 1e-3
        
        is_linear = self._is_linear_molecule()
        rot_dof = 2 if is_linear else 3
        h_rot_kjmol = (rot_dof / 2) * R_GAS * T * 1e-3
        
        # Entropies
        s_trans, s_rot = self._trans_rot_entropy()
        s_vib = s_vib_total
        
        thermo = ThermoResults(
            zpe_kjmol=zpe_kjmol,
            h_trans_kjmol=h_trans_kjmol,
            h_rot_kjmol=h_rot_kjmol,
            h_vib_thermal_kjmol=h_vib_thermal_kjmol,
            s_trans_jmolK=s_trans,
            s_rot_jmolK=s_rot,
            s_vib_jmolK=s_vib,
        )
        
        s_total = s_trans + s_rot + s_vib
        thermo.g_correction_kjmol = thermo.h_total_kjmol - T * s_total * 1e-3
        
        return thermo

    def _truhlar_entropy(self, nu_cm1: float, T: float, s_harmonic: float) -> float:
        """
        Entropy with low-frequency capping in the harmonic formula.

        Args:
            nu_cm1: Mode frequency (cm⁻¹).
            T: Temperature (K).
            s_harmonic: Harmonic entropy of the mode (J/mol/K).

        Returns:
            float: Entropy of the mode after low-frequency capping (J/mol/K).
        """
        threshold = self.omega0_cm1
        nu_effective = max(nu_cm1, threshold)
        theta_eff = (H * C * (nu_effective / CM_TO_M)) / K_B
        x_eff = theta_eff / max(T, 1e-12)
        return R_GAS * (x_eff / (np.exp(x_eff) - 1 + 1e-300) - np.log(1 - np.exp(-x_eff) + 1e-300))

    def _grimme_entropy(self, nu_cm1: float, T: float, s_harmonic: float) -> float:
        """
        Grimme qRRHO entropy: w S_HO + (1 - w) S_rotor.

        See Pracht & Grimme (2021), doi:10.1039/D1SC00621E, Eq. (7).

        Args:
            nu_cm1: Mode frequency (cm⁻¹).
            T: Temperature (K).
            s_harmonic: Harmonic entropy of the mode (J/mol/K).

        Returns:
            float: Interpolated entropy (J/mol/K).
        """
        w = self._weight_w(nu_cm1)
        s_rotor = self._free_rotor_entropy(nu_cm1, T, Bav_amuA2=GRIMME_BAV_AMU_A2)
        return w * s_harmonic + (1.0 - w) * s_rotor

    def _weight_w(self, nu_cm1: float) -> float:
        """
        Damping weight for entropy interpolation (alpha=4 by construction here).

        Args:
            nu_cm1: Mode frequency (cm⁻¹).

        Returns:
            float: Weight w in [0, 1].
        """
        nu = max(float(nu_cm1), 1e-12)
        w0 = max(self.omega0_cm1, 1e-12)
        return 1.0 / (1.0 + (w0 / nu) ** 4)

    def _headgordon_weight(self, nu_cm1, omega0_cm1=100.0, alpha=4):
        """
        Smooth damping weight: w = 1 / (1 + (omega0/nu)^alpha).

        Args:
            nu_cm1: Scalar or array-like of frequencies (cm⁻¹).
            omega0_cm1: Characteristic frequency (cm⁻¹).
            alpha: Damping exponent (dimensionless).

        Returns:
            np.ndarray or float: Weight(s) w in [0, 1] matching the input shape.
        """
        nu = np.asarray(nu_cm1, dtype=float)
        nu = np.where(nu <= 0.0, 1e-12, nu)
        return 1.0 / (1.0 + (omega0_cm1 / nu) ** float(alpha))

    def _free_rotor_entropy(self, nu_cm1, T, Bav_amuA2=None):
        """
        Free-rotor entropy per mode for interpolation (J/mol/K).

        See Pracht & Grimme (2021), doi:10.1039/D1SC00621E, Eqs. (5)–(6).

        Args:
            nu_cm1: Scalar or array-like frequencies (cm⁻¹).
            T: Temperature (K).
            Bav_amuA2: Optional average moment of inertia in amu·Å² for an
                effective reduced inertia; if None, uses a direct mapping.

        Returns:
            np.ndarray or float: Free-rotor entropy value(s) (J/mol/K).
        """
        R = 8.314462618
        h = 6.62607015e-34
        kB = 1.380649e-23
        c = 2.99792458e10  # cm/s

        nu_hz = np.asarray(nu_cm1, dtype=float) * c
        pi = np.pi
        mu = h / (8.0 * pi * pi * np.where(nu_hz <= 0.0, 1e-12, nu_hz))

        if Bav_amuA2 is not None:
            Bav = Bav_amuA2 * AMU * ANG2_TO_M2
            mu_eff = (mu * Bav) / (mu + Bav)
        else:
            mu_eff = mu

        term = ((8.0 * (pi**3) * mu_eff * kB * T) / (h * h)) ** 0.5
        return R * (0.5 + np.log(term))

    def _trans_rot_entropy(self) -> Tuple[float, float]:
        """
        Translational and rotational entropy for a nonlinear/linear molecule.

        Returns:
            Tuple[float, float]: (S_trans, S_rot) in J/mol/K.
        """
        T, P_kpa = self.temperature, self.pressure_kpa
        P = P_kpa * 1000.0  # convert kPa -> Pa for ideal-gas formulas

        I_SI, m_tot = self._principal_moments()
        sigma = max(self.symmetry_number, 1)

        # Translation (ideal gas).
        q_trans = ((2 * np.pi * m_tot * K_B * T) / (H**2)) ** 1.5 * (K_B * T / P)
        s_trans = R_GAS * (np.log(q_trans) + 2.5)

        # Rotation (linear vs nonlinear).
        is_linear = self._is_linear_molecule()
        if is_linear:
            I = np.max(I_SI)
            q_rot = (8 * np.pi**2 * I * K_B * T) / (sigma * H**2)
            s_rot = R_GAS * (np.log(q_rot) + 1)
        else:
            q_rot = (np.sqrt(np.pi) / sigma) * ((8 * np.pi**2 * K_B * T) / (H**2)) ** 1.5 * np.sqrt(np.prod(I_SI))
            s_rot = R_GAS * (np.log(q_rot) + 1.5)

        return s_trans, s_rot

    def _principal_moments(self) -> Tuple[np.ndarray, float]:
        """
        Principal moments of inertia (SI) and total mass (kg).

        Returns:
            Tuple[np.ndarray, float]: (I_x,I_y,I_z) in kg·m² and total mass (kg).
        """
        I_amuA2 = np.asarray(self.atoms.get_moments_of_inertia(vectors=False))
        I_SI = I_amuA2 * AMU * ANG2_TO_M2
        m_tot = np.sum(self.atoms.get_masses()) * AMU
        return I_SI, m_tot

    def _is_linear_molecule(self, tol: float = 1e-2) -> bool:
        """
        Heuristic linearity check from principal moments.

        Args:
            tol: Threshold ratio I_min / I_max below which the molecule is treated as linear.

        Returns:
            bool: True if linear, False otherwise.
        """
        try:
            I = self.atoms.get_moments_of_inertia(vectors=False)
            I = np.sort(np.asarray(I))
            return I[0] / max(I[-1], 1e-12) < tol
        except Exception:
            return len(self.atoms) == 2

    # ---------------------- writers ----------------------
    def _write_output(self, freqs: np.ndarray, modes: np.ndarray, thermo: ThermoResults) -> None:
        """
        Write full analysis report in ORCA-style order.
        Order: Header → Frequencies → Thermodynamics → Normal Modes
        Uses log_info to append to existing output file.
        """
        
        # 1. Frequencies
        self._write_frequencies(freqs)
        
        # 2. Thermodynamics
        self._write_thermochemistry(thermo)
        
        # 3. Normal modes (with zeros masked)
        self._write_normal_modes(freqs, modes)

    def _write_thermochemistry(self, thermo: ThermoResults) -> None:
        """
        Print thermochemistry summary in ORCA-inspired format.
        """
        T = self.temperature
        
        # Convert units
        zpe_kcal = Units.kj_to_kcal(thermo.zpe_kjmol)
        h_trans_kcal = Units.kj_to_kcal(thermo.h_trans_kjmol)
        h_rot_kcal = Units.kj_to_kcal(thermo.h_rot_kjmol)
        h_vib_kcal = Units.kj_to_kcal(thermo.h_vib_thermal_kjmol)
        h_total_kcal = Units.kj_to_kcal(thermo.h_total_kjmol)
        g_corr_kcal = Units.kj_to_kcal(thermo.g_correction_kjmol)
        
        s_trans_kcalK = thermo.s_trans_jmolK * 1e-3 * KJ_PER_MOL_TO_KCAL
        s_rot_kcalK = thermo.s_rot_jmolK * 1e-3 * KJ_PER_MOL_TO_KCAL
        s_vib_kcalK = thermo.s_vib_jmolK * 1e-3 * KJ_PER_MOL_TO_KCAL
        s_total_kcalK = s_trans_kcalK + s_rot_kcalK + s_vib_kcalK
        
        self.log_info(["\n"])
        self.log_info(["-" * 60 + "\n"])
        self.log_info([f"THERMOCHEMISTRY AT {T:.2f}K\n"])
        self.log_info(["-" * 60 + "\n\n"])
        
        self.log_info([f"Temperature         ...   {T:.2f} K\n"])
        self.log_info([f"Pressure            ...   {self.pressure_kpa / 101.325:.2f} atm\n"])
        self.log_info([f"Total Mass          ...   {np.sum(self.atoms.get_masses()):.2f} AMU\n\n"])
        
        # Zero point energy and corrections
        self.log_info(["-" * 60 + "\n"])
        self.log_info(["INNER ENERGY\n"])
        self.log_info(["-" * 60 + "\n\n"])
        
        self.log_info([f"Zero point energy                ...   {zpe_kcal:10.2f} kcal/mol\n"])
        self.log_info([f"Thermal vibrational correction   ...   {h_vib_kcal:10.2f} kcal/mol\n"])
        self.log_info([f"Thermal rotational correction    ...   {h_rot_kcal:10.2f} kcal/mol\n"])
        self.log_info([f"Thermal translational correction ...   {h_trans_kcal:10.2f} kcal/mol\n"])
        self.log_info(["-" * 60 + "\n"])
        self.log_info([f"Total thermal correction         ...   {h_total_kcal:10.2f} kcal/mol\n\n"])
        
        # Entropy
        self.log_info(["-" * 60 + "\n"])
        self.log_info(["ENTROPY\n"])
        self.log_info(["-" * 60 + "\n\n"])
        
        self.log_info([f"Translational entropy            ...   {s_trans_kcalK:10.6f} kcal/(mol*K)\n"])
        self.log_info([f"Rotational entropy               ...   {s_rot_kcalK:10.6f} kcal/(mol*K)\n"])
        self.log_info([f"Vibrational entropy              ...   {s_vib_kcalK:10.6f} kcal/(mol*K)\n"])
        self.log_info(["-" * 60 + "\n"])
        self.log_info([f"Total entropy                    ...   {s_total_kcalK:10.6f} kcal/(mol*K)\n\n"])
        
        # Gibbs free energy
        self.log_info(["-" * 60 + "\n"])
        self.log_info(["GIBBS FREE ENERGY\n"])
        self.log_info(["-" * 60 + "\n\n"])
        self.log_info([f"Total enthalpy correction        ...   {h_total_kcal:10.2f} kcal/mol\n"])
        self.log_info([f"Total entropy correction         ...   {-T * s_total_kcalK:10.2f} kcal/mol\n"])
        self.log_info(["-" * 60 + "\n"])
        self.log_info([f"Final Gibbs free energy corr.    ...   {g_corr_kcal:10.2f} kcal/mol\n\n"])

    def _write_frequencies(self, freqs: np.ndarray) -> None:
        """
        Print vibrational frequencies in ORCA style.
        Output control:
            - Always show all zero frequencies (typically 6)
            - Then show N non-zero frequencies based on verbosity:
            verbosity=0: show 0 non-zero
            verbosity=1: show 10 non-zero (default)
            verbosity>=2: show all non-zero
        """
        self.log_info(["-" * 60 + "\n"])
        self.log_info(["VIBRATIONAL FREQUENCIES\n"])
        self.log_info(["-" * 60 + "\n\n"])
        
        # Count frequency types
        zero_tol = 5.0
        n_zero = int(np.sum(np.abs(freqs) < zero_tol))
        n_imag = int(np.sum(freqs < -zero_tol))
        n_real = len(freqs) - n_zero - n_imag
        
        self.log_info(["Scaling factor for frequencies = 1.000000000 (already applied!)\n\n"])
        
        # Determine how many non-zero frequencies to print
        v = int(getattr(self, "verbosity", 1))
        if v == 0:
            n_nonzero_to_print = 0
        elif v == 1:
            n_nonzero_to_print = 10  # default: 10 non-zero modes
        else:  # v >= 2 (including v == 10)
            n_nonzero_to_print = len(freqs) - n_zero  # all non-zero modes
        
        # Total to print: all zeros + limited non-zeros
        n_to_print = min(n_zero + n_nonzero_to_print, len(freqs))
        
        # Print frequencies in ORCA format
        for i in range(n_to_print):
            freq_val = freqs[i]
            
            # Determine display value and tag
            if np.abs(freq_val) < zero_tol:
                display_val = 0.00
                tag = ""
            elif freq_val < -zero_tol:
                display_val = freq_val
                tag = "  ***imaginary mode***"
            else:
                display_val = freq_val
                tag = ""
            
            self.log_info([f"{i:6d}:  {display_val:10.2f} cm**-1{tag}\n"])
        
        self.log_info(["\n\n"])
        
    def _write_normal_modes(self, freqs: np.ndarray, modes: np.ndarray) -> None:
        """
        Print normal modes in ORCA column format.
        Output control matches frequency output:
            - Always show all zero-frequency modes
            - Then show N non-zero modes based on verbosity
        Zero-frequency modes are displayed as all zeros (ORCA convention).
        """
        v = int(getattr(self, "verbosity", 1))
        if v <= 0:
            return
        
        # Count zero frequencies
        zero_tol = 5.0
        n_zero = int(np.sum(np.abs(freqs) < zero_tol))
        
        # Determine how many non-zero modes to print
        if v == 1:
            n_nonzero_to_print = 10  # default: 10 non-zero modes
        else:  # v >= 2 (including v == 10)
            n_nonzero_to_print = len(freqs) - n_zero  # all non-zero modes
        
        # Total to print: all zeros + limited non-zeros
        n_to_print = min(n_zero + n_nonzero_to_print, len(freqs))
        
        if n_to_print <= 0:
            return
        
        self.log_info(["\n"])
        self.log_info(["-" * 60 + "\n"])
        self.log_info(["NORMAL MODES\n"])
        self.log_info(["-" * 60 + "\n\n"])
        self.log_info(["These modes are the Cartesian displacements weighted by the diagonal matrix\n"])
        self.log_info(["M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom\n"])
        self.log_info(["Thus, these vectors are normalized but *not* orthogonal\n\n"])
        
        n_atoms = len(self.atoms)
        n_coords = 3 * n_atoms
        
        # Mask zero-frequency modes (ORCA convention: display as zeros)
        modes_display = modes.copy()
        for i in range(n_to_print):
            if np.abs(freqs[i]) < zero_tol:
                modes_display[i, :] = 0.0
        
        # Print in blocks of 6 columns (ORCA style)
        block_size = 6
        for block_start in range(0, n_to_print, block_size):
            block_end = min(block_start + block_size, n_to_print)
            
            # Header line with mode indices
            header = "       "
            for col in range(block_start, block_end):
                header += f"{col:11d}    "
            self.log_info([header + "\n"])
            
            # Print each Cartesian coordinate (3N rows)
            for coord_idx in range(n_coords):
                line = f"{coord_idx:6d}  "
                for mode_idx in range(block_start, block_end):
                    value = modes_display[mode_idx].flatten()[coord_idx]
                    line += f"{value:13.6f}  "
                self.log_info([line + "\n"])
            
            self.log_info(["\n"])

    # ---------------------- verbosity=10 summary writer ----------------------
    def _write_summary(self, freqs: np.ndarray, modes: np.ndarray, thermo: ThermoResults,
                       mode: str = "w", title: str = "") -> None:
        """
        Write a concise summary file (*_summary.out) for verbosity=10.
        
        Contents:
            1. Thermodynamic properties summary (concise)
            2. All non-zero vibrational frequencies
            3. Normal modes in XYZ trajectory format
        
        The first 6 zero frequencies (translations/rotations) are excluded.
        """
        # Determine summary file path
        base, ext = os.path.splitext(self.output)
        summary_path = f"{base}.sum"
        
        # Filter out zero frequencies (first 6 for nonlinear, 5 for linear)
        zero_tol = 5.0
        nonzero_mask = np.abs(freqs) >= zero_tol
        nonzero_freqs = freqs[nonzero_mask]
        nonzero_modes = modes[nonzero_mask]
        
        # Get atomic information
        symbols = self.atoms.get_chemical_symbols()
        positions = self.atoms.get_positions()
        n_atoms = len(self.atoms)
        T = self.temperature
        
        with open(summary_path, mode, encoding='utf-8') as f:
            if title:
                f.write(f"\n{title}\n")
            # ==================== Section 1: Thermodynamic Summary ====================
            f.write("=" * 70 + "\n")
            f.write("THERMODYNAMIC SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Temperature:            {T:.2f} K\n")
            f.write(f"Pressure:               {self.pressure_kpa:.3f} kPa ({self.pressure_kpa / 101.325:.3f} atm)\n")
            f.write(f"Total Mass:             {np.sum(self.atoms.get_masses()):.4f} amu\n")
            f.write(f"Number of Atoms:        {n_atoms}\n")
            f.write(f"Number of Vib. Modes:   {len(nonzero_freqs)}\n\n")
            
            # Convert units for display
            zpe_kcal = Units.kj_to_kcal(thermo.zpe_kjmol)
            h_total_kcal = Units.kj_to_kcal(thermo.h_total_kjmol)
            g_corr_kcal = Units.kj_to_kcal(thermo.g_correction_kjmol)
            s_total_calK = thermo.s_total_jmolK / 4.184  # J/mol/K -> cal/mol/K
            
            f.write("-" * 40 + "\n")
            f.write("Key Thermodynamic Values\n")
            f.write("-" * 40 + "\n")
            f.write(f"ZPE:                    {thermo.zpe_kjmol:12.4f} kJ/mol  ({zpe_kcal:10.4f} kcal/mol)\n")
            f.write(f"H_corr (total):         {thermo.h_total_kjmol:12.4f} kJ/mol  ({h_total_kcal:10.4f} kcal/mol)\n")
            f.write(f"G_corr (total):         {thermo.g_correction_kjmol:12.4f} kJ/mol  ({g_corr_kcal:10.4f} kcal/mol)\n")
            f.write(f"S_total:                {thermo.s_total_jmolK:12.4f} J/mol/K ({s_total_calK:10.4f} cal/mol/K)\n\n")
            
            f.write("-" * 40 + "\n")
            f.write("Enthalpy Contributions (kJ/mol)\n")
            f.write("-" * 40 + "\n")
            f.write(f"  H_trans:              {thermo.h_trans_kjmol:12.4f}\n")
            f.write(f"  H_rot:                {thermo.h_rot_kjmol:12.4f}\n")
            f.write(f"  H_vib (thermal):      {thermo.h_vib_thermal_kjmol:12.4f}\n")
            f.write(f"  ZPE:                  {thermo.zpe_kjmol:12.4f}\n\n")
            
            f.write("-" * 40 + "\n")
            f.write("Entropy Contributions (J/mol/K)\n")
            f.write("-" * 40 + "\n")
            f.write(f"  S_trans:              {thermo.s_trans_jmolK:12.4f}\n")
            f.write(f"  S_rot:                {thermo.s_rot_jmolK:12.4f}\n")
            f.write(f"  S_vib:                {thermo.s_vib_jmolK:12.4f}\n\n")
            
            # ==================== Section 2: All Frequencies ====================
            f.write("=" * 70 + "\n")
            f.write("VIBRATIONAL FREQUENCIES (cm^-1)\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"{'Mode':>6}  {'Frequency':>12}  {'Type':<15}\n")
            f.write("-" * 40 + "\n")
            
            for i, freq in enumerate(nonzero_freqs):
                mode_type = "imaginary" if freq < -zero_tol else "real"
                f.write(f"{i+1:>6}  {freq:>12.2f}  {mode_type:<15}\n")
            
            f.write("\n")
            
            # ==================== Section 3: Normal Modes as XYZ Trajectory ====================
            f.write("=" * 70 + "\n")
            f.write("NORMAL MODES (XYZ Trajectory Format)\n")
            f.write("=" * 70 + "\n")
            f.write("# Each frame represents one vibrational mode\n")
            f.write("# Coordinates show equilibrium position + displacement (scaled for visualization)\n\n")
            
            # Scale factor for visualization (adjustable)
            disp_scale = 1.0  # Can be adjusted for visualization purposes
            
            for mode_idx, (freq, mode) in enumerate(zip(nonzero_freqs, nonzero_modes)):
                # Reshape mode to (N, 3)
                mode_3d = mode.reshape(n_atoms, 3)
                
                # XYZ frame header
                f.write(f"{n_atoms}\n")
                mode_type = "imag" if freq < 0 else "real"
                f.write(f"Mode {mode_idx + 1}: {freq:.2f} cm^-1 ({mode_type})\n")
                
                # Write atomic positions with displacement
                for atom_idx in range(n_atoms):
                    symbol = symbols[atom_idx]
                    # Equilibrium position
                    x0, y0, z0 = positions[atom_idx]
                    # Displacement (eigenvector component)
                    dx, dy, dz = mode_3d[atom_idx] * disp_scale
                    
                    # Write: symbol, equilibrium coords, displacement vector
                    f.write(f"{symbol:2s}  {x0:12.6f}  {y0:12.6f}  {z0:12.6f}  "
                            f"{dx:12.6f}  {dy:12.6f}  {dz:12.6f}\n")
            
            f.write("\n# End of normal modes trajectory\n")
        
        self.log_info([f"Summary file written: {summary_path}\n"])


# ======================================================================
# Concrete implementations
# ======================================================================
class MWFrequency(FrequencyBase):
    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._compute_mw(hessian_matrix)


class PureFrozenMWFrequency(FrequencyBase):
    """Internal-mode analysis for the pure frozen total-PES workflow.

    The calculator's Hessian evaluation record carries its own eV-family
    units (eV/A^2); this job converts it explicitly, independently of the
    calculator's Hartree ASE results.
    """

    def _bind_evaluation(self, evaluation, analysis) -> None:
        self.hessian_evaluation = evaluation
        self.mode_analysis = analysis
        calc = self.atoms.calc
        raw_calc = getattr(calc, "raw_calculator", calc)
        if raw_calc is None:
            raise RuntimeError("pure frozen frequency evaluation lost its calculator.")
        raw_calc.last_frequency_mode_analysis = analysis

    def get_hessian(self) -> np.ndarray:
        calc = self.atoms.calc
        from maple.function.calculator.route2 import (
            is_pure_mace_polar_workflow_calculator,
        )

        if not is_pure_mace_polar_workflow_calculator(calc):
            raise RuntimeError(
                "pure frozen frequency workflow requires the registered "
                "PureMACEPolarDDXCalculator"
            )
        evaluation = calc.get_hessian_evaluation(self.atoms)
        from maple.solvation.derivatives.molecular_modes import (
            analyze_hessian_evaluation,
        )

        analysis = analyze_hessian_evaluation(self.atoms, evaluation)
        self._bind_evaluation(evaluation, analysis)
        return evaluation.hessian_eV_per_A2

    def run_prepared(self, evaluation, analysis):
        """Run the normal MW lifecycle from an already-acquired evaluation."""

        def prepared_hessian() -> np.ndarray:
            self._bind_evaluation(evaluation, analysis)
            return evaluation.hessian_eV_per_A2

        return self._execute_hessian(prepared_hessian)

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        analysis = getattr(self, "mode_analysis", None)
        if analysis is None:
            raise RuntimeError("pure frozen Hessian evaluation was not analyzed.")
        eigenvalues = analysis.eigenvalues_eV_per_A2_amu
        frequencies = _eigenvalues_to_wavenumbers(
            eigenvalues,
            EV_PER_ANGSTROM2_AMU_TO_CM1,
        )
        return frequencies, analysis.modes_cartesian

    def _write_output(self, freqs, modes, thermo) -> None:
        super()._write_output(freqs, modes, thermo)
        analysis = self.mode_analysis
        with open(self.output, "a", encoding="utf-8") as stream:
            stream.write("\n" + "=" * 70 + "\n")
            stream.write("PURE FROZEN SOLUTION-PES MODE DIAGNOSTICS\n")
            stream.write("=" * 70 + "\n")
            from maple.solvation.derivatives.molecular_modes import (
                hessian_numerical_summary,
            )

            stream.write(hessian_numerical_summary(self.hessian_evaluation) + "\n")
            stream.write(
                f"Rigid rank: {analysis.rigid_rank}; internal modes: "
                f"{analysis.internal_dimension}\n"
            )
            if analysis.uncertainty_eV_per_A2_amu is None:
                stream.write(
                    "Numerical uncertainty unavailable; modes are not certified "
                    "as positive or negative.\n"
                )
            else:
                stream.write(
                    f"{analysis.uncertainty_label}: "
                    f"{analysis.uncertainty_eV_per_A2_amu:.8e} eV/A^2/amu\n"
                )
            stream.write(
                "Mode statuses: " + ", ".join(analysis.statuses) + "\n"
            )
            stream.write(
                "WARNING: These are curvature diagnostics for the frozen-source "
                "solution PES. The inherited ideal-gas RRHO translational, "
                "rotational, and standard-state terms do not constitute a full "
                "solution free energy.\n"
            )


class PureTorchV4FrequencyQuantities:
    """V4-only physical and Cartesian quantities from one analytic Hessian."""

    def __init__(
        self, *, output: str, atoms: Atoms, method: str,
        temperature: float, pressure_kpa: float, ilowfreq: int, device: str,
        deprecated_alias: str | None = None,
    ):
        self.output = output
        self.atoms = atoms
        self.method = method
        self.deprecated_alias = deprecated_alias
        self.temperature = temperature
        self.pressure_kpa = pressure_kpa
        self.ilowfreq = ilowfreq
        self.device = device
        self.verbosity = 1
        self.treat_imag_as_real = False
        self._print = PrintParams()

    @staticmethod
    def _write_cartesian(stream, result) -> None:
        stream.write("\n" + "=" * 70 + "\n")
        stream.write("CARTESIAN CURVATURE DIAGNOSTIC\n")
        stream.write("=" * 70 + "\n")
        stream.write("Stored operator: symmetrized full Cartesian Hessian\n")
        stream.write("Eigenvalue unit: eV/angstrom^2\n")
        stream.write("Eigenvector basis: full Cartesian 3N\n")
        stream.write("Thermochemistry available: false\n")
        stream.write(
            "Raw maximum antisymmetry diagnostic: "
            f"{result.raw_maximum_antisymmetry_eV_per_A2:.12e} eV/angstrom^2\n"
        )
        stream.write(
            "Computed-operator QA: "
            f"passed={str(result.computed_operator_quality_passed).lower()}, "
            f"normalized residual={result.normalized_eigenpair_residual:.12e}, "
            f"orthogonality defect={result.eigenvector_orthogonality_defect:.12e}, "
            f"gate={result.quality_gate:.12e}\n"
        )
        stream.write(
            "Independent Hessian uncertainty: unavailable; "
            "interval certification: unavailable\n"
        )
        stream.write("Cartesian Hessian eigenvalues:\n")
        for index, value in enumerate(result.eigenvalues_eV_per_A2):
            stream.write(f"  {index:5d} {value: .12e}\n")
        stream.write("Cartesian Hessian eigenvectors (columns):\n")
        np.savetxt(stream, result.eigenvectors_cartesian, fmt="% .12e")

    def run(self):
        from maple.solvation.derivatives.computed_stationary import _array_sha256

        from .quantities import (
            PhysicalMassWeightedResult,
            analyze_cartesian_curvature,
        )

        calculator = getattr(self.atoms.calc, "raw_calculator", self.atoms.calc)
        if calculator is None:
            raise RuntimeError("V4 frequency quantities require a calculator.")
        context = calculator.get_identified_hessian_evaluation(self.atoms)
        cartesian = analyze_cartesian_curvature(self.atoms, context)
        masses_snapshot = np.array(
            self.atoms.get_masses(), dtype=np.float64, copy=True
        )
        physical = None
        if self.method == "both":
            from maple.solvation.derivatives.molecular_modes import (
                analyze_hessian_evaluation,
            )

            analysis = analyze_hessian_evaluation(self.atoms, context.evaluation)
            mw_job = PureFrozenMWFrequency(
                output=self.output,
                atoms=self.atoms,
                temperature=self.temperature,
                pressure_kpa=self.pressure_kpa,
                ilowfreq=self.ilowfreq,
                device=self.device,
            )
            mw_job.verbosity = self.verbosity
            mw_job._print = self._print
            frequencies, modes, thermo = mw_job.run_prepared(
                context.evaluation, analysis
            )
            with open(self.output, "a", encoding="utf-8") as stream:
                stream.write(
                    "\nPHYSICAL MASS-WEIGHTED FREQUENCY AND THERMOCHEMISTRY\n"
                )
            physical = PhysicalMassWeightedResult(
                frequencies_cm1=frequencies,
                modes_cartesian=modes,
                eigenvalues_eV_per_A2_amu=(
                    analysis.eigenvalues_eV_per_A2_amu
                ),
                rigid_rank=int(analysis.rigid_rank),
                interval_statuses=tuple(analysis.statuses),
                uncertainty_eV_per_A2_amu=(
                    analysis.uncertainty_eV_per_A2_amu
                ),
                thermochemistry=tuple(
                    (field.name, float(getattr(thermo, field.name)))
                    for field in fields(thermo)
                ),
                masses_amu=masses_snapshot,
                mass_sha256=_array_sha256(masses_snapshot),
                hessian_sha256=cartesian.hessian_sha256,
                evaluation_sha256=cartesian.evaluation_sha256,
                temperature_K=float(mw_job.temperature),
                pressure_kPa=float(mw_job.pressure_kpa),
                ilowfreq=int(mw_job.ilowfreq),
                omega0_cm1=float(mw_job.omega0_cm1),
                nu_floor_cm1=float(mw_job.nu_floor_cm1),
                symmetry_number=int(mw_job.symmetry_number),
            )
            mode = "a"
        else:
            mode = "w"
        with open(self.output, mode, encoding="utf-8") as stream:
            self._write_cartesian(stream, cartesian)
        return FrequencyQuantityResult(
            canonical_method=self.method,
            cartesian_curvature=cartesian,
            physical_mass_weighted=physical,
            deprecated_alias=self.deprecated_alias,
        )


class NonMWFrequency(FrequencyBase):
    """
    Non-mass-weighted frequency analysis.
    
    WARNING: This method does not account for atomic masses and will give
             incorrect frequencies. It's mainly for debugging purposes.
    """

    def compute_frequencies(self, hessian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._compute_nonmw(hessian_matrix)


class BothFrequency(FrequencyBase):
    """
    Dual-mode frequency analysis.
    
    Produces both mass-weighted and non-mass-weighted results in one run.
    """

    def _write_combined_output(self, mw_freqs: np.ndarray, mw_modes: np.ndarray,
                               mw_thermo: ThermoResults, nonmw_freqs: np.ndarray,
                               nonmw_modes: np.ndarray, nonmw_thermo: ThermoResults) -> None:
        """
        Write a combined report for MW and non-MW analyses.

        Args:
            mw_freqs: Mass-weighted frequencies (cm⁻¹).
            mw_modes: Mass-weighted normal modes (Cartesian).
            mw_thermo: Thermochemistry from MW frequencies.
            nonmw_freqs: Non-mass-weighted frequencies (cm⁻¹).
            nonmw_modes: Non-mass-weighted normal modes (Cartesian).
            nonmw_thermo: Thermochemistry from non-MW frequencies.
        """
        self.log_info(["\nMASS-WEIGHTED ANALYSIS\n"])
        self._write_output(mw_freqs, mw_modes, mw_thermo)
        self.log_info(["\nNON-MASS-WEIGHTED ANALYSIS\n"])
        self._write_output(nonmw_freqs, nonmw_modes, nonmw_thermo)

    def run(self, hessian=None) -> None:
        hessian = self.get_hessian(hessian)
        self.results = dict(atoms=self.atoms, hessian=hessian)
        for name, compute in (("mw", self._compute_mw), ("nonmw", self._compute_nonmw)):
            freqs_cm1, modes_cart = compute(hessian)
            if self.treat_imag_as_real:
                tol = float(self._print.imag_tol_cm1)
                freqs_cm1 = np.where(freqs_cm1 < -tol, freqs_cm1, np.abs(freqs_cm1))
            thermo = self.compute_thermo(freqs_cm1)
            self.results[name] = dict(freqs_cm1=freqs_cm1, modes_cart=modes_cart, thermo=thermo)
        mw, nonmw = self.results["mw"], self.results["nonmw"]
        self._write_combined_output(mw["freqs_cm1"], mw["modes_cart"], mw["thermo"],
                                    nonmw["freqs_cm1"], nonmw["modes_cart"], nonmw["thermo"])
        if self.verbosity == 10:
            self._write_summary(mw["freqs_cm1"], mw["modes_cart"], mw["thermo"],
                                title="MASS-WEIGHTED ANALYSIS")
            self._write_summary(nonmw["freqs_cm1"], nonmw["modes_cart"], nonmw["thermo"],
                                mode="a", title="NON-MASS-WEIGHTED ANALYSIS")

def route2_frequency_outcome(result, raw_calc):
    """Status fields of one Route-2 FREQ job from its result and calculator.

    Returns ``(final_metrics, converged, termination_reason,
    termination_class)``.  A V4/V5 quantity record carries its own metrics; the
    mass-weighted path reads the calculator's last mode analysis and Hessian
    record, so a caller running several structures must call this right
    after each structure's job.
    """
    final_metrics = {}
    if isinstance(result, FrequencyQuantityResult):
        final_metrics.update(result.to_final_metrics())
        if not result.cartesian_curvature.computed_operator_quality_passed:
            return (final_metrics, False, "computed_operator_qa_failed",
                    "validation_failure")
        return final_metrics, True, "calculation_completed", None
    analysis = getattr(raw_calc, "last_frequency_mode_analysis", None)
    if analysis is not None:
        final_metrics.update({
            "rigid_rank": int(analysis.rigid_rank),
            "internal_mode_count": int(analysis.internal_dimension),
            "resolved_negative_count": int(analysis.resolved_negative_count),
            "resolved_positive_count": int(analysis.resolved_positive_count),
            "uncertain_count": int(analysis.uncertain_count),
            "eigenvalues_eV_per_A2_amu": [
                float(value) for value in analysis.eigenvalues_eV_per_A2_amu
            ],
        })
    evaluation = getattr(raw_calc, "last_hessian_evaluation", None)
    if evaluation is not None:
        final_metrics["hessian_eV_per_A2"] = (
            np.asarray(
                evaluation.hessian_eV_per_A2,
                dtype=np.float64,
            ).tolist()
        )
    return final_metrics, True, "calculation_completed", None


# ======================================================================
# Front driver 
# ======================================================================
class Frequency:
    def __init__(self, output: str, atoms: Atoms, params: Optional[FrequencyParams] = None, paras: Optional[dict] = None):
        self.output = output
        self.atoms = atoms
        self.params = params if params is not None else FrequencyParams()
        if isinstance(paras, dict):
            user = _select_subdict(paras, ("freq", "frequency", "frequency_analysis"))
            if "deprecated_alias" in _lower_keys(user):
                raise ValueError(
                    "deprecated_alias is derived internally and cannot be supplied."
                )
            _update_dataclass_from_dict(self.params, user)

        # ---- Back-compat: map legacy 'mode' -> 'method' if present ----
        if hasattr(self.params, "method"):
            if isinstance(paras, dict):
                _user_chk = _select_subdict(paras, ("freq", "frequency", "frequency_analysis"))
                if isinstance(_user_chk, dict) and ("mode" in _user_chk) and ("method" not in _user_chk):
                    self.params.method = str(_user_chk["mode"]).lower()

        # ---- Back-compat: pressure_pa -> pressure_kpa ----
        if isinstance(paras, dict):
            _low = _lower_keys(_select_subdict(paras, ("freq", "frequency", "frequency_analysis")))
            if "pressure_pa" in _low and "pressure_kpa" not in _low:
                try:
                    _pa_val = float(_low["pressure_pa"])
                    self.params.pressure_kpa = _pa_val / 1000.0
                except Exception:
                    pass  # leave for later validation

        # ---- Merge print-layer parameters (advanced) ----
        self.print_params = PrintParams()
        if isinstance(paras, dict):
            _user_print = _select_subdict(paras, ("freq", "frequency", "frequency_analysis"))
            _update_dataclass_from_dict(self.print_params, _user_print)

        # ---- Basic validation ----
        if float(self.params.temperature) <= 0:
            raise ValueError("temperature must be > 0 K")
        if float(self.params.pressure_kpa) <= 0:
            raise ValueError("pressure_kpa must be > 0 kPa")
        if str(self.params.method).lower() not in (
            "mw", "nonmw", "both", "cartesian-curvature"
        ):
            raise ValueError(
                'method must be one of: "mw", "nonmw", "both", '
                '"cartesian-curvature"'
            )

     
  

    def _run_single(self, atoms, output, hessian=None):
        from maple.function.calculator.route2 import (
            is_pure_mace_polar_workflow_calculator,
        )
        from ..pure_nonmd_status import is_pure_torch_v4
        from maple.function.route2_smd_profiles import (
            normalize_frequency_method_request,
        )

        pure_frozen_workflow = is_pure_mace_polar_workflow_calculator(atoms.calc)
        pure_torch_v4 = is_pure_torch_v4(atoms)
        frequency_request = normalize_frequency_method_request(
            self.params.method, pure_torch_v4=pure_torch_v4
        )
        method = frequency_request.canonical_method
        if pure_frozen_workflow:
            if method != "mw" and not (
                pure_torch_v4 and method in {"cartesian-curvature", "both"}
            ):
                raise ValueError(
                    "pure frozen total-PES FREQ requires method='mw'."
                )
            if bool(self.params.treat_imag_as_real):
                raise ValueError(
                    "pure frozen total-PES FREQ forbids treat_imag_as_real; "
                    "raw mode signs and uncertainty must be preserved."
                )

        if pure_torch_v4 and method in {"cartesian-curvature", "both"}:
            job = PureTorchV4FrequencyQuantities(
                method=method,
                deprecated_alias=frequency_request.deprecated_alias,
                output=output,
                atoms=atoms,
                temperature=self.params.temperature,
                pressure_kpa=self.params.pressure_kpa,
                ilowfreq=self.params.ilowfreq,
                device=self.params.device,
            )
        elif pure_frozen_workflow:
            job = PureFrozenMWFrequency(
                output=output, atoms=atoms,
                temperature=self.params.temperature,
                pressure_kpa=self.params.pressure_kpa,
                ilowfreq=self.params.ilowfreq, device=self.params.device,
            )
        elif method == "both":
            job = BothFrequency(
                output=output, atoms=atoms,
                temperature=self.params.temperature,
                pressure_kpa=self.params.pressure_kpa,
                ilowfreq=self.params.ilowfreq, device=self.params.device,
                batch_size=self.params.batch_size,
            )
        elif method == "nonmw":
            job = NonMWFrequency(
                output=output, atoms=atoms,
                temperature=self.params.temperature,
                pressure_kpa=self.params.pressure_kpa,
                ilowfreq=self.params.ilowfreq, device=self.params.device,
                batch_size=self.params.batch_size,
            )
        else:  # "mw"
            job = MWFrequency(
                output=output, atoms=atoms,
                temperature=self.params.temperature,
                pressure_kpa=self.params.pressure_kpa,
                ilowfreq=self.params.ilowfreq, device=self.params.device,
                batch_size=self.params.batch_size,
            )
        job.verbosity = int(self.params.verbose)
        job.treat_imag_as_real = bool(self.params.treat_imag_as_real)
        # pass print-layer params if available
        if hasattr(self, "print_params"):
            job._print = self.print_params
        # Route-2 jobs return their quantity record; estimators publish job.results.
        self._last_job_result = job.run() if hessian is None else job.run(hessian=hessian)
        self.mode_analysis = getattr(job, "mode_analysis", None)
        return getattr(job, "results", None)


    def run(self) -> FrequencyQuantityResult | None:
        with timer("Frequency Calculation"):
            if not isinstance(self.atoms, (list, Molecules)):
                self.results = self._run_single(self.atoms, self.output)
                return self._last_job_result
            from collections import OrderedDict
            from pathlib import Path
            from ..optimization.algorithm._common import member_outputs
            from ..md.logger import _backup_file

            atoms_list = self.atoms.multiatoms if isinstance(self.atoms, Molecules) else self.atoms
            from maple.function.calculator.route2 import is_pure_mace_polar_workflow_calculator
            if any(is_pure_mace_polar_workflow_calculator(a.calc) for a in atoms_list):
                if self._route2_member_batch(atoms_list):
                    return self._run_route2_members(atoms_list)
                raise NotImplementedError(
                    "Route-2 pure total-PES FREQ evaluates one molecule per job."
                )
            outputs = member_outputs(self.output, atoms_list, ())
            for output in outputs:
                _backup_file(Path(os.path.splitext(output)[0] + '.sum'))
            groups = OrderedDict()
            for i, atoms in enumerate(atoms_list):
                groups.setdefault(id(atoms.calc), []).append(i)
            self.results = [None] * len(atoms_list)
            with open(self.output, 'a') as file:
                for indices in groups.values():
                    members = [atoms_list[i] for i in indices]
                    result = calculate_batch(members[0].calc, members, ['hessian'], self.params.batch_size)
                    for i, hessian in zip(indices, result['hessian']):
                        self.results[i] = self._run_single(atoms_list[i], outputs[i], hessian)
                        file.write(f'Member {i + 1}: frequency analysis completed; output: {outputs[i]}\n')
                        file.flush()
                file.write(f'Frequency analysis completed for {len(atoms_list)} members.\n')

    @staticmethod
    def _route2_member_batch(atoms_list) -> bool:
        """Whether every structure uses one calculator of a member-batch profile."""
        from maple.function.route2_smd_profiles import route2_member_batch_allowed

        calc = atoms_list[0].calc
        if any(atoms.calc is not calc for atoms in atoms_list):
            return False
        raw = getattr(calc, "raw_calculator", calc)
        spec = getattr(raw, "profile_spec", None)
        return spec is not None and route2_member_batch_allowed(spec, "freq")

    def _run_route2_members(self, atoms_list):
        """V5 member batch: one single-structure Route-2 FREQ per member.

        Members run one after another; each Hessian keeps the V5 row-batched
        (or force-difference fallback) evaluation of a single structure.  A
        failing member gets the execution-failure status a single job
        records, and the next member still runs.
        """
        from pathlib import Path
        from ..optimization.algorithm._common import member_outputs
        from ..md.logger import _backup_file
        from ..pure_nonmd_status import MemberBatchResult, make_status
        from maple.function.route2_smd_profiles import (
            normalize_frequency_method_request,
        )
        from maple.solvation.coupling.state_equation import geometry_sha256

        method = normalize_frequency_method_request(
            self.params.method, pure_torch_v4=True
        ).canonical_method
        outputs = member_outputs(self.output, atoms_list, ())
        for output in outputs:
            _backup_file(Path(os.path.splitext(output)[0] + '.sum'))
        self.results = [None] * len(atoms_list)
        statuses = []
        with open(self.output, 'a') as file:
            for index, (atoms, output) in enumerate(zip(atoms_list, outputs)):
                raw_calc = getattr(atoms.calc, "raw_calculator", atoms.calc)
                try:
                    self.results[index] = self._run_single(atoms, output)
                    result = self._last_job_result
                    evaluation = getattr(raw_calc, "last_hessian_evaluation", None)
                    if not isinstance(result, FrequencyQuantityResult) and (
                        evaluation is None
                        or evaluation.geometry_sha256 != geometry_sha256(atoms)
                    ):
                        raise RuntimeError(
                            "Member Hessian record does not belong to this member."
                        )
                    metrics, converged, reason, termination_class = (
                        route2_frequency_outcome(result, raw_calc)
                    )
                    status = make_status(
                        workflow="freq", method=method, converged=converged,
                        termination_reason=reason,
                        termination_class=termination_class,
                        iterations=0, final_metrics=metrics, atoms=atoms,
                    )
                    note = "frequency analysis completed"
                except Exception as exc:
                    # Same record as a failed single-structure FREQ job.
                    status = make_status(
                        workflow="freq", method=method, converged=False,
                        termination_reason="exception", iterations=0,
                        final_metrics={
                            "error_type": type(exc).__name__, "error": str(exc),
                        },
                        atoms=atoms, executed=False,
                        termination_class="execution_failure",
                    )
                    note = f"frequency analysis failed ({type(exc).__name__}: {exc})"
                statuses.append(status)
                file.write(f'Member {index + 1}: {note}; output: {output}\n')
                file.flush()
            file.write(f'Frequency analysis finished for {len(atoms_list)} members.\n')
        return MemberBatchResult(tuple(outputs), tuple(statuses))

# Public API
__all__ = [
    'FrequencyBase', 'MWFrequency', 'PureFrozenMWFrequency',
    'PureTorchV4FrequencyQuantities', 'NonMWFrequency', 'BothFrequency', 'ThermoResults',
    'FrequencyParams', 'PrintParams', 'FrequencyDriver'
]
