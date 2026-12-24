"""Core utility functions and unit conversions for molecular dynamics simulations."""

import warnings
from typing import Dict, Optional, Tuple
import numpy as np
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

# ========== Physical Constants and Unit Conversions ==========

KELVIN_TO_HARTREE = 3.1668114e-6
HARTREE_TO_KELVIN = 1.0 / KELVIN_TO_HARTREE
AMU_TO_AU = 1822.888486209
FS_TO_AU = 41.341374575751
AU_TO_FS = 1.0 / FS_TO_AU
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HA_PER_ANG_TO_AU = BOHR_TO_ANGSTROM
EV_PER_ANG_TO_AU = 1.0 / (27.211386245988 * BOHR_TO_ANGSTROM)
EV_PER_ANG3_TO_BAR = 1.6021766208e-19 / 1e-30 * 1e-5
BAR_TO_EV_PER_ANG3 = 1.0 / EV_PER_ANG3_TO_BAR
AMU_ANG2_PER_FS2_TO_EV = 1.03642695e+2
DEFAULT_COMPRESSIBILITY = 4.5e-5  # 1/bar

VELOCITY_REPR_STANDARD = "standard"
VELOCITY_REPR_LFMIDDLE_CARRIED = "lfmiddle_carried"
_VALID_VELOCITY_REPRESENTATIONS = {VELOCITY_REPR_STANDARD, VELOCITY_REPR_LFMIDDLE_CARRIED}


# ========== Internal Helpers ==========

def _inertia_tensor(masses_au: np.ndarray, r_bohr: np.ndarray) -> np.ndarray:
    """Compute 3x3 inertia tensor I = sum_i m_i (|r_i|^2 E - r_i outer r_i)."""
    r2 = np.sum(r_bohr * r_bohr, axis=1)
    return float(np.dot(masses_au, r2)) * np.eye(3) - (r_bohr.T * masses_au) @ r_bohr


# ========== Core MD Calculations ==========

def is_linear_molecule(atoms: Atoms, tol: float = 1e-8) -> bool:
    """Return True if a non-periodic system is effectively linear."""
    if any(atoms.pbc):
        return False
    n_atoms = len(atoms)
    if n_atoms <= 1:
        return False
    if n_atoms == 2:
        return True
    positions = atoms.get_positions()
    masses = atoms.get_masses()
    total_mass = float(np.sum(masses))
    if total_mass <= 0:
        return False
    com = np.sum(masses[:, None] * positions, axis=0) / total_mass
    centered = positions - com
    if np.linalg.matrix_rank(centered, tol=tol) <= 1:
        return True
    inertia = _inertia_tensor(masses * AMU_TO_AU, centered * ANGSTROM_TO_BOHR)
    eigvals = np.sort(np.linalg.eigvalsh(inertia))
    return bool(eigvals[0] < tol * max(eigvals[-1], 1.0))


def get_initialization_dof_policy(
    atoms: Atoms,
    remove_com: bool = True,
    remove_angular: bool = False,
) -> Dict[str, object]:
    """Return initialization DOF policy for velocity generation."""
    warnings_list = []
    is_pbc = any(atoms.pbc)
    angular_active = bool(remove_angular and not is_pbc)
    if remove_angular and is_pbc:
        warnings_list.append(
            "remove_angular is ignored for periodic systems because global rigid-body rotation is not well-defined under PBC."
        )
    rotational_removed = (2 if is_linear_molecule(atoms) else 3) if angular_active else 0
    return {
        "atoms": atoms,
        "is_pbc": is_pbc,
        "angular_active": angular_active,
        "linear_active": bool(remove_com or angular_active),
        "rotational_dof_removed": rotational_removed,
        "warnings": warnings_list,
    }


def get_runtime_dof_policy(
    atoms: Atoms,
    remove_com_every: int = 0,
    remove_angular_every: int = 0,
) -> Dict[str, object]:
    """Return runtime DOF policy for temperature control and logging."""
    warnings_list = []
    is_pbc = any(atoms.pbc)
    angular_requested = remove_angular_every > 0
    if is_pbc and angular_requested:
        warnings_list.append(
            "remove_angular_every is ignored for periodic systems because global rigid-body rotation is not well-defined under PBC. remove_com_every remains an independent optional runtime COM-drift removal under PBC."
        )
        angular_requested = False
    angular_active = bool(angular_requested)
    rotational_removed = (2 if is_linear_molecule(atoms) else 3) if angular_active else 0
    return {
        "atoms": atoms,
        "is_pbc": is_pbc,
        "angular_active": angular_active,
        "linear_active": bool(angular_active or remove_com_every > 0),
        "rotational_dof_removed": rotational_removed,
        "warnings": warnings_list,
    }


def get_n_dof_from_policy(policy: Dict[str, object], n_atoms: Optional[int] = None) -> int:
    """Convert a DOF policy dictionary into an active N_dof count."""
    if n_atoms is None:
        atoms = policy.get("atoms")
        if atoms is None:
            raise ValueError("n_atoms is required when policy does not include atoms")
        n_atoms = len(atoms)
    n_dof = 3 * n_atoms - (3 if policy.get("linear_active", False) else 0)
    n_dof -= int(policy.get("rotational_dof_removed", 0))
    return max(n_dof, 1)


def describe_dof_policy(policy: Dict[str, object]) -> str:
    """Return a short human-readable DOF description for logs/summaries."""
    if policy.get("is_pbc", False):
        return "PBC: 3N - 3 (runtime COM removal)" if policy.get("linear_active", False) else "PBC: 3N"
    if policy.get("angular_active", False):
        return f"isolated: 3N - 3 - {int(policy.get('rotational_dof_removed', 0))} (runtime angular removal)"
    if policy.get("linear_active", False):
        return "isolated: 3N - 3 (runtime COM removal)"
    return "isolated: 3N"


def calculate_kinetic_energy(atoms: Atoms, velocities: np.ndarray) -> float:
    """Calculate total kinetic energy in Hartree: KE = 0.5 * sum(m_i * v_i^2)."""
    masses = atoms.get_masses() * AMU_TO_AU
    return 0.5 * np.sum(masses[:, None] * velocities**2)


def calculate_temperature(atoms: Atoms, velocities: np.ndarray, n_dof: Optional[int] = None) -> float:
    """Calculate instantaneous temperature in Kelvin: T = 2 * KE / (N_dof * k_B)."""
    kinetic = calculate_kinetic_energy(atoms, velocities)
    if n_dof is None:
        n_atoms = len(atoms)
        n_dof = 3 * n_atoms if any(atoms.pbc) else 3 * n_atoms - 3
    if n_dof <= 0:
        return 0.0
    return 2.0 * kinetic / (n_dof * KELVIN_TO_HARTREE)


def compute_instantaneous_pressure(
    atoms: Atoms,
    velocities: np.ndarray,
    stress_warned: bool = False,
    class_name: str = "Barostat",
) -> Tuple[float, bool]:
    """Compute instantaneous pressure in bar from the virial theorem: P = (2*KE + W)/(3*V)."""
    volume = atoms.get_volume()
    masses_amu = atoms.get_masses()
    v_ang_per_fs = velocities * BOHR_TO_ANGSTROM / AU_TO_FS
    ke_ev = 0.5 * np.sum(masses_amu[:, None] * v_ang_per_fs**2) * AMU_ANG2_PER_FS2_TO_EV

    virial_ev = 0.0
    new_stress_warned = stress_warned
    try:
        stress = atoms.get_stress(voigt=True)
        virial_ev = -volume * (stress[0] + stress[1] + stress[2])
    except (PropertyNotImplementedError, RuntimeError):
        if not stress_warned:
            warnings.warn(
                f"{class_name}: calculator does not provide a stress tensor; "
                "pressure estimated from kinetic term only (ideal-gas approximation). "
                "For accurate NPT simulations, use a calculator that supports stress.",
                UserWarning, stacklevel=2,
            )
            new_stress_warned = True

    return ((2.0 * ke_ev + virial_ev) / (3.0 * volume)) * EV_PER_ANG3_TO_BAR, new_stress_warned


def remove_center_of_mass_motion(atoms: Atoms, velocities: np.ndarray) -> np.ndarray:
    """Remove center-of-mass translational motion."""
    masses = atoms.get_masses() * AMU_TO_AU
    return velocities - np.sum(masses[:, None] * velocities, axis=0) / np.sum(masses)


def remove_rigid_body_rotation(atoms: Atoms, velocities: np.ndarray) -> np.ndarray:
    """Project out rigid-body rotation in the center-of-mass frame."""
    if any(atoms.pbc) or len(atoms) <= 1:
        return velocities.copy()
    masses = atoms.get_masses() * AMU_TO_AU
    positions_au = atoms.get_positions() * ANGSTROM_TO_BOHR
    com = np.sum(masses[:, None] * positions_au, axis=0) / np.sum(masses)
    r = positions_au - com
    L = np.sum(masses[:, None] * np.cross(r, velocities), axis=0)
    I = _inertia_tensor(masses, r)
    try:
        omega = np.linalg.solve(I, L)
    except np.linalg.LinAlgError:
        omega = np.linalg.lstsq(I, L, rcond=None)[0]
    return velocities - np.cross(omega, r)


def initialize_velocities(
    atoms: Atoms,
    temperature: float,
    remove_com: bool = True,
    remove_rotation: bool = False,
    remove_angular: Optional[bool] = None,
    target_n_dof: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Initialize velocities from Maxwell-Boltzmann distribution in atomic units."""
    if rng is None:
        rng = np.random.default_rng()
    if remove_angular is None:
        remove_angular = bool(remove_rotation)
    if remove_angular:
        remove_com = True
        remove_rotation = True

    kT = temperature * KELVIN_TO_HARTREE
    masses = atoms.get_masses() * AMU_TO_AU
    n_atoms = len(atoms)
    velocities = rng.standard_normal(size=(n_atoms, 3)) * np.sqrt(kT / masses)[:, None]

    if remove_com:
        velocities = remove_center_of_mass_motion(atoms, velocities)
    if remove_rotation and not any(atoms.pbc):
        velocities = remove_rigid_body_rotation(atoms, velocities)

    if target_n_dof is None:
        init_policy = get_initialization_dof_policy(
            atoms, remove_com=bool(remove_com), remove_angular=bool(remove_angular)
        )
        n_dof = get_n_dof_from_policy(init_policy, n_atoms=n_atoms)
    else:
        n_dof = target_n_dof
    current_ke2 = np.sum(masses[:, None] * velocities**2)
    if n_dof > 0 and current_ke2 > 0:
        actual_temp = current_ke2 / (n_dof * KELVIN_TO_HARTREE)
        velocities *= np.sqrt(temperature / actual_temp)
    return velocities


# ========== Trajectory I/O ==========

def write_xyz_frame(
    file_handle,
    atoms: Atoms,
    energy: float,
    frame_number: int,
    velocity: Optional[np.ndarray] = None,
    include_velocities: bool = False,
    rng_state: Optional[str] = None,
    velocity_representation: Optional[str] = None,
):
    """Write a single frame to an XYZ file."""
    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    file_handle.write(f"{len(symbols)}\n")
    cell_str = ""
    if any(atoms.pbc):
        cp = atoms.cell.cellpar()
        pbc_tokens = " ".join("T" if p else "F" for p in atoms.pbc)
        cell_str = (
            f"  Cell = {cp[0]:.6f} {cp[1]:.6f} {cp[2]:.6f}"
            f" {cp[3]:.6f} {cp[4]:.6f} {cp[5]:.6f}  PBC = {pbc_tokens}"
        )
    file_handle.write(f"Frame {frame_number}  Energy = {energy:.10f} Hartree{cell_str}\n")
    if include_velocities and velocity is not None:
        for symbol, (x, y, z), (vx, vy, vz) in zip(symbols, positions, velocity):
            file_handle.write(
                f"{symbol:2s} {x:15.8f} {y:15.8f} {z:15.8f}  {vx:12.6f} {vy:12.6f} {vz:12.6f}\n"
            )
    else:
        for symbol, (x, y, z) in zip(symbols, positions):
            file_handle.write(f"{symbol:2s} {x:15.8f} {y:15.8f} {z:15.8f}\n")


def write_xyz_trajectory(filename: str, atoms_list: list, energies: list, append: bool = False):
    """Write multiple frames to an XYZ file."""
    with open(filename, "a" if append else "w") as f:
        for i, (atoms, energy) in enumerate(zip(atoms_list, energies)):
            write_xyz_frame(f, atoms, energy, frame_number=i)


# ========== Velocity Utilities ==========

def apply_runtime_motion_projection(
    atoms: Atoms,
    velocities: np.ndarray,
    step: int,
    remove_com_every: int = 0,
    remove_angular_every: int = 0,
) -> tuple[np.ndarray, str]:
    """Apply runtime COM/angular projection according to configured cadence."""
    out = velocities.copy()
    if any(atoms.pbc):
        if remove_com_every and step % remove_com_every == 0:
            return remove_center_of_mass_motion(atoms, out), "com"
        return out, "none"
    if remove_angular_every and step % remove_angular_every == 0:
        out = remove_center_of_mass_motion(atoms, out)
        return remove_rigid_body_rotation(atoms, out), "angular"
    if remove_com_every and step % remove_com_every == 0:
        return remove_center_of_mass_motion(atoms, out), "com"
    return out, "none"


def normalize_velocity_representation(representation: Optional[str]) -> str:
    return representation if representation in _VALID_VELOCITY_REPRESENTATIONS else VELOCITY_REPR_STANDARD


def get_atoms_velocity_representation(atoms: Atoms) -> str:
    return normalize_velocity_representation(atoms.info.get("velocity_representation"))


def set_atoms_velocity_representation(atoms: Atoms, representation: str) -> str:
    normalized = normalize_velocity_representation(representation)
    atoms.info["velocity_representation"] = normalized
    return normalized


def standard_to_lfmiddle_carried(
    atoms: Atoms, velocities: np.ndarray, forces: np.ndarray, timestep_au: float
) -> np.ndarray:
    """Convert standard velocities to LF-Middle carried velocities: v - 0.5 * (F/m) * dt."""
    masses = atoms.get_masses() * AMU_TO_AU
    return velocities - 0.5 * timestep_au * forces / masses[:, None]


def lfmiddle_carried_to_standard(
    atoms: Atoms, velocities: np.ndarray, forces: np.ndarray, timestep_au: float
) -> np.ndarray:
    """Convert LF-Middle carried velocities back to standard velocities: v + 0.5 * (F/m) * dt."""
    masses = atoms.get_masses() * AMU_TO_AU
    return velocities + 0.5 * timestep_au * forces / masses[:, None]


def scale_velocities_to_temperature(atoms: Atoms, velocities: np.ndarray, target_temperature: float) -> np.ndarray:
    """Scale velocities to match target temperature."""
    current_temp = calculate_temperature(atoms, velocities)
    if current_temp < 1e-10:
        return velocities
    return velocities * np.sqrt(target_temperature / current_temp)


# ========== Statistics ==========

def calculate_momentum(atoms: Atoms, velocities: np.ndarray) -> np.ndarray:
    """Calculate total linear momentum vector in atomic units."""
    masses = atoms.get_masses() * AMU_TO_AU
    return np.sum(masses[:, None] * velocities, axis=0)


def calculate_angular_momentum(
    atoms: Atoms, velocities: np.ndarray, origin: Optional[np.ndarray] = None
) -> np.ndarray:
    """Calculate total angular momentum L = sum_i (r_i - origin) x (m_i * v_i) in atomic units."""
    masses = atoms.get_masses() * AMU_TO_AU
    positions = atoms.get_positions() * ANGSTROM_TO_BOHR
    origin_au = (
        np.sum(masses[:, None] * positions, axis=0) / np.sum(masses)
        if origin is None
        else np.asarray(origin) * ANGSTROM_TO_BOHR
    )
    return np.sum(masses[:, None] * np.cross(positions - origin_au, velocities), axis=0)
