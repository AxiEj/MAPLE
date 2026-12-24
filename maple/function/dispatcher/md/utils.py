"""Core molecular dynamics constants, thermodynamics, DOF policy, and trajectory utilities."""
from typing import Dict, Optional, Tuple
import warnings

import numpy as np
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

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
DEFAULT_COMPRESSIBILITY = 4.5e-5

VELOCITY_REPR_STANDARD = "standard"
VELOCITY_REPR_LFMIDDLE_CARRIED = "lfmiddle_carried"
_VALID_VELOCITY_REPRESENTATIONS = {VELOCITY_REPR_STANDARD, VELOCITY_REPR_LFMIDDLE_CARRIED}


def _inertia_tensor(masses: np.ndarray, r: np.ndarray) -> np.ndarray:
    r2 = np.sum(r * r, axis=1)
    return np.sum(masses * r2) * np.eye(3) - (r.T * masses) @ r


def is_linear_molecule(atoms: Atoms, tol: float = 1e-8) -> bool:
    if any(atoms.pbc):
        return False
    n_atoms = len(atoms)
    if n_atoms <= 1:
        return False
    if n_atoms == 2:
        return True
    positions, masses = atoms.get_positions(), atoms.get_masses()
    total_mass = np.sum(masses)
    if total_mass <= 0:
        return False
    centered = positions - np.sum(masses[:, None] * positions, axis=0) / total_mass
    if np.linalg.matrix_rank(centered, tol=tol) <= 1:
        return True
    eigvals = np.sort(np.linalg.eigvalsh(_inertia_tensor(masses * AMU_TO_AU, centered * ANGSTROM_TO_BOHR)))
    return bool(eigvals[0] < tol * max(eigvals[-1], 1.0))


def get_initialization_dof_policy(atoms: Atoms, remove_com: bool = True, remove_angular: bool = False) -> Dict[str, object]:
    is_pbc = any(atoms.pbc)
    warnings_list = []
    angular_active = bool(remove_angular and not is_pbc)
    if remove_angular and is_pbc:
        warnings_list.append("remove_angular is ignored for periodic systems because global rigid-body rotation is not well-defined under PBC.")
    linear_active = bool(remove_com or angular_active)
    rot_removed = (2 if is_linear_molecule(atoms) else 3) if angular_active else 0
    return {"atoms": atoms, "is_pbc": is_pbc, "angular_active": angular_active, "linear_active": linear_active, "rotational_dof_removed": rot_removed, "warnings": warnings_list}


def get_runtime_dof_policy(atoms: Atoms, remove_com_every: int = 0, remove_angular_every: int = 0) -> Dict[str, object]:
    is_pbc = any(atoms.pbc)
    warnings_list = []
    angular_req, linear_req = remove_angular_every > 0, remove_com_every > 0
    if is_pbc and angular_req:
        warnings_list.append("remove_angular_every is ignored for periodic systems because global rigid-body rotation is not well-defined under PBC. remove_com_every remains an independent optional runtime COM-drift removal under PBC.")
        angular_req = False
    angular_active = bool(angular_req)
    linear_active = bool(angular_active or linear_req)
    rot_removed = (2 if is_linear_molecule(atoms) else 3) if angular_active else 0
    return {"atoms": atoms, "is_pbc": is_pbc, "angular_active": angular_active, "linear_active": linear_active, "rotational_dof_removed": rot_removed, "warnings": warnings_list}


def get_n_dof_from_policy(policy: Dict[str, object], n_atoms: Optional[int] = None) -> int:
    if n_atoms is None:
        atoms = policy.get("atoms")
        if atoms is None:
            raise ValueError("n_atoms is required when policy does not include atoms")
        n_atoms = len(atoms)
    n_dof = 3 * n_atoms - (3 if policy.get("linear_active", False) else 0) - int(policy.get("rotational_dof_removed", 0))
    return max(n_dof, 1)


def describe_dof_policy(policy: Dict[str, object]) -> str:
    if policy.get("is_pbc", False):
        return "PBC: 3N - 3 (runtime COM removal)" if policy.get("linear_active", False) else "PBC: 3N"
    if policy.get("angular_active", False):
        return f"isolated: 3N - 3 - {int(policy.get('rotational_dof_removed', 0))} (runtime angular removal)"
    return "isolated: 3N - 3 (runtime COM removal)" if policy.get("linear_active", False) else "isolated: 3N"


def calculate_kinetic_energy(atoms: Atoms, velocities: np.ndarray, masses_au: Optional[np.ndarray] = None) -> float:
    masses = atoms.get_masses() * AMU_TO_AU if masses_au is None else masses_au
    return float(0.5 * np.einsum("i,ij,ij->", masses, velocities, velocities))


def calculate_temperature(atoms: Atoms, velocities: np.ndarray, n_dof: Optional[int] = None,
                          masses_au: Optional[np.ndarray] = None, kinetic_energy: Optional[float] = None) -> float:
    kinetic = calculate_kinetic_energy(atoms, velocities, masses_au=masses_au) if kinetic_energy is None else kinetic_energy
    if n_dof is None:
        n_atoms = len(atoms)
        n_dof = 3 * n_atoms if any(atoms.pbc) else 3 * n_atoms - 3
    return 0.0 if n_dof <= 0 else float(2.0 * kinetic / (n_dof * KELVIN_TO_HARTREE))


_V_AU_SQ_TO_EV = 0.5 * (BOHR_TO_ANGSTROM / AU_TO_FS) ** 2 * AMU_ANG2_PER_FS2_TO_EV


def compute_instantaneous_pressure(atoms: Atoms, velocities: np.ndarray, stress_warned: bool = False,
                                   class_name: str = "Barostat", *, stress: Optional[np.ndarray] = None,
                                   masses: Optional[np.ndarray] = None,
                                   volume: Optional[float] = None) -> Tuple[float, bool]:
    vol = atoms.get_volume() if volume is None else float(volume)
    m = atoms.get_masses() if masses is None else masses
    ke_ev = float(np.einsum("i,ij,ij->", m, velocities, velocities)) * _V_AU_SQ_TO_EV
    virial_ev, new_warned = 0.0, stress_warned
    if stress is not None:
        virial_ev = -vol * float(stress[0] + stress[1] + stress[2])
    else:
        try:
            s = atoms.get_stress(voigt=True)
            virial_ev = -vol * float(s[0] + s[1] + s[2])
        except (PropertyNotImplementedError, NotImplementedError, RuntimeError):
            if not stress_warned:
                warnings.warn(
                    f"{class_name}: calculator does not provide a stress tensor; pressure estimated from kinetic term only (ideal-gas approximation). For accurate NPT simulations, use a calculator that supports stress.",
                    UserWarning, stacklevel=2,
                )
                new_warned = True
    return float(((2.0 * ke_ev + virial_ev) / (3.0 * vol)) * EV_PER_ANG3_TO_BAR), new_warned


def remove_center_of_mass_motion(atoms: Atoms, velocities: np.ndarray) -> np.ndarray:
    masses = atoms.get_masses() * AMU_TO_AU
    return velocities - np.sum(masses[:, None] * velocities, axis=0) / np.sum(masses)


def remove_rigid_body_rotation(atoms: Atoms, velocities: np.ndarray) -> np.ndarray:
    if any(atoms.pbc) or len(atoms) <= 1:
        return velocities.copy()
    masses = atoms.get_masses() * AMU_TO_AU
    pos_au = atoms.get_positions() * ANGSTROM_TO_BOHR
    r = pos_au - np.sum(masses[:, None] * pos_au, axis=0) / np.sum(masses)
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
    if rng is None:
        rng = np.random.default_rng()
    if remove_angular is None:
        remove_angular = bool(remove_rotation)
    if remove_angular:
        remove_com = remove_rotation = True

    kT = temperature * KELVIN_TO_HARTREE
    masses = atoms.get_masses() * AMU_TO_AU
    n_atoms = len(atoms)
    velocities = rng.standard_normal(size=(n_atoms, 3)) * np.sqrt(kT / masses)[:, None]
    if remove_com:
        velocities = remove_center_of_mass_motion(atoms, velocities)
    if remove_rotation and not any(atoms.pbc):
        velocities = remove_rigid_body_rotation(atoms, velocities)

    if target_n_dof is None:
        n_dof = get_n_dof_from_policy(get_initialization_dof_policy(atoms, remove_com=bool(remove_com), remove_angular=bool(remove_angular)), n_atoms=n_atoms)
    else:
        n_dof = target_n_dof
    current_ke2 = np.sum(masses[:, None] * velocities ** 2)
    if n_dof > 0 and current_ke2 > 0:
        velocities *= np.sqrt(temperature / (current_ke2 / (n_dof * KELVIN_TO_HARTREE)))
    return velocities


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
    positions, symbols = atoms.get_positions(), atoms.get_chemical_symbols()
    cell_str = ""
    if any(atoms.pbc):
        cp = atoms.cell.cellpar()
        pbc_toks = " ".join("T" if p else "F" for p in atoms.pbc)
        cell_str = f"  Cell = {cp[0]:.6f} {cp[1]:.6f} {cp[2]:.6f} {cp[3]:.6f} {cp[4]:.6f} {cp[5]:.6f}  PBC = {pbc_toks}"
    lines = [f"{len(symbols)}\n", f"Frame {frame_number}  Energy = {energy:.10f} Hartree{cell_str}\n"]
    if include_velocities and velocity is not None:
        lines.extend(f"{s:2s} {x:15.8f} {y:15.8f} {z:15.8f}  {vx:12.6f} {vy:12.6f} {vz:12.6f}\n" for s, (x, y, z), (vx, vy, vz) in zip(symbols, positions, velocity))
    else:
        lines.extend(f"{s:2s} {x:15.8f} {y:15.8f} {z:15.8f}\n" for s, (x, y, z) in zip(symbols, positions))
    file_handle.write("".join(lines))


def write_xyz_trajectory(filename: str, atoms_list: list, energies: list, append: bool = False):
    with open(filename, "a" if append else "w") as f:
        for i, (atoms, energy) in enumerate(zip(atoms_list, energies)):
            write_xyz_frame(f, atoms, energy, frame_number=i)


def apply_runtime_motion_projection(atoms: Atoms, velocities: np.ndarray, step: int, remove_com_every: int = 0, remove_angular_every: int = 0) -> tuple[np.ndarray, str]:
    do_com = bool(remove_com_every and step % remove_com_every == 0)
    do_ang = bool(remove_angular_every and step % remove_angular_every == 0)
    if not (do_com or do_ang):
        return velocities, "none"
    if any(atoms.pbc):
        if do_com:
            return remove_center_of_mass_motion(atoms, velocities), "com"
        return velocities, "none"
    if do_ang:
        return remove_rigid_body_rotation(atoms, remove_center_of_mass_motion(atoms, velocities)), "angular"
    return remove_center_of_mass_motion(atoms, velocities), "com"


def normalize_velocity_representation(representation: Optional[str]) -> str:
    return representation if representation in _VALID_VELOCITY_REPRESENTATIONS else VELOCITY_REPR_STANDARD


def get_atoms_velocity_representation(atoms: Atoms) -> str:
    return normalize_velocity_representation(atoms.info.get("velocity_representation"))


def set_atoms_velocity_representation(atoms: Atoms, representation: str) -> str:
    normalized = normalize_velocity_representation(representation)
    atoms.info["velocity_representation"] = normalized
    return normalized


def standard_to_lfmiddle_carried(atoms: Atoms, velocities: np.ndarray, forces: np.ndarray, timestep_au: float) -> np.ndarray:
    masses = atoms.get_masses() * AMU_TO_AU
    return velocities - 0.5 * timestep_au * forces / masses[:, None]


def lfmiddle_carried_to_standard(atoms: Atoms, velocities: np.ndarray, forces: np.ndarray, timestep_au: float,
                                 inv_masses: Optional[np.ndarray] = None) -> np.ndarray:
    if inv_masses is not None:
        return velocities + (0.5 * timestep_au) * forces * inv_masses
    masses = atoms.get_masses() * AMU_TO_AU
    return velocities + 0.5 * timestep_au * forces / masses[:, None]


def scale_velocities_to_temperature(atoms: Atoms, velocities: np.ndarray, target_temperature: float) -> np.ndarray:
    t = calculate_temperature(atoms, velocities)
    return velocities if t < 1e-10 else velocities * np.sqrt(target_temperature / t)


def calculate_momentum(atoms: Atoms, velocities: np.ndarray) -> np.ndarray:
    masses = atoms.get_masses() * AMU_TO_AU
    return np.sum(masses[:, None] * velocities, axis=0)


def calculate_angular_momentum(atoms: Atoms, velocities: np.ndarray, origin: Optional[np.ndarray] = None) -> np.ndarray:
    masses = atoms.get_masses() * AMU_TO_AU
    positions = atoms.get_positions() * ANGSTROM_TO_BOHR
    orig = np.sum(masses[:, None] * positions, axis=0) / np.sum(masses) if origin is None else np.asarray(origin) * ANGSTROM_TO_BOHR
    return np.sum(np.cross(positions - orig, masses[:, None] * velocities), axis=0)
