"""Usage: fit bond and angle parameters with the Seminario method (shared core for mSeminario)."""

from math import acos

import numpy as np
from ase import Atoms

from .readparm import Angle, Bond

HARTREE_TO_KCAL_MOL = 627.509474
LINEAR_TOL = 1.0e-8


def apply_seminario(
    atoms: Atoms,
    hessian_cart: np.ndarray,
    bonds: list[Bond],
    angles: list[Angle],
    vibrational_scaling: float = 1.0,
) -> tuple[list[Bond], list[Angle]]:
    """Fill bond and angle instances using the Seminario method."""
    hessian = _validate_and_scale_hessian(atoms, hessian_cart)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    scaling_sq = float(vibrational_scaling) ** 2
    eig_cache = _build_block_eigen_cache(hessian, bonds, angles, negate=True, symmetric_angle_pairs=False)

    for bond in bonds:
        i, j = bond.atoms
        bond.rEq = _bond_length(positions, i, j)
        k_ij = _bond_force_constant(i, j, positions, eig_cache)
        k_ji = _bond_force_constant(j, i, positions, eig_cache)
        bond.kBond = max(float(np.real((k_ij + k_ji) * 0.25) * scaling_sq), 0.0)

    for angle in angles:
        i, j, k = angle.atoms
        angle.thetaEq = _angle_value(positions, i, j, k)
        k_theta = _angle_force_constant(i, j, k, positions, eig_cache)
        angle.kTheta = max(float(np.real(k_theta * 0.5) * scaling_sq), 0.0)

    return bonds, angles


def _validate_and_scale_hessian(atoms: Atoms, hessian_cart: np.ndarray) -> np.ndarray:
    hessian_input = np.asarray(hessian_cart, dtype=float)
    expected_shape = (3 * len(atoms), 3 * len(atoms))
    if hessian_input.shape != expected_shape:
        raise ValueError(
            f"Hessian shape {hessian_input.shape} does not match expected {expected_shape} for {len(atoms)} atoms."
        )
    return hessian_input * HARTREE_TO_KCAL_MOL


def _build_block_eigen_cache(
    hessian: np.ndarray,
    bonds: list[Bond],
    angles: list[Angle],
    *,
    negate: bool = True,
    symmetric_angle_pairs: bool = False,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    pairs: set[tuple[int, int]] = set()
    for bond in bonds:
        i, j = bond.atoms
        pairs.add((i, j))
        pairs.add((j, i))
    for angle in angles:
        i, j, k = angle.atoms
        pairs.add((i, j))
        pairs.add((k, j))
        if symmetric_angle_pairs:
            pairs.add((j, i))
            pairs.add((j, k))
    sign = -1.0 if negate else 1.0
    return {(i, j): np.linalg.eig(sign * _hessian_block(hessian, i, j)) for i, j in pairs}


def _hessian_block(hessian: np.ndarray, i: int, j: int) -> np.ndarray:
    i0, j0 = 3 * (i - 1), 3 * (j - 1)
    return hessian[i0:i0 + 3, j0:j0 + 3]


def _bond_length(positions: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(positions[j - 1] - positions[i - 1]))


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1.0e-16:
        raise ValueError("Cannot normalize a near-zero vector.")
    return vector / norm


def _angle_value(positions: np.ndarray, i: int, j: int, k: int) -> float:
    u_ji = _unit_vector(positions[i - 1] - positions[j - 1])
    u_jk = _unit_vector(positions[k - 1] - positions[j - 1])
    return float(acos(float(np.clip(np.dot(u_ji, u_jk), -1.0, 1.0))))


def _unit_normal(u_cb: np.ndarray, u_ab: np.ndarray) -> np.ndarray:
    cross = np.cross(u_cb, u_ab)
    norm = np.linalg.norm(cross)
    if norm < LINEAR_TOL:
        raise ValueError("Angle vectors are linearly dependent.")
    return cross / norm


def _orthonormal_perp_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return an orthonormal basis (e1, e2) spanning the plane perpendicular to unit vector u."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = _unit_vector(np.cross(u, ref))
    return e1, _unit_vector(np.cross(u, e1))


def _seminario_sum(vector: np.ndarray, eigenvalues: np.ndarray, eigenvectors: np.ndarray, *, conjugate: bool = False) -> complex:
    projs = np.abs(np.dot(vector, np.conjugate(eigenvectors) if conjugate else eigenvectors))
    return complex(np.sum(eigenvalues * projs))


def _bond_force_constant(
    atom_a: int,
    atom_b: int,
    positions: np.ndarray,
    eig_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
) -> complex:
    eigenvalues, eigenvectors = eig_cache[(atom_a, atom_b)]
    u_ab = _unit_vector(positions[atom_a - 1] - positions[atom_b - 1])
    return _seminario_sum(u_ab, eigenvalues, eigenvectors)


def _angle_force_constant_from_normals(
    atom_a: int,
    atom_b: int,
    atom_c: int,
    bond_length_ab: float,
    bond_length_cb: float,
    eig_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    u_pa: np.ndarray,
    u_pc: np.ndarray,
    scaling_1: float = 1.0,
    scaling_2: float = 1.0,
    *,
    conjugate: bool = False,
) -> complex:
    ev_ab, vec_ab = eig_cache[(atom_a, atom_b)]
    ev_cb, vec_cb = eig_cache[(atom_c, atom_b)]
    sum_first = _seminario_sum(u_pa, ev_ab, vec_ab, conjugate=conjugate) / float(scaling_1)
    sum_second = _seminario_sum(u_pc, ev_cb, vec_cb, conjugate=conjugate) / float(scaling_2)
    denom_1 = bond_length_ab**2 * sum_first
    denom_2 = bond_length_cb**2 * sum_second
    if abs(denom_1) < 1.0e-14 or abs(denom_2) < 1.0e-14:
        return 0.0 + 0.0j
    springs = (1.0 / denom_1) + (1.0 / denom_2)
    if abs(springs) < 1.0e-14:
        return 0.0 + 0.0j
    return 1.0 / springs


def _angle_force_constant_linear(
    atom_a: int,
    atom_b: int,
    atom_c: int,
    positions: np.ndarray,
    bond_length_ab: float,
    bond_length_cb: float,
    eig_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    n_phi: int = 72,
    *,
    conjugate: bool = False,
    half_neg_real: bool = False,
) -> complex | float:
    """SO(3)-invariant average over bending directions perpendicular to the linear bond axis."""
    u_ab = _unit_vector(positions[atom_a - 1] - positions[atom_b - 1])
    u_cb = _unit_vector(positions[atom_c - 1] - positions[atom_b - 1])
    e1, e2 = _orthonormal_perp_basis(u_ab)
    sign_cb = -1.0 if float(np.dot(u_ab, u_cb)) < 0.0 else 1.0
    k_values = []
    for phi_idx in range(n_phi):
        phi = 2.0 * np.pi * phi_idx / n_phi
        u_pa = np.cos(phi) * e1 + np.sin(phi) * e2
        u_pc = -sign_cb * u_pa
        val = _angle_force_constant_from_normals(
            atom_a, atom_b, atom_c, bond_length_ab, bond_length_cb,
            eig_cache, u_pa, u_pc, conjugate=conjugate,
        )
        k_values.append(float(np.real(-0.5 * val)) if half_neg_real else val)
    return float(np.mean(k_values)) if half_neg_real else complex(np.mean(k_values))


def _angle_force_constant(
    atom_a: int,
    atom_b: int,
    atom_c: int,
    positions: np.ndarray,
    eig_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
) -> complex:
    bond_length_ab = _bond_length(positions, atom_a, atom_b)
    bond_length_cb = _bond_length(positions, atom_c, atom_b)
    u_ab = _unit_vector(positions[atom_a - 1] - positions[atom_b - 1])
    u_cb = _unit_vector(positions[atom_c - 1] - positions[atom_b - 1])
    diff_norm = abs(float(np.linalg.norm(u_cb - u_ab)))
    if diff_norm < 0.01 or (1.99 < diff_norm < 2.01):
        return _angle_force_constant_linear(atom_a, atom_b, atom_c, positions, bond_length_ab, bond_length_cb, eig_cache)
    try:
        u_n = _unit_normal(u_cb, u_ab)
        u_pa = _unit_vector(np.cross(u_n, u_ab))
        u_pc = _unit_vector(np.cross(u_cb, u_n))
    except ValueError:
        return _angle_force_constant_linear(atom_a, atom_b, atom_c, positions, bond_length_ab, bond_length_cb, eig_cache)
    return _angle_force_constant_from_normals(
        atom_a, atom_b, atom_c, bond_length_ab, bond_length_cb, eig_cache, u_pa, u_pc,
    )
