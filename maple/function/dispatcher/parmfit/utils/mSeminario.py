"""Usage: fit bond and angle parameters with the Modified Seminario method."""

import numpy as np
from ase import Atoms

from .Seminario import (
    HARTREE_TO_KCAL_MOL,
    LINEAR_TOL,
    _angle_force_constant_from_normals as _shared_angle_from_normals,
    _angle_force_constant_linear as _shared_angle_linear,
    _angle_value,
    _bond_length,
    _build_block_eigen_cache as _shared_eig_cache,
    _hessian_block,
    _orthonormal_perp_basis,
    _seminario_sum,
    _unit_normal,
    _unit_vector,
    _validate_and_scale_hessian,
)
from .readparm import Angle, Bond


def apply_mseminario(
    atoms: Atoms,
    hessian_cart: np.ndarray,
    bonds: list[Bond],
    angles: list[Angle],
    vibrational_scaling: float = 1.0,
) -> tuple[list[Bond], list[Angle]]:
    """Fill bond and angle instances using the Modified Seminario method."""
    hessian = _validate_and_scale_hessian(atoms, hessian_cart)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    scaling_sq = float(vibrational_scaling) ** 2
    eig_cache = _shared_eig_cache(hessian, bonds, angles, negate=False, symmetric_angle_pairs=True)
    angle_scalings = _angle_scaling_factors(positions, angles)

    for bond in bonds:
        i, j = bond.atoms
        bond.rEq = _bond_length(positions, i, j)
        k_ij = _bond_force_constant(i, j, positions, eig_cache)
        k_ji = _bond_force_constant(j, i, positions, eig_cache)
        bond.kBond = max(float(np.real((k_ij + k_ji) * 0.5) * scaling_sq), 0.0)

    for angle_index, angle in enumerate(angles):
        i, j, k = angle.atoms
        scale_ij, scale_kj = angle_scalings[angle_index]
        angle.thetaEq = _angle_value(positions, i, j, k)
        theta_ijk = _angle_force_constant(i, j, k, positions, eig_cache, scale_ij, scale_kj)
        theta_kji = _angle_force_constant(k, j, i, positions, eig_cache, scale_kj, scale_ij)
        angle.kTheta = max(float(np.real((theta_ijk + theta_kji) * 0.5) * scaling_sq), 0.0)

    return bonds, angles


def _bond_force_constant(atom_a: int, atom_b: int, positions: np.ndarray, eig_cache) -> complex:
    eigenvalues, eigenvectors = eig_cache[(atom_a, atom_b)]
    u_ab = _unit_vector(positions[atom_b - 1] - positions[atom_a - 1])
    return -0.5 * _seminario_sum(u_ab, eigenvalues, eigenvectors)


def _u_pa(atom_a: int, atom_b: int, atom_c: int, positions: np.ndarray) -> np.ndarray:
    u_ab = _unit_vector(positions[atom_b - 1] - positions[atom_a - 1])
    u_cb = _unit_vector(positions[atom_b - 1] - positions[atom_c - 1])
    return _unit_vector(np.cross(_unit_normal(u_cb, u_ab), u_ab))


def _angle_force_constant(
    atom_a: int,
    atom_b: int,
    atom_c: int,
    positions: np.ndarray,
    eig_cache,
    scaling_1: float,
    scaling_2: float,
) -> float:
    bond_length_ab = _bond_length(positions, atom_a, atom_b)
    bond_length_bc = _bond_length(positions, atom_b, atom_c)
    u_ab = _unit_vector(positions[atom_b - 1] - positions[atom_a - 1])
    u_cb = _unit_vector(positions[atom_b - 1] - positions[atom_c - 1])
    diff_norm = abs(float(np.linalg.norm(u_cb - u_ab)))
    if diff_norm < 0.01 or (1.99 < diff_norm < 2.01):
        return float(_shared_angle_linear(
            atom_a, atom_b, atom_c, positions, bond_length_ab, bond_length_bc,
            eig_cache, conjugate=True, half_neg_real=True,
        ))
    try:
        u_n = _unit_normal(u_cb, u_ab)
        u_pa = _unit_vector(np.cross(u_n, u_ab))
        u_pc = _unit_vector(np.cross(u_cb, u_n))
        val = _shared_angle_from_normals(
            atom_a, atom_b, atom_c, bond_length_ab, bond_length_bc,
            eig_cache, u_pa, u_pc, scaling_1, scaling_2, conjugate=True,
        )
        return float(np.real(-0.5 * val))
    except ValueError:
        return float(_shared_angle_linear(
            atom_a, atom_b, atom_c, positions, bond_length_ab, bond_length_bc,
            eig_cache, conjugate=True, half_neg_real=True,
        ))


def _angle_scaling_factors(positions: np.ndarray, angles: list[Angle]) -> list[tuple[float, float]]:
    central_map: dict[int, list[tuple[int, int, int]]] = {}
    for index, angle in enumerate(angles):
        left, center, right = angle.atoms
        central_map.setdefault(center, []).append((left, right, index))
        central_map.setdefault(center, []).append((right, left, index))

    ordered_scalings: list[list[tuple[int, float]]] = [[] for _ in angles]
    for center, entries in central_map.items():
        entries = sorted(entries, key=lambda item: item[0])
        u_pa_vectors: list[np.ndarray | None] = []
        for left, right, _ in entries:
            try:
                u_pa_vectors.append(_u_pa(left, center, right, positions))
            except ValueError:
                u_pa_vectors.append(None)

        for idx, entry in enumerate(entries):
            left_atom = entry[0]
            if u_pa_vectors[idx] is None:
                ordered_scalings[entry[2]].append((left_atom, 1.0))
                continue
            contributions = [
                abs(np.dot(u_pa_vectors[idx], u_pa_vectors[other])) ** 2
                for other, other_entry in enumerate(entries)
                if other != idx and other_entry[0] == left_atom and u_pa_vectors[other] is not None
            ]
            scaling = 1.0 + float(np.mean(contributions)) if contributions else 1.0
            ordered_scalings[entry[2]].append((left_atom, scaling))

    result: list[tuple[float, float]] = []
    for angle, pairs in zip(angles, ordered_scalings):
        if len(pairs) != 2:
            raise ValueError("Each angle must receive exactly two Modified Seminario scaling factors.")
        by_left_atom = dict(pairs)
        left, _center, right = angle.atoms
        result.append((float(by_left_atom[left]), float(by_left_atom[right])))
    return result
