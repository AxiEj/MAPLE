# -*- coding: utf-8 -*-
"""Shared utilities for OPT algorithms."""
import os
from contextlib import nullcontext
from pathlib import Path
from typing import List, Optional

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from maple.function.read.filereader.pdb_reader import write_pdb_trajectory
from maple.function.calculator._batch import calculate_batch, _apply_constraints
from maple.function.calculator._inputs import _state


def member_outputs(output, atoms_list, suffixes):
    """Prepare stable member filenames once, using MAPLE's existing backups."""
    from maple.function.dispatcher.md.logger import _backup_file
    base, ext = os.path.splitext(output)
    outputs = [f'{base}_{i + 1:04d}{ext}' for i in range(len(atoms_list))]
    for i, (path, atoms) in enumerate(zip(outputs, atoms_list), start=1):
        stem = os.path.splitext(path)[0]
        structure_ext = '.pdb' if atoms.info.get('pdb_template') else '.xyz'
        filenames = [path] + [stem + suffix if '.' in suffix else stem + suffix + structure_ext
                              for suffix in suffixes]
        for filename in filenames:
            filename = Path(filename)
            if '*' in filename.name:
                for existing in filename.parent.glob(filename.name):
                    _backup_file(existing)
            else:
                _backup_file(filename)
        charge, mult = _state(atoms)
        Path(path).write_text(f'Member {i}\nCharge: {charge:.17g}, '
                              f'Multiplicity: {int(mult)}\n')
    return outputs


def batch_tensors(calc, atoms_list, nmax, device, batch_size=None, hessian=False):
    """Adapt calculator results to the batch optimizers' fixed padded space."""
    import torch
    properties = ['free_energy', 'forces']
    if hessian:
        properties.append('hessian')
    result = calculate_batch(calc, atoms_list, properties, batch_size)
    E = np.asarray(result['free_energy'], dtype=np.float64).copy()
    F = np.zeros((len(atoms_list), nmax))
    H = np.zeros((len(atoms_list), nmax, nmax)) if hessian else None
    for b, atoms in enumerate(atoms_list):
        E[b], forces = _apply_constraints(atoms, float(E[b]), result['forces'][b])
        n = 3 * len(atoms)
        F[b, :n] = forces.reshape(-1)
        if hessian:
            H[b, :n, :n] = result['hessian'][b]
    values = (E, F, H) if hessian else (E, F)
    return tuple(torch.as_tensor(value, dtype=torch.float64, device=device) for value in values)


def batch_results(atoms_list):
    return {'atoms': atoms_list, 'energy': np.empty(len(atoms_list)),
            'forces': [None] * len(atoms_list),
            'iterations': np.zeros(len(atoms_list), dtype=int),
            'converged': np.zeros(len(atoms_list), dtype=bool)}


def store_batch_results(results, indices, atoms_list, E, F, iteration, done):
    energies, forces = to_numpy_f64(E), to_numpy_f64(F)
    done = done.detach().cpu().numpy()
    for b, idx_orig in enumerate(indices.detach().cpu().tolist()):
        results['energy'][idx_orig] = energies[b]
        results['forces'][idx_orig] = forces[b, :3 * len(atoms_list[b])].reshape(-1, 3).copy()
        results['iterations'][idx_orig] = iteration
        results['converged'][idx_orig] = bool(done[b])


def write_xyz(filename, atoms_list: List[Atoms],
              energies: Optional[List[float]] = None,
              mode: str = "w",
              start_index: int = 0,
              forces: Optional[List[np.ndarray]] = None,
              comments: Optional[List[str]] = None) -> None:
    """Write supplied XYZ frames to a path or stream without evaluating them."""
    if atoms_list and atoms_list[0].info.get("pdb_template"):
        write_pdb_trajectory(
            filename,
            atoms_list,
            energies=energies,
            mode=mode,
            start_index=start_index,
        )
        return

    blocks = []
    for i, at in enumerate(atoms_list):
        pos = at.get_positions()
        symbols = at.get_chemical_symbols()
        image_index = start_index + i

        lines = [f"{len(symbols)}\n"]
        comment_parts = [comments[i] if comments is not None else f"Image {image_index}"]
        if energies is not None:
            comment_parts.append(f"Energy = {energies[i]:.10f}")
            comment_parts.append('energy_unit=Hartree')
        charge, mult = _state(at)
        comment_parts.append(f"charge={charge:.17g} mult={int(mult)}")
        if at.cell.rank:
            lattice = ' '.join(f'{value:.12g}' for value in at.cell.array.reshape(-1))
            pbc = ' '.join('T' if flag else 'F' for flag in at.pbc)
            comment_parts.append(f'Lattice="{lattice}" pbc="{pbc}"')
        if forces is not None:
            kind = 'constraint_adjusted' if at.constraints else 'raw'
            comment_parts.append('Properties=species:S:1:pos:R:3:forces:R:3')
            comment_parts.append(f'force_unit=Hartree/Angstrom force_kind={kind}')
        lines.append('  '.join(comment_parts) + '\n')
        for j, (s, (x, y, z)) in enumerate(zip(symbols, pos)):
            line = f"{s:2s} {x: .10f} {y: .10f} {z: .10f}"
            if forces is not None:
                fx, fy, fz = forces[i][j]
                line += f" {fx: .10f} {fy: .10f} {fz: .10f}"
            lines.append(line + '\n')
        blocks.append("".join(lines))

    with (nullcontext(filename) if hasattr(filename, 'write') else open(filename, mode)) as f:
        f.writelines(blocks)
        f.flush()


def to_numpy_f64(x):
    """Convert input to float64 numpy array or float."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    try:
        import torch
        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy()
            return arr.astype(np.float64, copy=False)
    except Exception:
        pass
    if np.isscalar(x):
        return float(x)
    return np.asarray(x, dtype=np.float64)


def vec1d(x, n_expected: Optional[int] = None) -> np.ndarray:
    """Convert to float64 1D vector and optionally check length."""
    v = to_numpy_f64(x).reshape(-1)
    if n_expected is not None and v.size != n_expected:
        raise ValueError(f"Expected size {n_expected}, got {v.size}")
    return v


# Smallest curvature with a meaningful sign, Hartree/Angstrom^2/amu: 10 cm^-1, as
# (10/2720.2)^2. Single-precision Hessians have noise of a few cm^-1 in soft modes.
CURVATURE_TOL = 1.35e-5
# Eigenvalue given to rigid motion: far above every vibration (H-H is about 3).
RIGID_SHIFT = 1e3


def curvature_is_known(atoms) -> bool:
    """False with a fixed bond, angle or dihedral.

    The curvature along such a curved constraint contains the second derivative of the
    constraint, which the Hessian of the energy does not have; its signs say nothing.
    """
    return all(isinstance(c, FixAtoms) for c in atoms.constraints)


def rotation_is_free(atoms) -> bool:
    """The energy does not depend on the orientation: no periodic cell, no external field."""
    return not (atoms.pbc.any() or 'external_field' in atoms.info or 'external_field' in atoms.arrays)


def rigid_motion_basis(g_mw, H_mw, atoms) -> np.ndarray:
    """Orthonormal mass-weighted basis (3N, k) of the motions that are not vibrations.

    Free molecule: three translations and the three (linear: two) rotations.
    Periodic cell or external field: a rotation counts only if it costs no energy, as for
    a molecule far from its images. Then the forces turn along: H (w x r) = w x g, here
    within 30 cm^-1 (force noise of 1e-5 Hartree/Angstrom gives 10 cm^-1).
    Fixed atoms: their own coordinates and the rigid motions that leave them in place
    (one fixed atom: three rotations about it, two: one about their axis).
    Linear: moment of inertia about the axis below 0.01 amu*Angstrom^2, about one
    hydrogen 0.1 Angstrom off the axis. Turning about the axis is then a bend.
    """
    n = len(atoms)
    fixed = sorted({i for c in atoms.constraints if isinstance(c, FixAtoms) for i in c.get_indices()})
    masses = to_numpy_f64(atoms.get_masses())
    root = np.sqrt(np.where(masses > 0.0, masses, 1.0))[:, None]
    x = atoms.get_positions() - atoms.get_center_of_mass()
    motions = np.array([np.tile(axis, (n, 1)) for axis in np.eye(3)]
                       + [np.cross(axis, x) for axis in np.eye(3)])
    turns = np.vstack((np.zeros((3, 3)), np.eye(3)))
    if fixed:
        _, sv, combinations = np.linalg.svd(motions[:, fixed].reshape(6, -1).T)
        combinations = combinations[int(np.sum(sv > 1e-6)):]
        motions, turns = np.tensordot(combinations, motions, 1), combinations @ turns
    motions = root * motions
    if not rotation_is_free(atoms):
        g = g_mw.reshape(n, 3)
        cost = [np.delete((H_mw @ motion.ravel()).reshape(n, 3) - np.cross(turn, g), fixed, axis=0)
                for motion, turn in zip(motions, turns)]
        motions = motions[[np.linalg.norm(c) <= 10 * CURVATURE_TOL * np.linalg.norm(motion)
                           for c, motion in zip(cost, motions)]]
    U, sv, _ = np.linalg.svd(motions.reshape(len(motions), 3 * n).T, full_matrices=False)
    fixed_coordinates = np.eye(3 * n)[:, [3 * i + k for i in fixed for k in range(3)]]
    # sv: square roots of the total mass and of the moments of inertia
    return np.hstack((fixed_coordinates, U[:, sv > 0.1]))


def remove_rigid_motion(g_mw, H_mw, atoms):
    """
    Take translation and rotation out of a mass-weighted gradient and Hessian.

    The energy does not change on rotation, but where the gradient is not zero the
    Hessian has a curvature of either sign along it. Left in, a rotation can pass
    for the reaction mode. Rigid motion gets the eigenvalue RIGID_SHIFT instead.
    """
    Q = rigid_motion_basis(g_mw, H_mw, atoms)
    HQ = H_mw @ Q
    H_mw = H_mw - HQ @ Q.T - Q @ HQ.T + Q @ (Q.T @ HQ + RIGID_SHIFT * np.eye(Q.shape[1])) @ Q.T
    return g_mw - Q @ (Q.T @ g_mw), 0.5 * (H_mw + H_mw.T)


def fill_radius(s_eig, w, radius2):
    """
    Complete a step that is too short for the trust radius (eigenbasis of the Hessian).

    Without a gradient along the lowest mode (a symmetric structure) no shift
    mu < min(w) reaches the radius. The rest then goes along that mode itself.
    """
    missing = radius2 - float(np.dot(s_eig, s_eig))
    if missing > 1e-6 * radius2:
        k = int(np.argmin(w))
        s_eig[k] = np.copysign(np.sqrt(missing + s_eig[k] ** 2), s_eig[k])
    return s_eig


def compute_metrics(atoms, step_cart, forces) -> None:
    """Set max_dp, rms_dp, max_f, rms_f on atoms from step and force arrays."""
    atoms.max_dp = np.abs(step_cart).max()
    atoms.rms_dp = np.sqrt((step_cart ** 2).sum() / step_cart.size)
    atoms.max_f = np.abs(forces).max()
    atoms.rms_f = np.sqrt((forces ** 2).sum() / forces.size)


def is_converged(atoms) -> bool:
    """Test geometry-optimization convergence against atoms.*_th thresholds."""
    return (
        atoms.max_f <= atoms.f_max_th
        and atoms.rms_f <= atoms.f_rms_th
        and atoms.max_dp <= atoms.dp_max_th
        and atoms.rms_dp <= atoms.dp_rms_th
    )
