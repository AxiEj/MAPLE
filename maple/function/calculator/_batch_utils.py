"""Shared helpers for calculator-native batch evaluation.

The public contract stays in :mod:`calculator_base` / ``BatchResult``.  This
module only holds small mechanics that are useful across backend-specific
``calculate_many`` implementations:

* normalize an energy/forces property request;
* keep the sequential fallback result-driven and cache-safe;
* split atom-wise tensors back into ASE-ordered per-structure arrays.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
from ase.calculators.calculator import all_changes

from ._batch_types import BatchResult


def is_out_of_memory(error) -> bool:
    """True for a CUDA or host allocation failure that a smaller chunk may avoid.

    TorchScript and some backends re-raise CUDA allocation failures as a plain
    ``RuntimeError``; the message is the only portable signal.
    """
    return isinstance(error, MemoryError) or (
        isinstance(error, RuntimeError)
        and any(
            marker in str(error).lower()
            for marker in (
                "cuda out of memory",
                "cuda error: out of memory",
                "defaultcpuallocator: can't allocate memory",
            )
        )
    )


def atoms_has_pbc(atoms) -> bool:
    """Return True when an ASE Atoms object has any periodic axis enabled."""
    if atoms is None:
        return False
    return bool(np.any(getattr(atoms, "pbc", False)))


def atoms_list_has_pbc(atoms_list: Sequence) -> bool:
    """Return True when any structure in a candidate batch is periodic."""
    return any(atoms_has_pbc(at) for at in atoms_list)


def normalize_energy_forces_request(
    properties,
) -> tuple[tuple[str, ...], bool, bool, list[str]]:
    """Return ``(props, want_energy, want_forces, request)``.

    ``calculate_many`` is intentionally limited to energy/forces.  Numerical
    Hessian assembly belongs to ``FDHessianEvaluator``; analytic batched
    Hessians should be an explicit backend override rather than an accidental
    property side effect.
    """
    if properties is None:
        props = ("energy",)
    elif isinstance(properties, str):
        props = (properties,)
    else:
        props = tuple(properties)
    if "hessian" in props:
        raise NotImplementedError(
            "calculate_many does not assemble Hessians; use the calculator's "
            "explicit numerical or analytic single-structure Hessian path."
        )
    unsupported = sorted(set(props).difference(("energy", "forces")))
    if unsupported:
        raise NotImplementedError(
            "calculate_many supports only energy and forces; unsupported "
            f"properties: {unsupported}."
        )

    want_energy = "energy" in props
    want_forces = "forces" in props
    request = [p for p in props if p in ("energy", "forces")]
    return props, want_energy, want_forces, request


def empty_batch_result(want_energy: bool, want_forces: bool) -> BatchResult:
    return BatchResult(
        energies=np.zeros(0, dtype=np.float64) if want_energy else None,
        forces=[] if want_forces else None,
    )


def default_calculate_many(
    calc,
    atoms_list,
    properties=("energy", "forces"),
) -> BatchResult:
    """Run the common return-value contract through single-structure calls."""
    _, want_energy, want_forces, request = normalize_energy_forces_request(properties)
    if not request:
        return BatchResult()

    atoms_list = list(atoms_list)
    if not atoms_list:
        return empty_batch_result(want_energy, want_forces)
    return sequential_calculate_many(
        calc,
        atoms_list,
        request,
        want_energy,
        want_forces,
    )


def sequential_calculate_many(
    calc,
    atoms_list: Sequence,
    request: Sequence[str],
    want_energy: bool,
    want_forces: bool,
) -> BatchResult:
    """Sequential fallback matching ``CalcABC.calculate_many`` semantics."""
    energies: list[float] | None = [] if want_energy else None
    forces_list: list[np.ndarray] | None = [] if want_forces else None
    old_results = dict(getattr(calc, "results", {}) or {})
    old_atoms = getattr(calc, "atoms", None)
    had_solvation_result = hasattr(calc, "solvation_result")
    old_solvation_result = getattr(calc, "solvation_result", None)
    try:
        for at in atoms_list:
            calc.calculate(at, properties=list(request), system_changes=all_changes)
            if want_energy:
                assert energies is not None
                energies.append(float(calc.results["energy"]))
            if want_forces:
                assert forces_list is not None
                forces_list.append(np.asarray(calc.results["forces"], dtype=np.float64))
    finally:
        calc.results = old_results
        calc.atoms = old_atoms
        if had_solvation_result:
            calc.solvation_result = old_solvation_result
        elif hasattr(calc, "solvation_result"):
            del calc.solvation_result

    return BatchResult(
        energies=(
            np.asarray(energies, dtype=np.float64) if energies is not None else None
        ),
        forces=forces_list,
    )


def atom_counts(atoms_list: Sequence) -> list[int]:
    return [len(at) for at in atoms_list]


def split_atomwise_array(values: np.ndarray, counts: Sequence[int]) -> list[np.ndarray]:
    """Split a flat ``(sum(N_i), 3)`` array into per-Atoms force arrays."""
    out = []
    start = 0
    for n_atoms in counts:
        stop = start + int(n_atoms)
        out.append(np.asarray(values[start:stop], dtype=np.float64))
        start = stop
    return out


def grouped_indices_by_numbers(
    atoms_list: Sequence,
) -> Iterable[tuple[tuple[int, ...], list[int]]]:
    """Yield original indices grouped by identical atomic-number sequence."""
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, at in enumerate(atoms_list):
        groups[tuple(int(z) for z in at.get_atomic_numbers())].append(i)
    return groups.items()


def add_solvent_batch(
    calculator,
    correction,
    atoms_list: Sequence,
    energies: np.ndarray | None,
    forces: list[np.ndarray] | None,
    want_energy: bool,
    want_forces: bool,
    *,
    force_error_message: str,
) -> None:
    """Add an attached implicit-solvent correction to batched gas E/F in place."""
    batch_fn = getattr(correction, "evaluate_batch", None)
    if callable(batch_fn):
        results = batch_fn(atoms_list, need_forces=want_forces, calculator=calculator)
    else:
        results = [
            correction.evaluate(atoms, need_forces=want_forces, calculator=calculator)
            for atoms in atoms_list
        ]
    # Check every member before mutating the gas arrays: a short result must
    # never leave a plausible gas-only energy at the end of a solvated batch.
    size = len(atoms_list)
    if not isinstance(results, Sequence) or len(results) != size:
        raise ValueError("Expected one solvent correction per batch member.")
    combined_energies = None
    combined_forces = None
    if want_energy:
        if (energies is None or energies.shape != (size,) or energies.dtype != np.float64
                or not energies.flags.writeable):
            raise ValueError("Expected one writable float64 gas energy per batch member.")
        combined_energies = np.asarray([r.energy_hartree for r in results], dtype=np.float64)
        if combined_energies.shape != (size,):
            raise ValueError("Expected one solvent energy per batch member.")
        with np.errstate(over="ignore", invalid="ignore"):
            combined_energies += energies
        if not np.isfinite(combined_energies).all():
            raise ValueError("Expected one finite solvated energy per batch member.")
    if want_forces:
        if not isinstance(forces, list) or len(forces) != size:
            raise ValueError("Expected one gas force array per batch member.")
        combined_forces = []
        for i, (atoms, result) in enumerate(zip(atoms_list, results)):
            if result.forces_hartree_per_angstrom is None:
                raise NotImplementedError(force_error_message)
            gas = np.asarray(forces[i], dtype=np.float64)
            solvent = np.asarray(result.forces_hartree_per_angstrom, dtype=np.float64)
            if gas.shape != (len(atoms), 3) or solvent.shape != gas.shape:
                raise ValueError(f"Expected (N, 3) gas and solvent forces for member {i}.")
            total = gas + solvent
            if not np.isfinite(total).all():
                raise ValueError(f"Non-finite solvated forces for member {i}.")
            combined_forces.append(total)
    if combined_energies is not None and energies is not None:
        energies[:] = combined_energies
    if combined_forces is not None and forces is not None:
        forces[:] = combined_forces
