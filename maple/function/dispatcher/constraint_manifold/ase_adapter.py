"""Single admission boundary for ASE extraction and public row specifications."""

import hashlib
import math
from numbers import Integral, Real
from typing import cast

import numpy as np
from ase.constraints import FixAtoms, FixCartesian, FixInternals

from .domain import (
    CanonicalRow,
    ConstraintDefinition,
    ConstraintDomainError,
    RowKind,
    RowOrigin,
    RowSpec,
    RowUnit,
    TargetInstance,
    _issue_canonical_row,
    _issue_target_instance,
    _stable_sha,
    _float64_array,
)
from .geometry import coordinate_value


_KIND_ARITY = {"cartesian": 2, "bond": 2, "angle": 3, "dihedral": 4}
_KIND_ORDER = {"cartesian": 0, "bond": 1, "angle": 2, "dihedral": 3}
_ORIGINS = {"explicit", "resolved_none", "scan"}


def _normalize_periodic(value: float, period: float, half_period: float) -> float:
    # IEEE remainder avoids the rounding introduced by adding a half-period.
    normalized = math.remainder(value, period)
    if normalized >= half_period:
        normalized -= period
    return 0.0 if normalized == 0.0 else normalized


def _canonical_indices(kind: RowKind, indices: tuple[int, ...]) -> tuple[int, ...]:
    if kind == "bond":
        return min(indices, indices[::-1])
    if kind == "angle":
        return min(indices, (indices[2], indices[1], indices[0]))
    if kind == "dihedral":
        return min(indices, indices[::-1])
    return indices


def _validate_indices(spec: RowSpec, atom_count: int, *, normalize_negative: bool) -> tuple[int, ...]:
    if type(spec.kind) is not str or spec.kind not in _KIND_ARITY:
        raise ConstraintDomainError(f"unsupported row kind {spec.kind!r}")
    try:
        raw_indices = tuple(spec.indices)
    except TypeError as exc:
        raise ConstraintDomainError("row indices must be an iterable of integers") from exc
    if len(raw_indices) != _KIND_ARITY[spec.kind]:
        raise ConstraintDomainError(f"invalid {spec.kind} index count")
    indices: list[int] = []
    atom_slots = 1 if spec.kind == "cartesian" else len(raw_indices)
    for offset, raw in enumerate(raw_indices):
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Integral):
            raise ConstraintDomainError("row indices must be integers excluding booleans")
        value = int(raw)
        if offset < atom_slots:
            if normalize_negative and value < 0:
                value += atom_count
            if value < 0 or value >= atom_count:
                raise ConstraintDomainError("constraint atom index is out of range")
        indices.append(value)
    if spec.kind == "cartesian":
        if indices[1] not in (0, 1, 2):
            raise ConstraintDomainError("Cartesian axis must be 0, 1, or 2")
    elif len(set(indices)) != len(indices):
        raise ConstraintDomainError(f"{spec.kind} atom indices must be distinct")
    return _canonical_indices(spec.kind, tuple(indices))


def _admit_row(spec: object, positions: np.ndarray, *, normalize_negative: bool) -> tuple[CanonicalRow, RowOrigin]:
    if type(spec) is not RowSpec:
        raise ConstraintDomainError("additional rows must be exact RowSpec values")
    row_spec = cast(RowSpec, spec)
    indices = _validate_indices(row_spec, positions.shape[0],
                                normalize_negative=normalize_negative)
    if type(row_spec.origin) is not str or row_spec.origin not in _ORIGINS:
        raise ConstraintDomainError(f"unsupported row origin {row_spec.origin!r}")
    expected_units = {"cartesian": {"angstrom"}, "bond": {"angstrom"},
                      "angle": {"degree", "radian"},
                      "dihedral": {"degree", "radian"}}
    if type(row_spec.unit) is not str or row_spec.unit not in expected_units[row_spec.kind]:
        raise ConstraintDomainError(
            f"unit {row_spec.unit!r} is invalid for {row_spec.kind}")
    if row_spec.target is None:
        if row_spec.origin != "resolved_none":
            raise ConstraintDomainError("target=None is permitted only for resolved_none")
        target = coordinate_value(row_spec.kind, indices, positions)
        # The geometry evaluator already returns canonical Angstrom or radians.
        if row_spec.kind == "dihedral":
            target = _normalize_periodic(target, 2.0 * math.pi, math.pi)
    else:
        if isinstance(row_spec.target, (bool, np.bool_)) or not isinstance(row_spec.target, Real):
            raise ConstraintDomainError("row target must be a real finite value")
        target = float(row_spec.target)
        if not math.isfinite(target):
            raise ConstraintDomainError("row target must be finite")
        if row_spec.unit == "degree":
            if row_spec.kind == "dihedral":
                target = _normalize_periodic(target, 360.0, 180.0)
            target = math.radians(target)
        elif row_spec.kind == "dihedral":
            target = _normalize_periodic(target, 2.0 * math.pi, math.pi)
    if not math.isfinite(target):
        raise ConstraintDomainError("resolved row target must be finite")
    if row_spec.kind == "dihedral" and target == 0.0:
        target = 0.0
    if row_spec.kind == "bond" and target <= 0.0:
        raise ConstraintDomainError("bond target must be positive")
    if row_spec.kind == "angle" and not (0.0 < target < math.pi):
        raise ConstraintDomainError("angle target must be strictly between zero and pi")
    return _issue_canonical_row(row_spec.kind, indices, target), row_spec.origin


def _ase_specs(constraint: object) -> tuple[RowSpec, ...]:
    if type(constraint) is FixAtoms:
        indices = np.asarray(constraint.index)
        if indices.ndim != 1:
            raise ConstraintDomainError("ASE stored indices must be one-dimensional")
        return tuple(RowSpec("cartesian", (atom, axis), None, "angstrom", "resolved_none")
                     for atom in indices for axis in range(3))
    if type(constraint) is FixCartesian:
        indices = np.asarray(constraint.index)
        mask = np.asarray(constraint.mask)
        if indices.ndim != 1:
            raise ConstraintDomainError("ASE stored indices must be one-dimensional")
        if mask.shape != (3,) or mask.dtype != np.dtype(bool):
            raise ConstraintDomainError("ASE Cartesian mask must contain three booleans")
        return tuple(RowSpec("cartesian", (atom, axis), None, "angstrom", "resolved_none")
                     for atom in indices
                     for axis, selected in enumerate(mask) if selected)
    if type(constraint) is FixInternals:
        if constraint.mic:
            raise ConstraintDomainError("MIC FixInternals is not supported")
        if constraint.bondcombos:
            raise ConstraintDomainError("FixInternals bondcombo is not supported")
        specs: list[RowSpec] = []
        for kind, entries, unit in (
            ("bond", constraint.bonds, "angstrom"),
            ("angle", constraint.angles, "degree"),
            ("dihedral", constraint.dihedrals, "degree"),
        ):
            for target, indices in entries:
                origin: RowOrigin = "resolved_none" if target is None else "explicit"
                specs.append(RowSpec(cast(RowKind, kind), tuple(indices), target,
                                     cast(RowUnit, unit), origin))
        return tuple(specs)
    raise ConstraintDomainError(f"unsupported ASE constraint {type(constraint).__name__}")


def build_target_instance(atoms, job_point_id: str,
                          additional_rows: tuple[RowSpec, ...] = ()) -> TargetInstance:
    """Validate and freeze all physical rows without modifying ASE objects."""
    if type(job_point_id) is not str:
        raise ConstraintDomainError("job_point_id must be a string")
    positions = _float64_array(atoms.get_positions(), "positions")
    masses = _float64_array(atoms.get_masses(), "masses")
    if positions.shape != (len(atoms), 3) or len(atoms) < 1 or masses.shape != (len(atoms),):
        raise ConstraintDomainError("invalid atom geometry or masses")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ConstraintDomainError("positions and positive masses must be finite")
    if np.any(atoms.get_pbc()):
        raise ConstraintDomainError("PBC is outside the registered manifold domain")

    admitted: list[tuple[CanonicalRow, RowOrigin]] = []
    for constraint in tuple(atoms.constraints):
        try:
            specs = _ase_specs(constraint)
        except ConstraintDomainError:
            raise
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ConstraintDomainError("invalid stored ASE constraint data") from exc
        for spec in specs:
            admitted.append(_admit_row(spec, positions, normalize_negative=True))
    try:
        added = tuple(additional_rows)
    except TypeError as exc:
        raise ConstraintDomainError("additional_rows must be an iterable of RowSpec") from exc
    for spec in added:
        admitted.append(_admit_row(spec, positions, normalize_negative=False))

    grouped: dict[tuple[RowKind, tuple[int, ...], str, str],
                  tuple[CanonicalRow, list[RowOrigin]]] = {}
    by_coordinate: dict[tuple[RowKind, tuple[int, ...]], CanonicalRow] = {}
    for row, origin in admitted:
        coordinate = (row.kind, row.indices)
        previous = by_coordinate.get(coordinate)
        if previous is not None and previous.identity != row.identity:
            raise ConstraintDomainError(f"conflicting duplicate constraint {coordinate}")
        by_coordinate[coordinate] = row
        if row.identity not in grouped:
            grouped[row.identity] = (row, [])
        grouped[row.identity][1].append(origin)
    ordered = sorted(grouped.values(), key=lambda item: (_KIND_ORDER[item[0].kind], item[0].indices,
                                                         item[0].target))
    rows = tuple(item[0] for item in ordered)
    provenance = tuple(tuple(sorted(item[1])) for item in ordered)
    physical_payload = [dict(kind=row.kind, indices=row.indices, target=row.target, scale=1.0)
                        for row in rows]
    definition_sha = _stable_sha(physical_payload)
    definition = ConstraintDefinition(rows, definition_sha)

    fixed_mask = np.zeros(positions.size, dtype=bool)
    fixed_values: list[float] = []
    for row in rows:
        if row.kind == "cartesian":
            flat_index = 3 * row.indices[0] + row.indices[1]
            fixed_mask[flat_index] = True
            fixed_values.append(row.target)
    fixed_bytes = np.asarray(fixed_values, dtype="<f8").tobytes()
    seed_bytes = np.ascontiguousarray(positions, dtype="<f8").tobytes()
    seed_sha = hashlib.sha256(seed_bytes).hexdigest()
    instance_payload = {
        "definition_sha256": definition_sha,
        "provenance": provenance,
        "masses_amu": masses.tolist(),
        "fixed_mask": fixed_mask.tolist(),
        "fixed_target_hex": fixed_bytes.hex(),
        "seed_sha256": seed_sha,
        "job_point_id": job_point_id,
    }
    return _issue_target_instance(
        definition=definition, provenance=provenance,
        masses_amu=tuple(float(mass) for mass in masses),
        fixed_mask=tuple(bool(value) for value in fixed_mask),
        fixed_target_bytes=fixed_bytes, seed_sha256=seed_sha,
        job_point_id=job_point_id, instance_id=_stable_sha(instance_payload),
    )
