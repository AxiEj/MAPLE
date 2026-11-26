"""Immutable domain and evidence types for the registered manifold.

Coordinates use Angstrom, radians, electron-volts, and atomic mass units.
Only this package can issue physical rows, targets, and feasible points.
"""

from dataclasses import dataclass
from typing import Literal
import hashlib
import json

import numpy as np


class ConstraintDomainError(ValueError):
    """Base class for malformed or unsupported manifold input."""


class IssuerValidationError(ConstraintDomainError):
    """An object was not issued by this manifold implementation."""


class TargetMismatchError(ConstraintDomainError):
    """A feasible point belongs to a different target instance."""


class StateIntegrityError(ConstraintDomainError):
    """Immutable point bytes or identity do not match their hashes."""


class StepValidationError(ConstraintDomainError):
    """A reduced step has an invalid shape or nonfinite value."""


def _float64_array(value: object, name: str) -> np.ndarray:
    """Parse real numeric arrays without discarding imaginary components."""
    try:
        if isinstance(value, np.ndarray) and value.dtype.kind in {"f", "i", "u"}:
            return np.asarray(value, dtype=np.float64)
        raw = np.asarray(value, dtype=object)
        if any(isinstance(item, (bool, np.bool_, complex, np.complexfloating))
               for item in raw.flat):
            raise ConstraintDomainError(f"{name} must contain real numeric values")
        return np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, ConstraintDomainError):
            raise
        raise ConstraintDomainError(f"{name} must contain real numeric values") from exc


RowKind = Literal["cartesian", "bond", "angle", "dihedral"]
RowUnit = Literal["angstrom", "degree", "radian"]
RowOrigin = Literal["explicit", "resolved_none", "scan"]


@dataclass(frozen=True)
class RowSpec:
    """Public untrusted row input; admission produces a physical row."""

    kind: RowKind
    indices: tuple[int, ...]
    target: float | None
    unit: RowUnit
    origin: RowOrigin


_ROW_SEAL = object()
_TARGET_SEAL = object()
_POINT_SEAL = object()


class _IssuedImmutable:
    __slots__ = ("_frozen",)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(f"{type(self).__name__} is immutable")
        object.__setattr__(self, name, value)

    def _freeze(self) -> None:
        object.__setattr__(self, "_frozen", True)


class CanonicalRow(_IssuedImmutable):
    __slots__ = ("_kind", "_indices", "_target", "_scale", "_seal")

    def __new__(cls, *args: object, **kwargs: object) -> "CanonicalRow":
        raise IssuerValidationError("CanonicalRow can only be issued by row admission")

    @property
    def kind(self) -> RowKind:
        return self._kind

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    @property
    def target(self) -> float:
        return self._target

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def identity(self) -> tuple[RowKind, tuple[int, ...], str, str]:
        """Use exact physical-value bits, including Cartesian signed zero."""
        return self.kind, self.indices, self.target.hex(), self.scale.hex()


@dataclass(frozen=True)
class ConstraintDefinition:
    rows: tuple[CanonicalRow, ...]
    sha256: str


class TargetInstance(_IssuedImmutable):
    __slots__ = (
        "_definition", "_provenance", "_masses_amu", "_fixed_mask",
        "_fixed_target_bytes", "_seed_sha256", "_job_point_id", "_instance_id",
        "_seal",
    )

    def __new__(cls, *args: object, **kwargs: object) -> "TargetInstance":
        raise IssuerValidationError("TargetInstance can only be issued by build_target_instance")

    @property
    def definition(self) -> ConstraintDefinition:
        return self._definition

    @property
    def provenance(self) -> tuple[tuple[RowOrigin, ...], ...]:
        return self._provenance

    @property
    def masses_amu(self) -> tuple[float, ...]:
        return self._masses_amu

    @property
    def fixed_mask(self) -> tuple[bool, ...]:
        return self._fixed_mask

    @property
    def fixed_target_bytes(self) -> bytes:
        return self._fixed_target_bytes

    @property
    def seed_sha256(self) -> str:
        return self._seed_sha256

    @property
    def job_point_id(self) -> str:
        return self._job_point_id

    @property
    def instance_id(self) -> str:
        return self._instance_id

    @property
    def definition_sha256(self) -> str:
        return self.definition.sha256


class FeasiblePoint(_IssuedImmutable):
    __slots__ = (
        "_target_instance_id", "_positions_bytes", "_shape", "_positions_sha256",
        "_state_id", "_seal",
    )

    def __new__(cls, *args: object, **kwargs: object) -> "FeasiblePoint":
        raise IssuerValidationError("FeasiblePoint can only be issued after manifold validation")

    @property
    def target_instance_id(self) -> str:
        return self._target_instance_id

    @property
    def positions_bytes(self) -> bytes:
        return self._positions_bytes

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def positions_sha256(self) -> str:
        return self._positions_sha256

    @property
    def state_id(self) -> str:
        return self._state_id

    def copy_positions(self) -> np.ndarray:
        return np.frombuffer(self.positions_bytes, dtype="<f8").copy().reshape(self.shape)


@dataclass(frozen=True)
class GeometryEvaluation:
    values: np.ndarray
    residuals: np.ndarray
    jacobian: np.ndarray
    constraint_hessians: np.ndarray

    @property
    def max_abs_residual(self) -> float:
        return float(np.max(np.abs(self.residuals), initial=0.0))


@dataclass(frozen=True)
class SVDEvidence:
    singular_values: tuple[float, ...]
    tau: float
    rank: int
    row_count: int
    condition_number: float | None


class ManifoldNumericalError(ConstraintDomainError):
    """A recoverable numerical gate failed with measured SVD evidence."""

    def __init__(self, reason: str, svd: SVDEvidence):
        super().__init__(reason)
        self.reason = reason
        self.svd = svd


@dataclass(frozen=True)
class GeometryGuardEvidence:
    guard_code: str | None
    position_sha256: str | None
    max_abs_residual: float | None


@dataclass(frozen=True)
class BacktrackingTrialEvidence:
    alpha: float
    merit: float | None
    armijo_bound: float | None
    max_abs_residual: float | None
    guard_code: str | None
    position_sha256: str | None


@dataclass(frozen=True)
class SolveEvidence:
    svd: SVDEvidence | None
    geometry: GeometryGuardEvidence | None
    backtracking_trials: tuple[BacktrackingTrialEvidence, ...]
    newton_iterations: int
    correction_mass_weighted_norm: float | None
    locality_cap: float | None


@dataclass(frozen=True)
class ManifoldReduction:
    mass_inverse_sqrt: np.ndarray
    weighted_jacobian: np.ndarray
    null_basis: np.ndarray
    multipliers: np.ndarray
    lagrangian_hessian: np.ndarray
    reduced_gradient: np.ndarray
    reduced_hessian: np.ndarray
    svd: SVDEvidence
    kkt_relative_residual: float
    tangency_relative_residual: float
    orthonormality_residual: float
    lagrangian_antisymmetry_relative: float
    reduced_antisymmetry_relative: float


@dataclass(frozen=True)
class SolveSuccess:
    point: FeasiblePoint
    evidence: SolveEvidence
    reason: Literal["success", "zero_step"]

    def __post_init__(self) -> None:
        _validate_feasible_point(self.point)

    @property
    def success(self) -> Literal[True]:
        return True

    @property
    def model_forwards(self) -> Literal[0]:
        return 0


@dataclass(frozen=True)
class SolveFailure:
    reason: str
    target_instance: TargetInstance
    rollback_positions_bytes: bytes
    rollback_positions_sha256: str
    rollback_shape: tuple[int, int]
    base_state_id: str | None
    evidence: SolveEvidence

    def __post_init__(self) -> None:
        _validate_target_instance(self.target_instance)

    @property
    def target_instance_id(self) -> str:
        return self.target_instance.instance_id

    @property
    def success(self) -> Literal[False]:
        return False

    @property
    def model_forwards(self) -> Literal[0]:
        return 0

    def copy_rollback_positions(self) -> np.ndarray:
        return np.frombuffer(self.rollback_positions_bytes, dtype="<f8").copy().reshape(
            self.rollback_shape)


SolveResult = SolveSuccess | SolveFailure


@dataclass(frozen=True)
class NoDofOutcome:
    status: Literal["feasible_no_dof", "no_feasible_dof"]
    feasible_dof_count: Literal[0]
    step_count: Literal[0]
    force_gate: Literal["not_applicable_no_feasible_dof"]
    force_metrics: None
    eigenvalues: tuple[()] | None
    eigenvectors: tuple[()] | None
    unconstrained_stationary_certificate: Literal[False]


def no_dof_outcome(task: str) -> NoDofOutcome:
    if task in {"opt", "scan"}:
        return NoDofOutcome("feasible_no_dof", 0, 0,
                            "not_applicable_no_feasible_dof", None, None, None, False)
    if task == "freq":
        return NoDofOutcome("no_feasible_dof", 0, 0,
                            "not_applicable_no_feasible_dof", None, (), (), False)
    raise ConstraintDomainError(f"No-DOF outcome is not defined for task {task!r}")


def _stable_sha(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _issue_canonical_row(kind: RowKind, indices: tuple[int, ...], target: float) -> CanonicalRow:
    row = object.__new__(CanonicalRow)
    object.__setattr__(row, "_kind", kind)
    object.__setattr__(row, "_indices", indices)
    object.__setattr__(row, "_target", target)
    object.__setattr__(row, "_scale", 1.0)
    object.__setattr__(row, "_seal", _ROW_SEAL)
    row._freeze()
    return row


def _validate_canonical_row(row: object) -> CanonicalRow:
    if type(row) is not CanonicalRow or getattr(row, "_seal", None) is not _ROW_SEAL:
        raise IssuerValidationError("canonical row is not issuer-sealed")
    return row


def _issue_target_instance(*, definition: ConstraintDefinition,
                          provenance: tuple[tuple[RowOrigin, ...], ...],
                          masses_amu: tuple[float, ...], fixed_mask: tuple[bool, ...],
                          fixed_target_bytes: bytes, seed_sha256: str,
                          job_point_id: str, instance_id: str) -> TargetInstance:
    target = object.__new__(TargetInstance)
    for name, value in (
        ("_definition", definition), ("_provenance", provenance),
        ("_masses_amu", masses_amu), ("_fixed_mask", fixed_mask),
        ("_fixed_target_bytes", fixed_target_bytes), ("_seed_sha256", seed_sha256),
        ("_job_point_id", job_point_id), ("_instance_id", instance_id),
        ("_seal", _TARGET_SEAL),
    ):
        object.__setattr__(target, name, value)
    target._freeze()
    return target


def _validate_target_instance(target: object) -> TargetInstance:
    if type(target) is not TargetInstance or getattr(target, "_seal", None) is not _TARGET_SEAL:
        raise IssuerValidationError("target instance is not issuer-sealed")
    try:
        rows = tuple(_validate_canonical_row(row) for row in target.definition.rows)
        if len(target.provenance) != len(rows):
            raise StateIntegrityError("target provenance is not aligned with physical rows")
        physical_payload = [dict(kind=row.kind, indices=row.indices,
                                 target=row.target, scale=row.scale) for row in rows]
        if _stable_sha(physical_payload) != target.definition.sha256:
            raise StateIntegrityError("target physical definition hash mismatch")
        masses = np.asarray(target.masses_amu, dtype=np.float64)
        fixed_mask = tuple(target.fixed_mask)
        if (masses.ndim != 1 or masses.size < 1 or np.any(masses <= 0.0)
                or not np.all(np.isfinite(masses)) or len(fixed_mask) != 3 * masses.size):
            raise StateIntegrityError("target masses or fixed mask are invalid")
        if len(target.fixed_target_bytes) != 8 * sum(fixed_mask):
            raise StateIntegrityError("target fixed bytes do not match its mask")
        payload = {
            "definition_sha256": target.definition.sha256,
            "provenance": target.provenance,
            "masses_amu": list(target.masses_amu),
            "fixed_mask": list(fixed_mask),
            "fixed_target_hex": target.fixed_target_bytes.hex(),
            "seed_sha256": target.seed_sha256,
            "job_point_id": target.job_point_id,
        }
        if _stable_sha(payload) != target.instance_id:
            raise StateIntegrityError("target instance identity mismatch")
    except AttributeError as exc:
        raise IssuerValidationError("target instance fields are incomplete") from exc
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, ConstraintDomainError):
            raise
        raise StateIntegrityError("target instance fields are malformed") from exc
    return target


def _point_identity(target_instance_id: str, shape: tuple[int, int], positions_sha: str) -> str:
    return _stable_sha({"target_instance_id": target_instance_id, "shape": shape,
                       "positions_sha256": positions_sha})


def _issue_feasible_point(positions: np.ndarray, target: TargetInstance) -> FeasiblePoint:
    _validate_target_instance(target)
    array = np.asarray(positions, dtype="<f8")
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != 3 or not np.all(np.isfinite(array)):
        raise StateIntegrityError("issued feasible positions must be finite [N,3] float64")
    data = np.ascontiguousarray(array, dtype="<f8").tobytes()
    position_sha = hashlib.sha256(data).hexdigest()
    shape = (int(array.shape[0]), 3)
    point = object.__new__(FeasiblePoint)
    for name, value in (
        ("_target_instance_id", target.instance_id), ("_positions_bytes", data),
        ("_shape", shape), ("_positions_sha256", position_sha),
        ("_state_id", _point_identity(target.instance_id, shape, position_sha)),
        ("_seal", _POINT_SEAL),
    ):
        object.__setattr__(point, name, value)
    point._freeze()
    return point


def _validate_feasible_point(point: object) -> FeasiblePoint:
    if type(point) is not FeasiblePoint or getattr(point, "_seal", None) is not _POINT_SEAL:
        raise IssuerValidationError("feasible point is not issuer-sealed")
    try:
        shape = point.shape
        data = point.positions_bytes
    except AttributeError as exc:
        raise IssuerValidationError("feasible point fields are incomplete") from exc
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int for size in shape)
            or shape[0] < 1 or shape[1] != 3
            or type(data) is not bytes or len(data) != 8 * shape[0] * 3):
        raise StateIntegrityError("feasible point byte length or shape is invalid")
    actual_sha = hashlib.sha256(point.positions_bytes).hexdigest()
    if actual_sha != point.positions_sha256:
        raise StateIntegrityError("feasible point positions hash mismatch")
    if _point_identity(point.target_instance_id, point.shape, actual_sha) != point.state_id:
        raise StateIntegrityError("feasible point state identity mismatch")
    positions = point.copy_positions()
    if not np.all(np.isfinite(positions)):
        raise StateIntegrityError("feasible point positions are nonfinite")
    return point
