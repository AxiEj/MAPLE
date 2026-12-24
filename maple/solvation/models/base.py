"""Dependency-light capability contracts for Route-2 solute models.

Array values are copied into read-only NumPy buffers at state boundaries
so that a converged state remains auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from collections.abc import Mapping

import numpy as np

from maple.solvation.coupling.state_equation import geometry_sha256

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _text(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _sha256(value: object, *, name: str) -> str:
    digest = _text(value, name=name).lower()
    if not _SHA256.fullmatch(digest):
        raise ValueError(
            f"{name} must contain exactly 64 lowercase hexadecimal digits."
        )
    return digest


def _readonly_array(value: object, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} must be finite with shape {shape}; received {array.shape}."
        )
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def array_sha256(value: object, *, name: str) -> str:
    """Hash a finite numeric array including shape and canonical float64 values."""

    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty finite numeric array.")
    payload = {
        "kind": "route2-model-array-v1",
        "shape": list(array.shape),
        "values": array.tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _python_float(value: object, *, name: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{name} must be a Python float.")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


_FIELD_DIGESTS = ("input_field_sha256", "source_space_sha256", "field_space_sha256")


def _validate_state_identity(
    state: VacuumState | ElectronicSourceState,
    field_digests: tuple[str, ...] = (),
) -> None:
    object.__setattr__(state, "provider_id", _text(state.provider_id, name="provider_id"))
    for name in ("provenance_sha256", "model_input_sha256", *field_digests):
        object.__setattr__(state, name, _sha256(getattr(state, name), name=name))
    count = state.atom_count
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("atom_count must be a positive integer.")


def _validate_state_forces(
    state: VacuumState | ElectronicSourceState, *,
    request_name: str, forces_name: str,
) -> None:
    if type(getattr(state, request_name)) is not bool:
        raise TypeError(f"{request_name} must be a bool.")
    forces = getattr(state, forces_name)
    if forces is not None:
        object.__setattr__(
            state,
            forces_name,
            _readonly_array(
                forces,
                shape=(state.atom_count, 3),
                name=forces_name,
            ),
        )


def atom_count(atoms: object) -> int:
    """Return the atom count without importing ASE or another optional runtime."""

    try:
        count = len(atoms)  # type: ignore[arg-type]
    except (TypeError, AttributeError) as exc:
        raise TypeError("atoms must be a sized geometry object.") from exc
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("atoms must contain at least one atom.")
    return count


def _integer_alias(
    info: Mapping[object, object], keys: tuple[str, ...], *, default: int, name: str
) -> int:
    values: list[int] = []
    for key in keys:
        if key not in info:
            continue
        raw = info[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise TypeError(f"atoms.info[{key!r}] for {name} must be an integer.")
        values.append(int(raw))
    if not values:
        return default
    if len(set(values)) != 1:
        raise ValueError(f"conflicting atoms.info aliases for {name}: {keys}.")
    return values[0]


def _spin_quantum_number(info: Mapping[object, object]) -> float | None:
    """Read MAPLE's historical ``spin=S`` metadata without guessing units."""

    if "spin" not in info:
        return None
    raw = info["spin"]
    if isinstance(raw, bool) or not isinstance(
        raw, (int, float, np.integer, np.floating)
    ):
        raise TypeError("atoms.info['spin'] for spin quantum number must be numeric.")
    value = float(raw)
    if not np.isfinite(value) or value < 0.0 or not (2.0 * value).is_integer():
        raise ValueError(
            "atoms.info['spin'] must be a non-negative integer or half-integer S."
        )
    return value


def _model_charge_and_multiplicity(atoms: object) -> tuple[int, int]:
    raw_info = getattr(atoms, "info", {})
    if raw_info is None:
        raw_info = {}
    if not isinstance(raw_info, Mapping):
        raise TypeError("atoms.info must be a mapping when present.")
    charge = _integer_alias(
        raw_info, ("charge", "total_charge"), default=0, name="total charge"
    )
    declared_multiplicity = _integer_alias(
        raw_info, ("mult", "multiplicity"), default=1, name="spin multiplicity"
    )
    spin = _spin_quantum_number(raw_info)
    multiplicity = declared_multiplicity if spin is None else int(2.0 * spin + 1.0)
    if spin is not None and any(key in raw_info for key in ("mult", "multiplicity")):
        if multiplicity != declared_multiplicity:
            raise ValueError(
                "conflicting atoms.info multiplicity and spin quantum number: "
                "multiplicity must equal 2*spin+1."
            )
    if multiplicity < 1:
        raise ValueError("spin multiplicity must be positive.")
    return charge, multiplicity


def model_charge_and_multiplicity(atoms: object) -> tuple[int, int]:
    """Return the canonical model charge and spin multiplicity."""

    return _model_charge_and_multiplicity(atoms)


def isolated_electron_count(nuclear_charge: int, atom_count: int, charge: int) -> int:
    """Necessary electron-count checks for an isolated, fixed-nuclei source.

    Lieb's bound N < 2Z + K (Phys. Rev. A 29, 3018, 1984,
    doi:10.1103/PhysRevA.29.3018) rules out extreme negative ionization.
    Passing it does not establish binding or checkpoint accuracy in solvent.
    """
    electrons = nuclear_charge - charge
    if electrons < 0:
        raise ValueError("Route 2 molecular charge implies a negative electron count.")
    if electrons >= 2 * nuclear_charge + atom_count:
        raise ValueError(
            f"Charge {charge} exceeds the isolated molecule's electron limit "
            f"(N={electrons}, require N < 2Z+K={2 * nuclear_charge + atom_count})."
        )
    return electrons


def _atomic_numbers(atoms: object) -> tuple[int, ...]:
    getter = getattr(atoms, "get_atomic_numbers", None)
    if not callable(getter):
        raise TypeError("model atoms must expose callable get_atomic_numbers().")
    raw = np.asarray(getter())
    if (
        raw.ndim != 1
        or raw.size < 1
        or not np.issubdtype(raw.dtype, np.integer)
        or np.any(raw <= 0)
    ):
        raise ValueError(
            "model atomic numbers must be a non-empty positive integer vector."
        )
    return tuple(int(value) for value in raw)


def model_input_sha256(atoms: object) -> str:
    """Hash geometry plus the canonical charge/spin model-input identity.

    ``charge`` and ``total_charge`` are equal-priority aliases. ``mult`` and
    ``multiplicity`` both mean multiplicity ``M``; MAPLE readers historically
    store ``spin`` as the spin quantum number ``S=(M-1)/2``. Present forms must
    satisfy ``M=2S+1``. Missing metadata has explicit neutral-singlet defaults
    ``total_charge=0`` and ``multiplicity=1``.
    """

    charge, multiplicity = _model_charge_and_multiplicity(atoms)
    payload = {
        "kind": "route2-model-input-v1",
        "geometry_sha256": geometry_sha256(atoms),
        "total_charge": charge,
        "spin_multiplicity": multiplicity,
        "alias_policy": (
            "charge=total_charge;mult=multiplicity=M;spin=S=(M-1)/2;"
            "missing=neutral-singlet"
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelDomain:
    """Explicit chemical and numerical domain of one provider artifact."""

    atomic_numbers: tuple[int, ...]
    total_charge_range: tuple[int, int] | None
    spin_multiplicities: tuple[int, ...]

    def __post_init__(self) -> None:
        numbers = tuple(self.atomic_numbers)
        spins = tuple(self.spin_multiplicities)
        charges = (
            None
            if self.total_charge_range is None
            else tuple(self.total_charge_range)
        )
        if not numbers or any(
            isinstance(z, bool) or not isinstance(z, int) or z < 1 for z in numbers
        ):
            raise ValueError("atomic_numbers must contain positive integers.")
        if tuple(sorted(set(numbers))) != numbers:
            raise ValueError("atomic_numbers must be unique and sorted.")
        if charges is not None:
            if len(charges) != 2 or any(
                isinstance(q, bool) or not isinstance(q, int) for q in charges
            ):
                raise ValueError("total_charge_range must contain two integers.")
            if charges[0] > charges[1]:
                raise ValueError(
                    "total_charge_range lower bound must not exceed its upper bound."
                )
        if not spins or any(
            isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in spins
        ):
            raise ValueError("spin_multiplicities must contain positive integers.")
        if tuple(sorted(set(spins))) != spins:
            raise ValueError("spin_multiplicities must be unique and sorted.")
        object.__setattr__(self, "atomic_numbers", numbers)
        object.__setattr__(
            self,
            "total_charge_range",
            None if charges is None else (charges[0], charges[1]),
        )
        object.__setattr__(self, "spin_multiplicities", spins)

    def metadata(self) -> dict[str, object]:
        return {
            "atomic_numbers": list(self.atomic_numbers),
            "total_charge_range": (
                None
                if self.total_charge_range is None
                else list(self.total_charge_range)
            ),
            "spin_multiplicities": list(self.spin_multiplicities),
        }

    def validate_atoms(self, atoms: object) -> tuple[int, int]:
        """Fail closed when one model input lies outside this artifact domain."""

        numbers = _atomic_numbers(atoms)
        unsupported = sorted(set(numbers) - set(self.atomic_numbers))
        if unsupported:
            raise ValueError(f"atomic numbers outside model domain: {unsupported}.")
        charge, multiplicity = _model_charge_and_multiplicity(atoms)
        if self.total_charge_range is not None:
            lower, upper = self.total_charge_range
            if not lower <= charge <= upper:
                raise ValueError(
                    f"total charge {charge} is outside model domain [{lower}, {upper}]."
                )
        else:
            # No fixed charge window for the frozen vacuum source.
            isolated_electron_count(sum(numbers), len(numbers), charge)
        if multiplicity not in self.spin_multiplicities:
            raise ValueError(
                f"spin multiplicity {multiplicity} is outside model domain "
                f"{self.spin_multiplicities}."
            )
        return charge, multiplicity


@dataclass(frozen=True, slots=True)
class ModelProvenance:
    """Mandatory release identity for a vacuum or field-response provider."""

    provider_id: str
    model_profile_id: str
    model_family: str
    checkpoint_sha256: str
    upstream_version: str
    upstream_commit: str
    inference_code_sha256: str
    dtype: str
    device: str
    domain: ModelDomain
    field_convention: str
    coordinate_frame_policy: str
    optimizer_parameter_groups_audited: bool = False
    optimizer_audit_evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "provider_id",
            "model_profile_id",
            "model_family",
            "upstream_version",
            "upstream_commit",
            "dtype",
            "device",
            "field_convention",
            "coordinate_frame_policy",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), name=name))
        object.__setattr__(
            self,
            "checkpoint_sha256",
            _sha256(self.checkpoint_sha256, name="checkpoint_sha256"),
        )
        object.__setattr__(
            self,
            "inference_code_sha256",
            _sha256(self.inference_code_sha256, name="inference_code_sha256"),
        )
        if not isinstance(self.domain, ModelDomain):
            raise TypeError("domain must be a ModelDomain.")
        if type(self.optimizer_parameter_groups_audited) is not bool:
            raise TypeError("optimizer_parameter_groups_audited must be a bool.")
        if self.optimizer_audit_evidence_sha256 is not None:
            object.__setattr__(
                self,
                "optimizer_audit_evidence_sha256",
                _sha256(
                    self.optimizer_audit_evidence_sha256,
                    name="optimizer_audit_evidence_sha256",
                ),
            )
        if self.optimizer_parameter_groups_audited != (
            self.optimizer_audit_evidence_sha256 is not None
        ):
            raise ValueError(
                "optimizer audit status and evidence SHA256 must be declared together."
            )

    def metadata(self) -> dict[str, object]:
        return {
            "provider_id": self.provider_id,
            "model_profile_id": self.model_profile_id,
            "model_family": self.model_family,
            "checkpoint_sha256": self.checkpoint_sha256,
            "upstream_version": self.upstream_version,
            "upstream_commit": self.upstream_commit,
            "inference_code_sha256": self.inference_code_sha256,
            "dtype": self.dtype,
            "device": self.device,
            "domain": self.domain.metadata(),
            "field_convention": self.field_convention,
            "coordinate_frame_policy": self.coordinate_frame_policy,
            "optimizer_parameter_groups_audited": self.optimizer_parameter_groups_audited,
            "optimizer_audit_evidence_sha256": self.optimizer_audit_evidence_sha256,
        }

    @property
    def sha256(self) -> str:
        encoded = json.dumps(
            self.metadata(), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class VacuumState:
    provider_id: str
    provenance_sha256: str
    model_input_sha256: str
    atom_count: int
    energy_eV: float
    need_forces: bool
    forces_eV_per_A: np.ndarray | None = None

    def __post_init__(self) -> None:
        _validate_state_identity(self)
        _python_float(self.energy_eV, name="energy_eV")
        _validate_state_forces(
            self,
            request_name="need_forces",
            forces_name="forces_eV_per_A",
        )


@dataclass(frozen=True, slots=True)
class ElectronicSourceState:
    provider_id: str
    provenance_sha256: str
    model_input_sha256: str
    input_field_sha256: str
    source_space_sha256: str
    field_space_sha256: str
    atom_count: int
    source: np.ndarray
    need_fixed_field_forces: bool
    fixed_field_forces_eV_per_A: np.ndarray | None = None

    def __post_init__(self) -> None:
        _validate_state_identity(self, _FIELD_DIGESTS)
        array = np.asarray(self.source, dtype=float)
        if (
            array.ndim != 2
            or array.shape[0] != self.atom_count
            or not np.all(np.isfinite(array))
        ):
            raise ValueError(
                "source must be a finite (atom_count, component_count) array."
            )
        source = np.array(array, copy=True)
        source.setflags(write=False)
        object.__setattr__(self, "source", source)
        _validate_state_forces(
            self,
            request_name="need_fixed_field_forces",
            forces_name="fixed_field_forces_eV_per_A",
        )


__all__ = [
    "ElectronicSourceState",
    "ModelDomain",
    "ModelProvenance",
    "VacuumState",
    "array_sha256",
    "atom_count",
    "model_input_sha256",
    "model_charge_and_multiplicity",
]
