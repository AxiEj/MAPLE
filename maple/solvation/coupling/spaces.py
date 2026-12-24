"""Canonical source and dual-field spaces for the atomic and radial-GTO representations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType

import numpy as np

from .metrics import (
    ATOMIC_L1_PAIRING,
    MACE_POLAR_RADIAL_GTO_PAIRING,
    PairingMetric,
)


def _nonempty(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be non-empty.")
    return text


def _string_tuple(values: object, *, name: str) -> tuple[str, ...]:
    try:
        result = tuple(_nonempty(value, name=name) for value in values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of strings.") from exc
    if not result:
        raise ValueError(f"{name} must be non-empty.")
    return result


def _atom_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("atom_count must be a positive integer.")
    return value


def _validated(values: object, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} must be finite with shape {shape}; received {array.shape}."
        )
    return np.array(array, copy=True)


@dataclass(frozen=True, slots=True)
class SourceSpace:
    scalar_id: str
    representation: str
    components: tuple[str, ...]
    units: tuple[str, ...]
    charge_component: int = 0
    charge_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "scalar_id", _nonempty(self.scalar_id, name="scalar_id")
        )
        object.__setattr__(
            self,
            "representation",
            _nonempty(self.representation, name="representation"),
        )
        object.__setattr__(
            self, "components", _string_tuple(self.components, name="components")
        )
        object.__setattr__(self, "units", _string_tuple(self.units, name="units"))
        if len(self.components) != len(self.units):
            raise ValueError("source components and units must have equal lengths.")
        if len(set(self.components)) != len(self.components):
            raise ValueError("source component names must be unique.")
        if isinstance(self.charge_component, bool) or not isinstance(
            self.charge_component, int
        ):
            raise TypeError("charge_component must be an integer.")
        if not 0 <= self.charge_component < len(self.components):
            raise ValueError("charge_component is outside the component range.")
        if self.charge_weights is not None:
            try:
                weights = tuple(float(value) for value in self.charge_weights)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "charge_weights must be an iterable of finite numbers or None."
                ) from exc
            if len(weights) != len(self.components):
                raise ValueError(
                    "charge_weights must match the source component count."
                )
            if not np.all(np.isfinite(weights)) or not np.any(np.asarray(weights)):
                raise ValueError(
                    "charge_weights must be finite and contain a nonzero value."
                )
            object.__setattr__(self, "charge_weights", weights)

    @property
    def component_count(self) -> int:
        return len(self.components)

    @property
    def effective_charge_weights(self) -> tuple[float, ...]:
        """Return the authoritative per-component total-charge functional.

        ``None`` retains the original one-hot ``charge_component`` contract and
        therefore preserves all legacy metadata hashes.  Explicit weights are
        used only by source spaces whose physical charge is distributed across
        more than one representation channel.
        """

        if self.charge_weights is not None:
            return self.charge_weights
        return tuple(
            1.0 if index == self.charge_component else 0.0
            for index in range(self.component_count)
        )

    def shape(self, atom_count: int) -> tuple[int, int]:
        return (_atom_count(atom_count), self.component_count)

    expected_shape = shape

    def validate(
        self, values: object, *, atom_count: int, name: str = "source"
    ) -> np.ndarray:
        return _validated(values, shape=self.shape(atom_count), name=name)

    validate_source = validate

    def total_charge(self, values: object, *, atom_count: int) -> float:
        source = self.validate(values, atom_count=atom_count)
        return float(np.sum(source * np.asarray(self.effective_charge_weights)))

    def metadata(self) -> dict[str, object]:
        metadata = {
            "scalar_id": self.scalar_id,
            "representation": self.representation,
            "components": list(self.components),
            "units": list(self.units),
            "charge_component": self.charge_component,
        }
        if self.charge_weights is not None:
            metadata["charge_weights"] = list(self.charge_weights)
        return metadata

    def metadata_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.metadata(), sort_keys=True).encode()
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class FieldDualSpace:
    scalar_id: str
    representation: str
    components: tuple[str, ...]
    units: tuple[str, ...]
    source_space: SourceSpace
    pairing_metric: PairingMetric

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "scalar_id", _nonempty(self.scalar_id, name="scalar_id")
        )
        object.__setattr__(
            self,
            "representation",
            _nonempty(self.representation, name="representation"),
        )
        object.__setattr__(
            self, "components", _string_tuple(self.components, name="components")
        )
        object.__setattr__(self, "units", _string_tuple(self.units, name="units"))
        if not isinstance(self.source_space, SourceSpace):
            raise TypeError("source_space must be a SourceSpace.")
        if not isinstance(self.pairing_metric, PairingMetric):
            raise TypeError("pairing_metric must be a PairingMetric.")
        if len(self.components) != len(self.units):
            raise ValueError("field components and units must have equal lengths.")
        if len(set(self.components)) != len(self.components):
            raise ValueError("field component names must be unique.")
        metric = self.pairing_metric
        if (
            self.source_space.components != metric.source_components
            or self.source_space.units != metric.source_units
        ):
            raise ValueError(
                "source_space is incompatible with pairing_metric source metadata."
            )
        if (
            self.components != metric.field_components
            or self.units != metric.field_units
        ):
            raise ValueError("field metadata is incompatible with pairing_metric.")

    @property
    def gauge(self) -> str:
        return self.pairing_metric.gauge

    @property
    def field_convention(self) -> str:
        return self.pairing_metric.field_convention

    def shape(self, atom_count: int) -> tuple[int, int]:
        return (_atom_count(atom_count), len(self.components))

    expected_shape = shape

    def validate(
        self, values: object, *, atom_count: int, name: str = "field"
    ) -> np.ndarray:
        return _validated(values, shape=self.shape(atom_count), name=name)

    validate_field = validate

    def pair(self, source: object, field: object, *, atom_count: int) -> float:
        source_values = self.source_space.validate(source, atom_count=atom_count)
        field_values = self.validate(field, atom_count=atom_count)
        return self.pairing_metric.pair(source_values, field_values)

    def metadata(self) -> dict[str, object]:
        return {
            "scalar_id": self.scalar_id,
            "representation": self.representation,
            "components": list(self.components),
            "units": list(self.units),
            "source_space": self.source_space.metadata(),
            "gauge": self.gauge,
            "field_convention": self.field_convention,
            "pairing_metric": self.pairing_metric.metadata(),
        }

    def metadata_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.metadata(), sort_keys=True).encode()
        ).hexdigest()


ATOMIC_L1_SOURCE_SPACE = SourceSpace(
    scalar_id="maple.route2.atomic-l1-source-space.v1",
    representation="atom-centred net monopole plus checkpoint-native real-spherical l=1",
    components=ATOMIC_L1_PAIRING.source_components,
    units=ATOMIC_L1_PAIRING.source_units,
)
ATOMIC_L1_FIELD_DUAL_SPACE = FieldDualSpace(
    scalar_id="maple.route2.atomic-l1-field-dual-space.v1",
    representation="atom-centred energy-dual potential and Cartesian potential gradient",
    components=ATOMIC_L1_PAIRING.field_components,
    units=ATOMIC_L1_PAIRING.field_units,
    source_space=ATOMIC_L1_SOURCE_SPACE,
    pairing_metric=ATOMIC_L1_PAIRING,
)
MACE_POLAR_RADIAL_GTO_SIGMAS_ANGSTROM = (1.5, 3.0)
MACE_POLAR_RADIAL_GTO_SOURCE_SPACE = SourceSpace(
    scalar_id="maple.route2.mace-polar-radial-gto-source-space.v1",
    representation=(
        "atom-centred physical unit multipoles in the official MACE-POLAR "
        "sigma=1.5 and 3.0 angstrom radial GTO channels"
    ),
    components=MACE_POLAR_RADIAL_GTO_PAIRING.source_components,
    units=MACE_POLAR_RADIAL_GTO_PAIRING.source_units,
    charge_component=0,
    charge_weights=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)
MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE = FieldDualSpace(
    scalar_id="maple.route2.mace-polar-radial-gto-field-dual-space.v1",
    representation=(
        "physical Gaussian-smoothed potentials and Cartesian gradients for "
        "the official MACE-POLAR sigma=1.5 and 3.0 angstrom receiver channels"
    ),
    components=MACE_POLAR_RADIAL_GTO_PAIRING.field_components,
    units=MACE_POLAR_RADIAL_GTO_PAIRING.field_units,
    source_space=MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
    pairing_metric=MACE_POLAR_RADIAL_GTO_PAIRING,
)


SOURCE_SPACE_REGISTRY = MappingProxyType(
    {
        space.scalar_id: space
        for space in (
            ATOMIC_L1_SOURCE_SPACE,
            MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
        )
    }
)
FIELD_DUAL_SPACE_REGISTRY = MappingProxyType(
    {
        space.scalar_id: space
        for space in (
            ATOMIC_L1_FIELD_DUAL_SPACE,
            MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
        )
    }
)


def get_source_space(space_id: str) -> SourceSpace:
    try:
        return SOURCE_SPACE_REGISTRY[space_id]
    except KeyError as exc:
        raise KeyError(f"Unregistered Route-2 source space: {space_id!r}.") from exc


def get_field_dual_space(space_id: str) -> FieldDualSpace:
    try:
        return FIELD_DUAL_SPACE_REGISTRY[space_id]
    except KeyError as exc:
        raise KeyError(f"Unregistered Route-2 field-dual space: {space_id!r}.") from exc


AtomicL1SourceSpace = SourceSpace
AtomicL1FieldDualSpace = FieldDualSpace

__all__ = [
    "ATOMIC_L1_FIELD_DUAL_SPACE",
    "ATOMIC_L1_SOURCE_SPACE",
    "AtomicL1FieldDualSpace",
    "AtomicL1SourceSpace",
    "FIELD_DUAL_SPACE_REGISTRY",
    "FieldDualSpace",
    "MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE",
    "MACE_POLAR_RADIAL_GTO_SIGMAS_ANGSTROM",
    "MACE_POLAR_RADIAL_GTO_SOURCE_SPACE",
    "SOURCE_SPACE_REGISTRY",
    "SourceSpace",
    "get_field_dual_space",
    "get_source_space",
]
