"""Route-2 coupling contracts: spaces, pairing, and adjoints."""

from .metrics import (
    ATOMIC_L1_PAIRING,
    AUTHORITATIVE_Q,
    MACE_POLAR_RADIAL_GTO_PAIRING,
    PAIRING_REGISTRY,
    PairingMetric,
    QPairing,
    get_pairing_metric,
)
from .operator import (
    AdjointValidation,
    CouplingOperator,
    validate_adjoint_dot_product,
    validate_coupling_adjoint,
)
from .spaces import (
    ATOMIC_L1_FIELD_DUAL_SPACE,
    ATOMIC_L1_SOURCE_SPACE,
    MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
    MACE_POLAR_RADIAL_GTO_SIGMAS_ANGSTROM,
    MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
    FIELD_DUAL_SPACE_REGISTRY,
    SOURCE_SPACE_REGISTRY,
    AtomicL1FieldDualSpace,
    AtomicL1SourceSpace,
    FieldDualSpace,
    SourceSpace,
    get_field_dual_space,
    get_source_space,
)

__all__ = [
    "ATOMIC_L1_FIELD_DUAL_SPACE",
    "ATOMIC_L1_PAIRING",
    "ATOMIC_L1_SOURCE_SPACE",
    "AUTHORITATIVE_Q",
    "MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE",
    "MACE_POLAR_RADIAL_GTO_PAIRING",
    "MACE_POLAR_RADIAL_GTO_SIGMAS_ANGSTROM",
    "MACE_POLAR_RADIAL_GTO_SOURCE_SPACE",
    "PAIRING_REGISTRY",
    "AdjointValidation",
    "AtomicL1FieldDualSpace",
    "AtomicL1SourceSpace",
    "CouplingOperator",
    "FieldDualSpace",
    "FIELD_DUAL_SPACE_REGISTRY",
    "PairingMetric",
    "QPairing",
    "SourceSpace",
    "SOURCE_SPACE_REGISTRY",
    "get_field_dual_space",
    "get_pairing_metric",
    "get_source_space",
    "validate_adjoint_dot_product",
    "validate_coupling_adjoint",
]
