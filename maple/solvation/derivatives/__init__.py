"""Derivative backends for registered solvation scalars."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .scalar_finite_difference import (
        FiniteDifferenceTopologyChangeError,
        FiniteDifferenceTopologyObservationError,
        OBSERVED_COMPONENTS_ONLY_EXPERIMENTAL_V1,
        RICHARDSON_FORCE_COMPONENT_CONTRACT,
        REQUIRE_COMPLETE_TOPOLOGY_OBSERVATION_V1,
        RichardsonScalarForce,
        RichardsonScalarForceComponentEvaluation,
        RichardsonScalarForceEvaluation,
        RichardsonScalarHessian,
        RichardsonScalarHessianEvaluation,
        RichardsonScalarHVPEvaluation,
        ScalarEnergySample,
        ScalarEnergySampler,
        ScalarForceSample,
        ScalarForceSampler,
        TOPOLOGY_OBSERVATION_COVERAGES,
        normalize_topology_observation,
    )

__all__ = [
    "FiniteDifferenceTopologyChangeError",
    "FiniteDifferenceTopologyObservationError",
    "OBSERVED_COMPONENTS_ONLY_EXPERIMENTAL_V1",
    "RICHARDSON_FORCE_COMPONENT_CONTRACT",
    "REQUIRE_COMPLETE_TOPOLOGY_OBSERVATION_V1",
    "RichardsonScalarForce",
    "RichardsonScalarForceComponentEvaluation",
    "RichardsonScalarForceEvaluation",
    "RichardsonScalarHessian",
    "RichardsonScalarHessianEvaluation",
    "RichardsonScalarHVPEvaluation",
    "ScalarEnergySample",
    "ScalarEnergySampler",
    "ScalarForceSample",
    "ScalarForceSampler",
    "TOPOLOGY_OBSERVATION_COVERAGES",
    "normalize_topology_observation",
]


def __getattr__(name: str):
    # Analytic Torch derivatives do not use the frozen-source Richardson backend.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import scalar_finite_difference

    value = getattr(scalar_finite_difference, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
