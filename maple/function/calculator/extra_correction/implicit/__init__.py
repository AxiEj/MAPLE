"""Evidence-gated Route-2 SMD continuum providers (lazy public barrel)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ImplicitSolvationCorrection": "correction",
    "DDPCMSMDImplicitSolvation": "ddpcm_smd",
    "PyDDXSMDImplicitSolvation": "ddpcm_smd",
    "FixedTopologyASWIGAqueousSMDImplicitSolvation": "fc_aswig_smd",
    "ATOMIC_L1_SOURCE_SPACE": "route2_electronic_model",
    "COMMON_VARIATIONAL_ELECTRONIC_FUNCTIONAL": "route2_electronic_model",
    "FIELD_CONDITIONED_OPERATIONAL_ENERGY": "route2_electronic_model",
    "AtomicL1CalculatorAdapter": "route2_electronic_model",
    "AtomicL1SourceSpace": "route2_electronic_model",
    "Route2ElectronicModel": "route2_electronic_model",
    "Route2ElectronicModelCapabilities": "route2_electronic_model",
    "Route2ElectronicModelDescriptor": "route2_electronic_model",
    "Route2ElectronicState": "route2_electronic_model",
    "resolve_route2_electronic_model": "route2_electronic_model",
    "validate_route2_electronic_model_capabilities": "route2_electronic_model",
    "LocalReactionField": "route2_field_state",
    "Route2EnergyLedger": "result",
    "SinglePointDerivativeEvidence": "result",
    "SolvationResult": "result",
    "SMDImplicitSolvation": "smd",
    "smd_water_cds": "smd_cds",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(f"{__name__}.{_EXPORTS[name]}")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
