"""Public Route-2 solute-model capability contracts (lazy public barrel)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ElectronicSourceState": "base",
    "ModelDomain": "base",
    "ModelProvenance": "base",
    "VacuumState": "base",
    "array_sha256": "base",
    "atom_count": "base",
    "model_input_sha256": "base",
    "model_charge_and_multiplicity": "base",
    "MACEPolarExactGTOCompatibilityAudit": "mace_polar",
    "MACEPolarLocalFieldModelAdapter": "mace_polar",
    "MACEPolarRadialGTOModelAdapter": "mace_polar",
    "MACEPolarReleaseContract": "mace_polar",
    "MACE_POLAR_1_M_FIXED_BOX40_CONTRACT": "mace_polar",
    "MACE_POLAR_ANALYTIC_GAUSSIAN_MULTIPOLE_RELEASE_CONTRACT": "mace_polar",
    "MACE_POLAR_FIXED_BOX40_MODEL_PROFILE_ID": "mace_polar",
    "MACE_POLAR_FIXED_BOX_RELEASE_CONTRACTS": "mace_polar",
    "OFFICIAL_MACE_POLAR_1_M_CONTRACT": "mace_polar",
    "OFFICIAL_MACE_POLAR_MODEL_PROFILE_ID": "mace_polar",
    "build_official_mace_polar_1_m_adapter": "mace_polar",
    "build_official_mace_polar_1_m_radial_gto_adapter": "mace_polar",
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
