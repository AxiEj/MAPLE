"""Lazy public exports for active continuum protocols and ddPCM solvers.

Importing a dependency-light numeric submodule must not execute Torch or
optional continuum adapters. Public names resolve lazily on demand.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ContinuumEnergyFunctional": "functional",
    "MACE_POLAR_POINT_DDX_PROFILE_ID": "mace_polar_point_ddx",
    "MACE_POLAR_POINT_DDX_PROVIDER_ID": "mace_polar_point_ddx",
    "MACE_POLAR_POINT_DDX_SCALAR_ID": "mace_polar_point_ddx",
    "MACEPolarPointDDXState": "mace_polar_point_ddx",
    "MACEPolarPointEmbeddedDDXBackend": "mace_polar_point_ddx",
    "DDX_CAVITY_PROFILE_ID": "radial_gto_ddx",
    "DDX_COSMO_PROFILE_ID": "radial_gto_ddx",
    "DDX_PCM_PROFILE_ID": "radial_gto_ddx",
    "DDX_RADIAL_PROVIDER_ID": "radial_gto_ddx",
    "DDX_SOURCE_COMMIT": "radial_gto_ddx",
    "DDX_WATER_194_CONFIGURATION_CONTRACT_ID": "radial_gto_ddx",
    "RadialGTODDXBackend": "radial_gto_ddx",
    "RadialDDXProblem": "radial_gto_ddx",
    "RadialGTODDXState": "radial_gto_ddx",
    "build_water_radial_gto_ddpcm_194_candidate": "radial_gto_ddx",
    "PreparedSeparatedSourceDDX": "separated_source_ddx",
    "SEPARATED_SOURCE_DDX_CONTRACT_ID": "separated_source_ddx",
    "SEPARATED_SOURCE_DDX_PROVIDER_ID": "separated_source_ddx",
    "SeparatedSourceDDXBackend": "separated_source_ddx",
    "SeparatedSourceDDXState": "separated_source_ddx",
    "embed_atomic_l1_in_first_radial_channel": "separated_source_ddx",
    "extract_atomic_l1_first_radial_cotangent": "separated_source_ddx",
    "TorchDDPCM": "torch_ddpcm",
    "TorchDDPCMState": "torch_ddpcm",
    "matrix_free_ddpcm_energy": "matrix_free_ddpcm",
}

__all__ = tuple(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(f"{__name__}.{_EXPORTS[name]}")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
