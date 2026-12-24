"""Explicitly experimental Route-2 execution surfaces (lazy public barrel).

Importing this package does not load checkpoints, Torch, or native libraries.
Each evaluator remains fail-closed outside its registered capability.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "MACEPolarFrozenDDXEnergyState": "mace_polar_frozen_ddx",
    "MACEPolarFrozenDDXForceEvaluation": "mace_polar_frozen_ddx",
    "MACEPolarFrozenSourceDDXPES": "mace_polar_frozen_ddx",
    "MolecularVirialEvaluation": "mace_polar_frozen_ddx",
    "SmoothSMDWaterCDS": "mace_polar_frozen_ddx",
    "SolventEnergyState": "mace_polar_frozen_ddx",
    "build_smd_mace_polar_frozen_ddx_pes": "mace_polar_frozen_ddx",
    "build_smd_mace_polar_frozen_point_ddx_pes": "mace_polar_frozen_ddx",
    "build_water_mace_polar_frozen_ddx_pes": "mace_polar_frozen_ddx",
    "MACEPolarTorchPES": "mace_polar_torch",
    "build_registered_torch_components": "mace_polar_torch",
    "build_smd_mace_polar_torch_pes": "mace_polar_torch",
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
