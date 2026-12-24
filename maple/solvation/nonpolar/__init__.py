"""Non-polar implicit-solvent energy terms (lazy public barrel)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "LegacySMDCDSConfig": "legacy_smd_cds",
    "LegacySMDCDSDiagnostics": "legacy_smd_cds",
    "LegacySMDCDSState": "legacy_smd_cds",
    "TorchLegacySMDCDS": "legacy_smd_cds",
    "SmoothSMDCDSConfig": "smooth_smd_cds",
    "SmoothSMDCDSDiagnostics": "smooth_smd_cds",
    "SmoothSMDCDSState": "smooth_smd_cds",
    "TorchSmoothSMDCDS": "smooth_smd_cds",
    "SmoothSM8CDSConfig": "smooth_sm8_cds",
    "SmoothSM8CDSDiagnostics": "smooth_sm8_cds",
    "SmoothSM8CDSState": "smooth_sm8_cds",
    "TorchSmoothSM8CDS": "smooth_sm8_cds",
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
