"""Cavity surface quadrature and differentiable SASA kernels (lazy barrel)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "LebedevGrid": "lebedev",
    "ordered_lebedev_grid": "lebedev",
    "SmoothSASAConfig": "smooth_sasa",
    "SmoothSASADiagnostics": "smooth_sasa",
    "SmoothSASAResult": "smooth_sasa",
    "smooth_sasa_areas_torch": "smooth_sasa",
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
