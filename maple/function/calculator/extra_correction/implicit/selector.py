"""Pure provider selection for implicit-solvent public and direct APIs."""

from __future__ import annotations

from typing import Any, Mapping


_LEGACY_OPENMM_MODELS = frozenset({"hct", "obc1", "gbn", "gbn2"})
OPENMM_OPTIONS = frozenset(
    {"platform", "precision", "device_index", "opencl_platform_index"}
)
APBS_GRID_OPTIONS = frozenset(
    {"grid_spacing", "grid_points", "probe_radius", "surface_tension", "pressure"}
)
APBS_OPTIONS = APBS_GRID_OPTIONS | {"executable", "timeout"}
NUMERICAL_FORCE_OPTIONS = frozenset({
    "force_step_angstrom", "force_check_step_angstrom", "curvature_step_angstrom",
    "max_scalar_evaluations", "max_raw_records", "max_audit_bytes",
})
NATIVE_FORCE_PROVIDERS = frozenset({("gb", "torch"), ("gb", "openmm"), ("pb", "ddx")})
ENERGY_ONLY_PROVIDERS = frozenset({("gb", "ambertools"), ("pb", "apbs")})


def resolve_force_mode(
    options: Mapping[str, Any], method: str, provider: str, *, command: bool = False
) -> str | None:
    """Use one force policy while retaining the CLI and Python diagnostics."""
    value = options.get("mode")
    mode = None if value is None else str(value).lower()
    if mode not in {None, "native", "numerical"}:
        raise ValueError("Solvation mode must be native or numerical.")
    numeric = mode == "numerical" or not NUMERICAL_FORCE_OPTIONS.isdisjoint(options)
    family = (method, provider)
    if family in NATIVE_FORCE_PROVIDERS:
        if not numeric:
            return mode
        reason = (
            "supplies native forces and rejects the numerical wrapper and finite-difference solvation options"
            if command else "supplies native forces and rejects numerical-force options"
        )
    elif mode is None and not numeric:
        return None
    elif family not in ENERGY_ONLY_PROVIDERS:
        reason = "does not support numerical-force options"
    elif mode == "native":
        reason = "has no admitted native force"
    else:
        reason = (
            "numerical forces are an internal diagnostic, not a runtime mode; "
            "use an admitted native-force provider for derivative workflows"
        )
    raise ValueError(f"provider={provider} {reason}" + ("." if command else ""))


def resolve_implicit_provider(options: Mapping[str, Any]) -> str:
    """Resolve one provider without importing or probing any backend.

    Explicit selection always wins.  For GB, the public OBC-II default is the
    independent Torch implementation; legacy Amber GB models retain OpenMM.
    Options that only OpenMM can interpret never silently switch providers.
    """

    method = str(options.get("method", "")).strip().lower()
    explicit = options.get("provider")
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError("Solvation provider must be a non-empty string.")
        provider = explicit.strip().lower()
    elif method == "gb":
        model = str(options.get("model", "obc2")).strip().lower()
        provider = "openmm" if model in _LEGACY_OPENMM_MODELS else "torch"
    elif method == "pb":
        provider = "apbs"
    else:
        return ""

    if method == "gb" and provider == "torch":
        conflicts = sorted(OPENMM_OPTIONS.intersection(options))
        if options.get("inner") is not None:
            conflicts.append("inner")
        if str(options.get("nonpolar", "ace")).strip().lower() == "lcpo":
            conflicts.append("nonpolar=lcpo")
        if conflicts:
            raise ValueError(
                "Independent Torch OBC-II does not use OpenMM-only options "
                f"({', '.join(conflicts)}); request provider=openmm explicitly."
            )
    return provider


__all__ = ["resolve_implicit_provider"]
