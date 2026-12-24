"""Versioned state equations used by registered Route-2 scalars."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID = (
    "route2-pure-macepolar-zero-field-frozen-source-ddx-v1"
)


@dataclass(frozen=True, slots=True)
class StateEquationDefinition:
    state_equation_id: str
    exact_formula: str
    coordinates: str
    constraints: tuple[str, ...]
    enabled: bool = False

    def __post_init__(self) -> None:
        for name in ("state_equation_id", "exact_formula", "coordinates"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        constraints = tuple(self.constraints)
        if not constraints or any(
            not isinstance(item, str) or not item.strip() for item in constraints
        ):
            raise ValueError("constraints must contain non-empty strings.")
        if len(set(constraints)) != len(constraints):
            raise ValueError("state constraints must be unique.")
        object.__setattr__(self, "constraints", constraints)
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a bool.")



_STATE_ENTRIES = (
    StateEquationDefinition(
        state_equation_id=PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID,
        exact_formula=(
            "c0(R)=M_MACE-POLAR(R,u=0); s_ddX(R)=Solve_ddX[R,c0(R)]; "
            "there is no coupled ML/continuum root"
        ),
        coordinates=(
            "geometry R, deterministic zero-field MACE-POLAR source c0(R), "
            "and the uniquely solved linear ddX response state"
        ),
        constraints=(
            "pure MACE-POLAR provider and no MACE-MDP source",
            "the external MACE-POLAR receiver field is exactly zero",
            "the declared ddX linear response solve is unique and deterministic",
            "the additive solvent term is geometry-only and separately identified",
            "no mutual ML/continuum fixed point or common-functional claim",
        ),
    ),
)

STATE_REGISTRY: Mapping[str, StateEquationDefinition] = MappingProxyType(
    {entry.state_equation_id: entry for entry in _STATE_ENTRIES}
)


def get_state_equation(state_equation_id: str) -> StateEquationDefinition:
    try:
        return STATE_REGISTRY[state_equation_id]
    except KeyError as exc:
        raise KeyError(
            f"Unregistered Route-2 state equation: {state_equation_id!r}."
        ) from exc


__all__ = [
    "PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID",
    "STATE_REGISTRY",
    "StateEquationDefinition",
    "get_state_equation",
]
