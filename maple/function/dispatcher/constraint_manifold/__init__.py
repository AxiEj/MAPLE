"""Registered full-feasible constraint-manifold mathematics.

This package performs geometry-only FP64 work.  It does not call a PES model,
change PyTorch's default dtype, or modify attached ASE constraint objects.
"""

from .ase_adapter import build_target_instance
from .domain import (
    BacktrackingTrialEvidence,
    CanonicalRow,
    ConstraintDefinition,
    ConstraintDomainError,
    FeasiblePoint,
    GeometryEvaluation,
    GeometryGuardEvidence,
    IssuerValidationError,
    ManifoldNumericalError,
    ManifoldReduction,
    NoDofOutcome,
    RowSpec,
    SolveEvidence,
    SolveFailure,
    SolveResult,
    SolveSuccess,
    StateIntegrityError,
    StepValidationError,
    SVDEvidence,
    TargetInstance,
    TargetMismatchError,
    no_dof_outcome,
)
from .geometry import evaluate_geometry
from .reduction import reduce_lagrangian
from .retraction import establish_target, retract_tangent

__all__ = [
    "BacktrackingTrialEvidence", "CanonicalRow", "ConstraintDefinition",
    "ConstraintDomainError", "FeasiblePoint", "GeometryEvaluation",
    "GeometryGuardEvidence", "IssuerValidationError", "ManifoldNumericalError",
    "ManifoldReduction", "NoDofOutcome", "RowSpec", "SVDEvidence",
    "SolveEvidence", "SolveFailure", "SolveResult", "SolveSuccess",
    "StateIntegrityError", "StepValidationError", "TargetInstance",
    "TargetMismatchError", "build_target_instance", "establish_target",
    "evaluate_geometry", "no_dof_outcome", "reduce_lagrangian",
    "retract_tangent",
]
