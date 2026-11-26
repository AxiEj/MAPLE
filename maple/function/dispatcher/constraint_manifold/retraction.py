"""Joint Newton/backtracking solver with issuer-only feasible states."""

import hashlib

import numpy as np

from .domain import (
    BacktrackingTrialEvidence,
    ConstraintDomainError,
    FeasiblePoint,
    GeometryEvaluation,
    GeometryGuardEvidence,
    ManifoldNumericalError,
    SolveEvidence,
    SolveFailure,
    SolveResult,
    SolveSuccess,
    StateIntegrityError,
    StepValidationError,
    SVDEvidence,
    TargetInstance,
    TargetMismatchError,
    _issue_feasible_point,
    _float64_array,
    _validate_feasible_point,
    _validate_target_instance,
)
from .geometry import evaluate_geometry
from .reduction import reduce_lagrangian


def _position_bytes(positions: np.ndarray) -> bytes:
    return np.ascontiguousarray(positions, dtype="<f8").tobytes()


def _position_sha(positions: np.ndarray) -> str:
    return hashlib.sha256(_position_bytes(positions)).hexdigest()


def _validate_positions(positions: object, target: TargetInstance) -> np.ndarray:
    array = _float64_array(positions, "positions")
    expected = (len(target.masses_amu), 3)
    if array.shape != expected or not np.all(np.isfinite(array)):
        raise ConstraintDomainError(f"positions must be finite with shape {expected}")
    return np.array(array, dtype=np.float64, copy=True)


def _fixed_values(target: TargetInstance) -> np.ndarray:
    return np.frombuffer(target.fixed_target_bytes, dtype="<f8")


def _fixed_bytes(positions: np.ndarray, target: TargetInstance) -> bytes:
    mask = np.asarray(target.fixed_mask, dtype=bool)
    return np.ascontiguousarray(positions.reshape(-1)[mask], dtype="<f8").tobytes()


def _require_exact_fixed(positions: np.ndarray, target: TargetInstance) -> None:
    if _fixed_bytes(positions, target) != target.fixed_target_bytes:
        raise StateIntegrityError("fixed Cartesian base bytes do not match the target")


def _copy_fixed(candidate: np.ndarray, target: TargetInstance) -> None:
    mask = np.asarray(target.fixed_mask, dtype=bool)
    candidate.reshape(-1)[mask] = _fixed_values(target)


def _guard_evidence(positions: np.ndarray | None, guard_code: str | None,
                    residual: float | None) -> GeometryGuardEvidence:
    return GeometryGuardEvidence(
        guard_code=guard_code,
        position_sha256=_position_sha(positions) if positions is not None else None,
        max_abs_residual=residual,
    )


def _failure(*, reason: str, target: TargetInstance, rollback: np.ndarray,
             base_state_id: str | None, svd: SVDEvidence | None,
             geometry: GeometryGuardEvidence | None,
             trials: list[BacktrackingTrialEvidence], newton_iterations: int,
             correction_norm: float | None, locality_cap: float | None) -> SolveFailure:
    rollback_bytes = _position_bytes(rollback)
    return SolveFailure(
        reason=reason, target_instance=target,
        rollback_positions_bytes=rollback_bytes,
        rollback_positions_sha256=hashlib.sha256(rollback_bytes).hexdigest(),
        rollback_shape=(int(rollback.shape[0]), 3), base_state_id=base_state_id,
        evidence=SolveEvidence(svd, geometry, tuple(trials), newton_iterations,
                               correction_norm, locality_cap),
    )


def _regularity(geometry: GeometryEvaluation, target: TargetInstance):
    size = 3 * len(target.masses_amu)
    return reduce_lagrangian(
        np.zeros(size), np.zeros((size, size)), geometry.jacobian,
        geometry.constraint_hessians, np.asarray(target.masses_amu),
    )


def _issue_success(*, positions: np.ndarray, target: TargetInstance,
                   geometry: GeometryEvaluation, svd: SVDEvidence,
                   trials: list[BacktrackingTrialEvidence], iterations: int,
                   correction_norm: float, locality_cap: float | None,
                   reason: str = "success") -> SolveSuccess:
    if geometry.max_abs_residual > 1e-7:
        raise StateIntegrityError("cannot issue an infeasible point")
    _require_exact_fixed(positions, target)
    point = _issue_feasible_point(positions, target)
    evidence = SolveEvidence(
        svd=svd,
        geometry=_guard_evidence(positions, None, geometry.max_abs_residual),
        backtracking_trials=tuple(trials), newton_iterations=iterations,
        correction_mass_weighted_norm=correction_norm,
        locality_cap=locality_cap,
    )
    return SolveSuccess(point, evidence, "zero_step" if reason == "zero_step" else "success")


def _solve(seed: np.ndarray, target: TargetInstance, *, locality_cap: float | None,
           rollback: np.ndarray, base_state_id: str | None) -> SolveResult:
    candidate = np.array(seed, dtype=np.float64, copy=True)
    _copy_fixed(candidate, target)
    fixed = np.asarray(target.fixed_mask, dtype=bool)
    free = ~fixed
    masses = np.repeat(np.asarray(target.masses_amu, dtype=np.float64), 3)
    internal_rows = np.array([row.kind != "cartesian" for row in target.definition.rows])
    trials: list[BacktrackingTrialEvidence] = []
    latest_svd: SVDEvidence | None = None
    latest_geometry: GeometryGuardEvidence | None = None

    for cycle in range(51):
        try:
            geometry = evaluate_geometry(candidate, target)
        except ConstraintDomainError as exc:
            latest_geometry = _guard_evidence(candidate, str(exc), None)
            return _failure(reason="geometry_guard", target=target, rollback=rollback,
                            base_state_id=base_state_id, svd=latest_svd,
                            geometry=latest_geometry, trials=trials,
                            newton_iterations=cycle, correction_norm=None,
                            locality_cap=locality_cap)
        latest_geometry = _guard_evidence(candidate, None, geometry.max_abs_residual)
        try:
            full_reduction = _regularity(geometry, target)
        except ManifoldNumericalError as exc:
            return _failure(reason=exc.reason, target=target, rollback=rollback,
                            base_state_id=base_state_id, svd=exc.svd,
                            geometry=latest_geometry, trials=trials,
                            newton_iterations=cycle, correction_norm=None,
                            locality_cap=locality_cap)
        latest_svd = full_reduction.svd
        if geometry.max_abs_residual <= 1e-7:
            correction = candidate.reshape(-1) - seed.reshape(-1)
            correction_norm = float(np.linalg.norm(np.sqrt(masses) * correction))
            if locality_cap is not None and correction_norm > locality_cap:
                return _failure(
                    reason="locality_cap_exceeded", target=target, rollback=rollback,
                    base_state_id=base_state_id, svd=latest_svd, geometry=latest_geometry,
                    trials=trials, newton_iterations=cycle,
                    correction_norm=correction_norm, locality_cap=locality_cap,
                )
            return _issue_success(
                positions=candidate, target=target, geometry=geometry, svd=latest_svd,
                trials=trials, iterations=cycle, correction_norm=correction_norm,
                locality_cap=locality_cap,
            )
        if cycle == 50:
            return _failure(
                reason="newton_cycle_cap", target=target, rollback=rollback,
                base_state_id=base_state_id, svd=latest_svd, geometry=latest_geometry,
                trials=trials, newton_iterations=cycle, correction_norm=None,
                locality_cap=locality_cap,
            )

        c = geometry.residuals[internal_rows]
        j_free = geometry.jacobian[internal_rows][:, free]
        if not c.size:
            return _failure(
                reason="fixed_target_mismatch", target=target, rollback=rollback,
                base_state_id=base_state_id, svd=latest_svd, geometry=latest_geometry,
                trials=trials, newton_iterations=cycle, correction_norm=None,
                locality_cap=locality_cap,
            )
        d_free = 1.0 / np.sqrt(masses[free])
        jfw = j_free * d_free[None, :]
        u, sigma, vt = np.linalg.svd(jfw, full_matrices=False)
        norm_jfw = float(sigma[0]) if sigma.size else 0.0
        tau = max(1e-12, 100.0 * np.finfo(np.float64).eps * max(c.size, free.sum())) * norm_jfw
        rank = int(np.count_nonzero(sigma > tau))
        condition = (float(sigma[0] / sigma[-1])
                     if sigma.size and sigma[-1] > 0.0 else None)
        free_svd = SVDEvidence(tuple(float(value) for value in sigma), tau, rank,
                               int(c.size), condition)
        if rank != c.size:
            return _failure(
                reason="free_row_rank_loss", target=target, rollback=rollback,
                base_state_id=base_state_id, svd=free_svd, geometry=latest_geometry,
                trials=trials, newton_iterations=cycle, correction_norm=None,
                locality_cap=locality_cap,
            )
        if condition is None or condition > 1e10:
            return _failure(
                reason="free_row_condition_limit", target=target, rollback=rollback,
                base_state_id=base_state_id, svd=free_svd, geometry=latest_geometry,
                trials=trials, newton_iterations=cycle, correction_norm=None,
                locality_cap=locality_cap,
            )
        delta_y = -vt.T @ ((u.T @ c) / sigma)
        qa_num = float(np.linalg.norm(jfw @ delta_y + c))
        qa_den = float(np.linalg.norm(jfw, ord=2) * np.linalg.norm(delta_y)
                       + np.linalg.norm(c))
        qa = 0.0 if qa_num == qa_den == 0.0 else qa_num / qa_den
        if qa > 1e-10:
            return _failure(
                reason="newton_solve_qa", target=target, rollback=rollback,
                base_state_id=base_state_id, svd=free_svd, geometry=latest_geometry,
                trials=trials, newton_iterations=cycle, correction_norm=None,
                locality_cap=locality_cap,
            )
        delta = np.zeros(candidate.size, dtype=np.float64)
        delta[free] = d_free * delta_y
        phi = 0.5 * float(c @ c)
        accepted = False
        saw_measured_trial = False
        for backtrack in range(21):
            alpha = 2.0 ** -backtrack
            trial = (candidate.reshape(-1) + alpha * delta).reshape(candidate.shape)
            _copy_fixed(trial, target)
            bound = phi - 1e-4 * alpha * float(c @ c)
            try:
                trial_geometry = evaluate_geometry(trial, target)
            except ConstraintDomainError as exc:
                guard_code = str(exc)
                trials.append(BacktrackingTrialEvidence(
                    alpha, None, bound, None, guard_code, _position_sha(trial)))
                continue
            saw_measured_trial = True
            trial_c = trial_geometry.residuals[internal_rows]
            trial_merit = 0.5 * float(trial_c @ trial_c)
            trials.append(BacktrackingTrialEvidence(
                alpha, trial_merit, bound, trial_geometry.max_abs_residual,
                None, _position_sha(trial)))
            if trial_merit <= bound:
                candidate = trial
                accepted = True
                break
        if not accepted:
            reason = "armijo_backtracking_cap" if saw_measured_trial else "geometry_guard"
            return _failure(
                reason=reason, target=target, rollback=rollback,
                base_state_id=base_state_id, svd=free_svd,
                geometry=_guard_evidence(candidate, None,
                                            geometry.max_abs_residual),
                trials=trials, newton_iterations=cycle,
                correction_norm=None, locality_cap=locality_cap,
            )
    raise AssertionError("unreachable")


def establish_target(seed_positions, target: TargetInstance) -> SolveResult:
    target = _validate_target_instance(target)
    seed = _validate_positions(seed_positions, target)
    return _solve(seed, target, locality_cap=None, rollback=seed, base_state_id=None)


def retract_tangent(base: FeasiblePoint, target: TargetInstance, reduced_step) -> SolveResult:
    target = _validate_target_instance(target)
    base = _validate_feasible_point(base)
    if base.target_instance_id != target.instance_id:
        raise TargetMismatchError("feasible point target instance does not match")
    positions = base.copy_positions()
    if positions.shape != (len(target.masses_amu), 3):
        raise StateIntegrityError("feasible point shape does not match target masses")
    _require_exact_fixed(positions, target)
    geometry = evaluate_geometry(positions, target)
    if geometry.max_abs_residual > 1e-7:
        raise StateIntegrityError("feasible point residual is outside tolerance")
    try:
        reduction = _regularity(geometry, target)
    except ManifoldNumericalError as exc:
        raise StateIntegrityError(f"feasible point regularity failed: {exc.reason}") from exc
    try:
        step = _float64_array(reduced_step, "reduced step")
    except (TypeError, ValueError) as exc:
        raise StepValidationError("reduced step must be numeric") from exc
    if step.ndim != 1 or step.shape[0] != reduction.null_basis.shape[1]:
        raise StepValidationError(
            f"reduced step must have shape ({reduction.null_basis.shape[1]},)")
    if not np.all(np.isfinite(step)):
        raise StepValidationError("reduced step values must be finite")
    if np.all(step == 0.0):
        evidence = SolveEvidence(
            svd=reduction.svd,
            geometry=_guard_evidence(positions, None, geometry.max_abs_residual),
            backtracking_trials=(), newton_iterations=0,
            correction_mass_weighted_norm=0.0, locality_cap=0.0,
        )
        return SolveSuccess(base, evidence, "zero_step")
    tangent = reduction.mass_inverse_sqrt * (reduction.null_basis @ step)
    proposal = (positions.reshape(-1) + tangent).reshape(positions.shape)
    return _solve(
        proposal, target, locality_cap=float(np.linalg.norm(step)),
        rollback=positions, base_state_id=base.state_id,
    )
