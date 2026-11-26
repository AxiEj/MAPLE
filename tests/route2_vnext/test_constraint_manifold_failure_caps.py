import hashlib

import numpy as np
from ase import Atoms
from ase.constraints import FixInternals

import maple.function.dispatcher.constraint_manifold.retraction as retraction_module
from maple.function.dispatcher.constraint_manifold import (
    ConstraintDomainError,
    GeometryEvaluation,
    SolveFailure,
    SolveSuccess,
    RowSpec,
    build_target_instance,
    establish_target,
    retract_tangent,
)


def synthetic_geometry(residual, *, n=6, axis=0):
    jacobian = np.zeros((1, n)); jacobian[0, axis] = 1.0
    return GeometryEvaluation(np.array([residual]), np.array([residual]), jacobian,
                              np.zeros((1, n, n)))


def bond_state(point_id):
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]],
                  constraint=FixInternals(bonds=[[1.0, [0, 1]]]))
    target = build_target_instance(atoms, point_id)
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    return atoms, target, established.point


def assert_exact_rollback(result, expected):
    assert isinstance(result, SolveFailure)
    expected_bytes = np.ascontiguousarray(expected, dtype="<f8").tobytes()
    assert result.rollback_positions_bytes == expected_bytes
    assert result.rollback_positions_sha256 == hashlib.sha256(expected_bytes).hexdigest()


def test_forced_armijo_j20_exhaustion_preserves_every_measured_trial(monkeypatch):
    atoms, target, _ = bond_state("armijo")
    calls = 0

    def no_progress(positions, issued_target):
        nonlocal calls
        calls += 1
        return synthetic_geometry(1.0)

    monkeypatch.setattr(retraction_module, "evaluate_geometry", no_progress)
    result = establish_target(atoms.positions, target)
    assert_exact_rollback(result, atoms.positions)
    assert result.reason == "armijo_backtracking_cap" and calls == 22
    assert len(result.evidence.backtracking_trials) == 21
    assert [trial.alpha for trial in result.evidence.backtracking_trials] == [
        2.0 ** -index for index in range(21)]
    assert all(trial.merit is not None and trial.armijo_bound is not None
               for trial in result.evidence.backtracking_trials)


def test_forced_newton_cycle50_preserves_iteration_and_rollback(monkeypatch):
    atoms, target, _ = bond_state("cycle50")
    calls = 0

    def slow_progress(positions, issued_target):
        nonlocal calls
        exponent = (calls + 1) // 2
        calls += 1
        return synthetic_geometry(0.99 ** exponent)

    monkeypatch.setattr(retraction_module, "evaluate_geometry", slow_progress)
    result = establish_target(atoms.positions, target)
    assert_exact_rollback(result, atoms.positions)
    assert result.reason == "newton_cycle_cap"
    assert result.evidence.newton_iterations == 50
    assert result.evidence.geometry is not None
    assert result.evidence.geometry.max_abs_residual is not None


def test_forced_retraction_locality_failure_records_measurements(monkeypatch):
    atoms, target, point = bond_state("locality")
    base = point.copy_positions()

    def locality_geometry(positions, issued_target):
        flat = np.asarray(positions).reshape(-1)
        if np.array_equal(flat, base.reshape(-1)):
            return synthetic_geometry(0.0)
        if flat[0] > -0.5:
            return synthetic_geometry(1.0)
        return synthetic_geometry(0.0)

    monkeypatch.setattr(retraction_module, "evaluate_geometry", locality_geometry)
    result = retract_tangent(point, target, np.array([0.1, 0, 0, 0, 0]))
    assert_exact_rollback(result, base)
    assert result.reason == "locality_cap_exceeded"
    assert result.base_state_id == point.state_id
    assert result.evidence.correction_mass_weighted_norm is not None
    assert result.evidence.locality_cap == 0.1


def test_forced_branch_guard_is_not_hidden_as_armijo_and_unmeasured_values_are_none(monkeypatch):
    _, target, point = bond_state("branch")
    base = point.copy_positions()

    def branch_geometry(positions, issued_target):
        if np.array_equal(np.asarray(positions), base):
            return synthetic_geometry(0.0)
        raise ConstraintDomainError("dihedral_branch_boundary")

    monkeypatch.setattr(retraction_module, "evaluate_geometry", branch_geometry)
    result = retract_tangent(point, target, np.array([0.1, 0, 0, 0, 0]))
    assert_exact_rollback(result, base)
    assert result.reason == "geometry_guard"
    assert result.evidence.geometry is not None
    assert result.evidence.geometry.guard_code == "dihedral_branch_boundary"
    assert result.evidence.geometry.max_abs_residual is None
    assert result.evidence.correction_mass_weighted_norm is None


def test_forced_condition_failure_preserves_svd_geometry_and_rollback(monkeypatch):
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    target = build_target_instance(atoms, "condition", additional_rows=(
        RowSpec("bond", (0, 1), 1.0, "angstrom", "explicit"),
        RowSpec("cartesian", (0, 1), 0.0, "angstrom", "explicit"),
    ))

    def ill_conditioned(positions, issued_target):
        jacobian = np.zeros((2, 6)); jacobian[0, 0] = 1; jacobian[1, 1] = 1e-11
        return GeometryEvaluation(np.zeros(2), np.zeros(2), jacobian,
                                  np.zeros((2, 6, 6)))

    monkeypatch.setattr(retraction_module, "evaluate_geometry", ill_conditioned)
    result = establish_target(atoms.positions, target)
    assert_exact_rollback(result, atoms.positions)
    assert result.reason == "constraint_condition_limit"
    assert result.evidence.svd is not None
    assert result.evidence.svd.condition_number == 1e11
    assert result.evidence.geometry is not None
    assert result.evidence.geometry.position_sha256 is not None
    assert result.evidence.correction_mass_weighted_norm is None


def test_round2_all_guard_trials_do_not_taint_valid_linearization_evidence(monkeypatch):
    atoms = Atoms("H2", positions=[[0., 0., 0.], [2., 0., 0.]],
                  constraint=FixInternals(bonds=[[1., [0, 1]]]))
    target = build_target_instance(atoms, "all-trial-guards")
    seed = atoms.positions.copy()
    evaluate = retraction_module.evaluate_geometry

    def only_seed_is_valid(positions, issued_target):
        if np.array_equal(positions, seed):
            return evaluate(positions, issued_target)
        raise ConstraintDomainError("forced_dihedral_branch_boundary")

    monkeypatch.setattr(retraction_module, "evaluate_geometry", only_seed_is_valid)
    result = establish_target(seed, target)
    assert_exact_rollback(result, seed)
    assert result.reason == "geometry_guard"
    geometry = result.evidence.geometry
    assert geometry is not None
    assert geometry.guard_code is None
    assert geometry.max_abs_residual == 1.
    seed_sha = hashlib.sha256(np.ascontiguousarray(seed, dtype="<f8").tobytes()).hexdigest()
    assert geometry.position_sha256 == seed_sha
    trials = result.evidence.backtracking_trials
    assert len(trials) == 21
    assert all(trial.guard_code == "forced_dihedral_branch_boundary" for trial in trials)
    assert all(trial.merit is None and trial.max_abs_residual is None for trial in trials)
    assert all(trial.position_sha256 != seed_sha for trial in trials)
