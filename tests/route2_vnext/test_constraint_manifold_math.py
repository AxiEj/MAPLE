import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixInternals

from maple.function.dispatcher.constraint_manifold import (
    ConstraintDomainError,
    ManifoldNumericalError,
    SolveFailure,
    SolveSuccess,
    StepValidationError,
    build_target_instance,
    establish_target,
    evaluate_geometry,
    no_dof_outcome,
    reduce_lagrangian,
    retract_tangent,
)


def test_circle_requires_constraint_curvature_not_php():
    result = reduce_lagrangian(
        forces=np.array([-1.0, 0.0]), hessian=np.zeros((2, 2)),
        jacobian=np.array([[-1.0, 0.0]]),
        constraint_hessians=np.array([[[0.0, 0.0], [0.0, 0.5]]]),
        masses_amu=np.ones(2),
    )
    np.testing.assert_allclose(result.multipliers, [1.0])
    np.testing.assert_allclose(result.reduced_hessian, [[0.5]], atol=1e-14)
    assert not np.allclose(result.reduced_hessian, [[0.0]])


@pytest.mark.parametrize("masses,expected", [([1.0, 1.0], 2 / 3), ([1.0, 4.0], 5 / 12)])
def test_stretched_spring_retains_full_tangent_tension_modes(masses, expected):
    separation = np.array([1.5, 0.0, 0.0])
    distance = np.linalg.norm(separation)
    unit = separation / distance
    hpair = np.outer(unit, unit) + (distance - 1.0) / distance * (
        np.eye(3) - np.outer(unit, unit))
    hessian = np.block([[hpair, -hpair], [-hpair, hpair]])
    gradient = np.r_[-0.5 * unit, 0.5 * unit]
    jacobian = np.zeros((2, 6)); jacobian[0, 0] = 1; jacobian[1, 3] = 1
    result = reduce_lagrangian(-gradient, hessian, jacobian,
                               np.zeros((2, 6, 6)), np.asarray(masses))
    assert result.null_basis.shape == (6, 4)
    np.testing.assert_allclose(np.linalg.eigvalsh(result.reduced_hessian),
                               [0.0, 0.0, expected, expected], atol=1e-12)
    assert result.kkt_relative_residual <= 1e-10


def test_nonzero_tangent_kkt_and_lifted_operator_match_direct_oracles():
    forces = np.array([-1.0, -0.25])
    hessian = np.array([[0.4, 0.1], [0.1, 0.7]])
    jacobian = np.array([[-1.0, 0.0]])
    hc = np.array([[[0.0, 0.0], [0.0, 0.5]]])
    result = reduce_lagrangian(forces, hessian, jacobian, hc, np.array([2.0, 2.0]))
    np.testing.assert_allclose(result.multipliers, [1.0], atol=1e-14)
    np.testing.assert_allclose(result.reduced_gradient, [0.25 / np.sqrt(2)], atol=1e-14)
    np.testing.assert_allclose(result.reduced_hessian, [[0.6]], atol=1e-14)

    d = np.eye(2) / np.sqrt(2)
    jw = jacobian @ d
    dg = d @ -forces
    augmented = np.block([[np.eye(2), -jw.T], [jw, np.zeros((1, 1))]])
    direct = np.linalg.solve(augmented, np.r_[dg, 0.0])[-1:]
    np.testing.assert_allclose(result.multipliers, direct, rtol=1e-9, atol=1e-12)
    lifted = result.null_basis @ result.reduced_hessian @ result.null_basis.T
    q, _ = np.linalg.qr(jw.T, mode="complete")
    independent_z = q[:, 1:]
    hl = hessian + result.multipliers[0] * hc[0]
    expected_lifted = independent_z @ (independent_z.T @ d @ hl @ d @ independent_z) @ independent_z.T
    np.testing.assert_allclose(lifted, expected_lifted, rtol=1e-9, atol=1e-12)


def test_rank_tau_condition_and_failure_evidence_are_exact():
    tiny = reduce_lagrangian(np.zeros(3), np.eye(3), np.array([[1e-13, 0, 0]]),
                             np.zeros((1, 3, 3)), np.ones(3))
    assert tiny.svd.rank == 1 and tiny.svd.tau == pytest.approx(1e-25)
    with pytest.raises(ManifoldNumericalError) as rank:
        reduce_lagrangian(np.zeros(2), np.eye(2), np.array([[1.0, 0], [2.0, 0]]),
                          np.zeros((2, 2, 2)), np.ones(2))
    assert rank.value.reason == "constraint_row_rank_loss"
    assert rank.value.svd.row_count == 2 and rank.value.svd.rank == 1
    assert rank.value.svd.condition_number is None
    with pytest.raises(ManifoldNumericalError) as condition:
        reduce_lagrangian(np.zeros(2), np.eye(2), np.diag([1.0, 1e-11]),
                          np.zeros((2, 2, 2)), np.ones(2))
    assert condition.value.reason == "constraint_condition_limit"
    assert condition.value.svd.condition_number == pytest.approx(1e11)


def test_empty_constraint_matrix_retains_complete_cartesian_space():
    result = reduce_lagrangian(np.zeros(3), np.eye(3), np.empty((0, 3)),
                               np.empty((0, 3, 3)), np.ones(3))
    np.testing.assert_array_equal(result.null_basis, np.eye(3))
    assert result.svd.row_count == 0 and result.svd.rank == 0


def mixed_atoms():
    return Atoms("H3", positions=[[0, 0, 0], [1.2, 0.2, 0], [2.0, 1.0, 0.3]],
                 masses=[1.0, 2.0, 3.0], constraint=[
                     FixAtoms([0]), FixCartesian(1, mask=(False, False, True)),
                     FixInternals(bonds=[[1.0, [0, 1]]], angles_deg=[[100.0, [0, 1, 2]]]),
                 ])


def test_establishment_issues_immutable_point_and_preserves_original_objects():
    atoms = mixed_atoms()
    original_ids = tuple(map(id, atoms.constraints))
    target = build_target_instance(atoms, "establish")
    result = establish_target(atoms.positions, target)
    assert isinstance(result, SolveSuccess) and result.model_forwards == 0
    positions = result.point.copy_positions()
    assert evaluate_geometry(positions, target).max_abs_residual <= 1e-7
    assert positions.reshape(-1)[np.asarray(target.fixed_mask)].astype("<f8").tobytes() == target.fixed_target_bytes
    assert tuple(map(id, atoms.constraints)) == original_ids
    copied = result.point.copy_positions(); copied[0, 0] += 1
    assert result.point.copy_positions()[0, 0] != copied[0, 0]


def test_zero_step_returns_identical_point_and_rank_failure_rolls_back_exactly():
    atoms = mixed_atoms()
    target = build_target_instance(atoms, "retract")
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    base = established.point
    geometry = evaluate_geometry(base.copy_positions(), target)
    reduction = reduce_lagrangian(np.zeros(9), np.eye(9), geometry.jacobian,
                                  geometry.constraint_hessians, target.masses_amu)
    zero = retract_tangent(base, target, np.zeros(reduction.null_basis.shape[1]))
    assert isinstance(zero, SolveSuccess) and zero.point is base

    impossible = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], constraint=[
        FixAtoms([0, 1]), FixInternals(bonds=[[1.0, [0, 1]]]),
    ])
    impossible_target = build_target_instance(impossible, "dependent")
    failed = establish_target(impossible.positions, impossible_target)
    assert isinstance(failed, SolveFailure)
    assert failed.reason == "constraint_row_rank_loss"
    assert failed.evidence.svd is not None and failed.evidence.svd.row_count == 7
    assert failed.copy_rollback_positions().tobytes() == impossible.positions.astype("<f8").tobytes()


def test_retraction_tangent_identity_and_quadratic_correction_scaling():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], masses=[1, 1],
                  constraint=FixInternals(bonds=[[1.0, [0, 1]]]))
    target = build_target_instance(atoms, "tangent")
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    geometry = evaluate_geometry(atoms.positions, target)
    reduction = reduce_lagrangian(np.zeros(6), np.zeros((6, 6)), geometry.jacobian,
                                  geometry.constraint_hessians, np.ones(2))
    with pytest.raises(StepValidationError, match="finite"):
        retract_tangent(established.point, target,
                        np.full(reduction.null_basis.shape[1], np.nan))
    direction = np.zeros(6); direction[4] = 1.0
    reduced_direction = reduction.null_basis.T @ direction
    small = retract_tangent(established.point, target, 1e-3 * reduced_direction)
    large = retract_tangent(established.point, target, 2e-3 * reduced_direction)
    assert isinstance(small, SolveSuccess)
    assert isinstance(large, SolveSuccess)
    actual = (small.point.copy_positions().reshape(-1) - atoms.positions.reshape(-1)) / 1e-3
    np.testing.assert_allclose(actual, direction, atol=6e-4)
    small_norm = small.evidence.correction_mass_weighted_norm
    large_norm = large.evidence.correction_mass_weighted_norm
    assert small_norm is not None and large_norm is not None
    assert large_norm / small_norm == pytest.approx(4.0, rel=2e-5)


def test_nonfinite_geometry_inputs_fail_closed_and_no_dof_is_not_stationarity():
    atoms = Atoms("H4", positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 1e-12]],
                  constraint=FixInternals(dihedrals_deg=[[0.0, [0, 1, 2, 3]]]))
    target = build_target_instance(atoms, "branch")
    with pytest.raises(ConstraintDomainError):
        evaluate_geometry(np.full((4, 3), np.nan), target)
    opt = no_dof_outcome("opt"); freq = no_dof_outcome("freq")
    assert opt.force_metrics is None and not opt.unconstrained_stationary_certificate
    assert freq.eigenvalues == () and freq.status == "no_feasible_dof"


@pytest.mark.parametrize("field", ["forces", "hessian", "jacobian", "constraint_hessians", "masses_amu"])
def test_round2_malformed_derivative_arrays_raise_typed_domain_error(field):
    inputs: dict[str, object] = dict(
        forces=np.zeros(6), hessian=np.eye(6),
        jacobian=np.array([[1., 0., 0., 0., 0., 0.]]),
        constraint_hessians=np.zeros((1, 6, 6)), masses_amu=np.ones(2),
    )
    inputs[field] = np.array(["not-a-number"])
    with pytest.raises(ConstraintDomainError):
        reduce_lagrangian(**inputs)
