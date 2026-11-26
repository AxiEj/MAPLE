import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms, FixInternals

from maple.function.dispatcher.constraint_manifold import (
    ConstraintDomainError,
    SolveSuccess,
    build_target_instance,
    establish_target,
    evaluate_geometry,
    reduce_lagrangian,
)


def central_geometry(target, positions, step=2e-5):
    flat = positions.reshape(-1).copy()
    base = evaluate_geometry(positions, target)
    rows, components = base.jacobian.shape
    jacobian = np.empty((rows, components))
    hessians = np.empty((rows, components, components))
    for axis in range(components):
        plus = flat.copy(); plus[axis] += step
        minus = flat.copy(); minus[axis] -= step
        gp = evaluate_geometry(plus.reshape(positions.shape), target)
        gm = evaluate_geometry(minus.reshape(positions.shape), target)
        jacobian[:, axis] = (gp.residuals - gm.residuals) / (2 * step)
        hessians[:, :, axis] = (gp.jacobian - gm.jacobian) / (2 * step)
    return jacobian, hessians


def geometry_fixtures():
    common = np.array([[0.0, 0.1, 0.0], [1.1, 0.0, 0.2],
                       [1.7, 1.0, -0.1], [2.3, 1.2, 1.0]])
    fixtures = [
        ("bond_1p3A", Atoms("H2", positions=[[0, 0, 0], [1.3, 0, 0]],
                             constraint=FixInternals(bonds=[[1.3, [0, 1]]]))),
        ("angle_60deg", Atoms("H3", positions=[[1, 0, 0], [0, 0, 0],
                                                 [0.5, np.sqrt(3) / 2, 0]],
                              constraint=FixInternals(angles_deg=[[60, [0, 1, 2]]]))),
        ("dihedral_60deg", Atoms("H4", positions=common,
                                  constraint=FixInternals(dihedrals_deg=[[
                                      Atoms("H4", positions=common).get_dihedral(0, 1, 2, 3),
                                      [0, 1, 2, 3]]]))),
    ]
    for angle in (4.0, 178.0):
        theta = np.deg2rad(angle)
        fixtures.append((f"angle_{angle:g}deg_regular", Atoms(
            "H3", positions=[[1, 0, 0], [0, 0, 0],
                              [np.cos(theta), np.sin(theta), 0]],
            constraint=FixInternals(angles_deg=[[angle, [0, 1, 2]]]))))
    return fixtures


@pytest.mark.parametrize("name,atoms", geometry_fixtures())
def test_five_fixture_ad_jacobian_and_hessian_match_independent_fd(name, atoms):
    target = build_target_instance(atoms, name)
    actual = evaluate_geometry(atoms.positions, target)
    fd_j, fd_h = central_geometry(target, atoms.positions)
    np.testing.assert_allclose(actual.jacobian, fd_j, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(actual.constraint_hessians, fd_h, rtol=1e-5, atol=1e-7)


def test_five_fixture_denominators_are_45_j_and_423_hc_components():
    j_count = 0; hc_count = 0
    for name, atoms in geometry_fixtures():
        geometry = evaluate_geometry(atoms.positions, build_target_instance(atoms, name))
        j_count += geometry.jacobian.size
        hc_count += geometry.constraint_hessians.size
    assert (j_count, hc_count) == (45, 423)


def test_geometry_ad_does_not_change_global_torch_default_dtype():
    before = torch.get_default_dtype()
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]],
                  constraint=FixInternals(bonds=[[None, [0, 1]]]))
    evaluate_geometry(atoms.positions, build_target_instance(atoms, "dtype"))
    assert torch.get_default_dtype() is before


def test_dihedral_branch_boundary_is_rejected_not_differentiated():
    positions = [[0.0, 0.1, 0.0], [1.1, 0.0, 0.2],
                 [1.7, 1.0, -0.1], [2.3, 1.2, 1.0]]
    probe = Atoms("H4", positions=positions)
    opposite = probe.get_dihedral(0, 1, 2, 3) + 180.0
    atoms = Atoms("H4", positions=positions,
                  constraint=FixInternals(dihedrals_deg=[[opposite, [0, 1, 2, 3]]]))
    target = build_target_instance(atoms, "branch-boundary")
    with pytest.raises(ConstraintDomainError, match="branch boundary"):
        evaluate_geometry(atoms.positions, target)


def test_off_target_dihedral_is_established_without_model_calls():
    positions = np.array([[0.0, 0.1, 0.0], [1.1, 0.0, 0.2],
                          [1.7, 1.0, -0.1], [2.3, 1.2, 1.0]])
    probe = Atoms("H4", positions=positions)
    atoms = Atoms("H4", positions=positions, constraint=FixInternals(
        dihedrals_deg=[[probe.get_dihedral(0, 1, 2, 3) + 10, [0, 1, 2, 3]]]))
    target = build_target_instance(atoms, "dihedral-establish")
    result = establish_target(atoms.positions, target)
    assert isinstance(result, SolveSuccess) and result.model_forwards == 0
    assert evaluate_geometry(result.point.copy_positions(), target).max_abs_residual <= 1e-7


def test_joint_solver_succeeds_where_sequential_ase_breaks_fixed_atom():
    fixed = FixAtoms([0]); internal = FixInternals(bonds=[[1.0, [0, 1]]])
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.4, 0.3, 0]],
                  constraint=[internal, fixed])
    target = build_target_instance(atoms, "joint")
    result = establish_target(atoms.positions, target)
    assert isinstance(result, SolveSuccess)
    positions = result.point.copy_positions()
    np.testing.assert_array_equal(positions[0], atoms.positions[0])
    assert evaluate_geometry(positions, target).max_abs_residual <= 1e-7
    sequential = Atoms("H2", positions=atoms.positions, constraint=[fixed, internal])
    sequential.set_positions([[0, 0, 0], [1.4, 0.3, 0]])
    assert np.linalg.norm(sequential.positions[0] - atoms.positions[0]) > 0.0


def test_joint_solution_is_invariant_to_original_object_order():
    fixed = FixAtoms([0]); internal = FixInternals(bonds=[[1.0, [0, 1]]])
    positions = [[0, 0, 0], [1.4, 0.3, 0]]
    first = Atoms("H2", positions=positions, constraint=[fixed, internal])
    second = Atoms("H2", positions=positions, constraint=[internal, fixed])
    first_target = build_target_instance(first, "same")
    second_target = build_target_instance(second, "same")
    assert first_target.instance_id == second_target.instance_id
    first_result = establish_target(first.positions, first_target)
    second_result = establish_target(second.positions, second_target)
    assert isinstance(first_result, SolveSuccess)
    assert isinstance(second_result, SolveSuccess)
    np.testing.assert_allclose(first_result.point.copy_positions(),
                               second_result.point.copy_positions(), atol=1e-14)


def test_full_z_lifted_operator_detects_wrong_mass_axis_even_if_spectrum_matches():
    forces = np.array([0.5, 0, 0, -0.5, 0, 0])
    block = np.diag([1.0, 1 / 3, 1 / 3])
    hessian = np.block([[block, -block], [-block, block]])
    jacobian = np.zeros((2, 6)); jacobian[0, 0] = 1; jacobian[1, 3] = 1
    result = reduce_lagrangian(forces, hessian, jacobian, np.zeros((2, 6, 6)),
                               np.array([1.0, 4.0]))
    lifted = result.null_basis @ result.reduced_hessian @ result.null_basis.T
    expected = np.array([[1/3, 0, -1/6, 0], [0, 1/3, 0, -1/6],
                         [-1/6, 0, 1/12, 0], [0, -1/6, 0, 1/12]])
    np.testing.assert_allclose(lifted[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])],
                               expected, atol=1e-14)


@pytest.mark.parametrize("bad", [[["not-a-number", 0, 0]], [[1 + 2j, 0, 0]]])
def test_round2_malformed_geometry_raises_typed_domain_error(bad):
    atoms = Atoms("H", positions=[[0., 0., 0.]], constraint=FixAtoms([0]))
    target = build_target_instance(atoms, "bad-geometry")
    with pytest.raises(ConstraintDomainError):
        evaluate_geometry(bad, target)
