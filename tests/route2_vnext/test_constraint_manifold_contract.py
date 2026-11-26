import copy
import hashlib
import json
import math
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixInternals, Hookean

from maple.function.dispatcher.constraint_manifold import (
    CanonicalRow,
    ConstraintDomainError,
    FeasiblePoint,
    IssuerValidationError,
    RowSpec,
    StateIntegrityError,
    StepValidationError,
    SolveSuccess,
    TargetInstance,
    TargetMismatchError,
    build_target_instance,
    establish_target,
    evaluate_geometry,
    retract_tangent,
)


def water(constraints=()):
    return Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239, 0.927, 0.0]],
        masses=[16.0, 1.0, 2.0], constraint=constraints,
    )


def test_ase_rows_are_frozen_without_mutating_original_objects():
    constraints = [FixAtoms([0]), FixCartesian(1, mask=(False, True, True)),
                   FixInternals(bonds=[[None, [0, 1]]],
                                angles_deg=[[None, [1, 0, 2]]])]
    atoms = water(constraints)
    before = copy.deepcopy(atoms.constraints)
    target = build_target_instance(atoms, "opt-0")
    assert [row.kind for row in target.definition.rows] == [
        "cartesian", "cartesian", "cartesian", "cartesian", "cartesian",
        "bond", "angle",
    ]
    assert all(row.scale == 1.0 for row in target.definition.rows)
    assert target.provenance[-2:] == (("resolved_none",), ("resolved_none",))
    assert target.masses_amu == (16.0, 1.0, 2.0)
    assert target.definition.rows[-2].target == atoms.get_distance(0, 1)
    assert abs(target.definition.rows[-1].target
               - np.deg2rad(atoms.get_angle(1, 0, 2))) <= 1e-10
    assert repr(atoms.constraints) == repr(before)


def test_fixcartesian_keeps_every_index_and_selected_component():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]],
                  constraint=FixCartesian([0, 1], mask=(True, False, True)))
    rows = build_target_instance(atoms, "multi-cart").definition.rows
    assert [row.indices for row in rows] == [(0, 0), (0, 2), (1, 0), (1, 2)]


def test_unknown_subclasses_and_unsupported_ase_domains_fail_closed():
    class UnknownFixAtoms(FixAtoms):
        pass

    with pytest.raises(ConstraintDomainError, match="unsupported"):
        build_target_instance(Atoms("H", positions=[[0, 0, 0]],
                                    constraint=UnknownFixAtoms([0])), "subclass")
    for constraint in (Hookean(0, 1, 1.0, 1.0),
                       FixInternals(bondcombos=[[1.0, [[0, 1, 1.0]]]]),
                       FixInternals(bonds=[[1.0, [0, 1]]], mic=True)):
        with pytest.raises(ConstraintDomainError):
            build_target_instance(water(constraint), "unsupported")


def test_ase_negative_indices_normalize_but_invalid_indices_reject_before_dereference():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], constraint=FixAtoms([-1]))
    assert [row.indices for row in build_target_instance(atoms, "negative").definition.rows] == [
        (1, 0), (1, 1), (1, 2)]
    bad = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], constraint=FixAtoms([-3]))
    with pytest.raises(ConstraintDomainError, match="out of range"):
        build_target_instance(bad, "bad-index")
    bad_internal = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]],
                         constraint=FixInternals(bonds=[[None, [0, 2]]]))
    with pytest.raises(ConstraintDomainError, match="out of range"):
        build_target_instance(bad_internal, "bad-internal-index")
    base = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    for indices in ((2, 0), (-1, 0), (True, 0), (0, 3)):
        with pytest.raises(ConstraintDomainError):
            build_target_instance(base, "bad-added", additional_rows=(
                RowSpec("cartesian", indices, 0.0, "angstrom", "explicit"),))


def test_row_spec_uses_one_admission_path_for_unit_origin_domain_and_no_scale():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    valid = build_target_instance(atoms, "valid", additional_rows=(
        RowSpec("bond", (0, 1), None, "angstrom", "resolved_none"),))
    assert valid.definition.rows[0].target == 1.0
    assert valid.definition.rows[0].scale == 1.0
    invalid = (
        RowSpec("bond", (0, 1), 1.0, "degree", "explicit"),
        RowSpec("bond", (0, 1), None, "angstrom", "explicit"),
        RowSpec("bond", (0, 1), -1.0, "angstrom", "explicit"),
        RowSpec("angle", (0, 1), 90.0, "degree", "explicit"),
    )
    for spec in invalid:
        with pytest.raises(ConstraintDomainError):
            build_target_instance(atoms, "invalid", additional_rows=(spec,))
    with pytest.raises(TypeError):
        RowSpec(*(cast(Any, ("bond", (0, 1), 1.0, "angstrom", "explicit", 2.0))))


def test_duplicate_permutations_and_provenance_multiplicity_have_separate_identities():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    explicit = RowSpec("bond", (0, 1), 1.0, "angstrom", "explicit")
    reverse_scan = RowSpec("bond", (1, 0), 1.0, "angstrom", "scan")
    first = build_target_instance(atoms, "same", additional_rows=(explicit, reverse_scan))
    second = build_target_instance(atoms, "same", additional_rows=(reverse_scan, explicit))
    duplicate = build_target_instance(atoms, "same", additional_rows=(explicit, explicit))
    single = build_target_instance(atoms, "same", additional_rows=(explicit,))
    assert first.definition_sha256 == second.definition_sha256 == duplicate.definition_sha256
    assert first.instance_id == second.instance_id
    assert duplicate.definition_sha256 == single.definition_sha256
    assert duplicate.instance_id != single.instance_id
    assert duplicate.provenance == (("explicit", "explicit"),)


def test_periodic_endpoints_coalesce_exactly_without_blurring_neighboring_floats():
    atoms = Atoms("H4", positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 1]])
    def target(value, unit, point):
        return build_target_instance(atoms, point, additional_rows=(
            RowSpec("dihedral", (0, 1, 2, 3), value, unit, "scan"),))

    minus_pi = target(-np.pi, "radian", "same")
    plus_pi = target(np.pi, "radian", "same")
    minus_180 = target(-180.0, "degree", "same")
    plus_180 = target(180.0, "degree", "same")
    assert len({minus_pi.definition_sha256, plus_pi.definition_sha256,
                minus_180.definition_sha256, plus_180.definition_sha256}) == 1
    assert minus_pi.definition.rows[0].target == -np.pi
    just_inside = target(np.nextafter(-np.pi, 0.0), "radian", "same")
    tiny_negative = target(np.nextafter(0.0, -1.0), "radian", "same")
    tiny_positive = target(np.nextafter(0.0, 1.0), "radian", "same")
    just_below_pi = target(np.nextafter(np.pi, 0.0), "radian", "same")
    positive_zero = target(0.0, "radian", "same")
    assert just_inside.definition_sha256 != minus_pi.definition_sha256
    assert tiny_negative.definition_sha256 != positive_zero.definition_sha256
    assert tiny_positive.definition_sha256 != positive_zero.definition_sha256
    assert just_below_pi.definition_sha256 != minus_pi.definition_sha256
    assert tiny_negative.definition.rows[0].target < 0.0
    assert tiny_positive.definition.rows[0].target > 0.0
    assert not bool(np.signbit(positive_zero.definition.rows[0].target))


def test_none_target_freezes_once_and_a_b_a_instances_remain_distinct():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]],
                  constraint=FixInternals(bonds=[[None, [0, 1]]]))
    frozen = build_target_instance(atoms, "frozen")
    atoms.positions[1, 0] = 1.5
    assert frozen.definition.rows[0].target == 1.0
    base = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    a = RowSpec("bond", (0, 1), 1.0, "angstrom", "scan")
    b = RowSpec("bond", (0, 1), 1.2, "angstrom", "scan")
    a1 = build_target_instance(base, "scan-0", additional_rows=(a,))
    middle = build_target_instance(base, "scan-1", additional_rows=(b,))
    a2 = build_target_instance(base, "scan-2", additional_rows=(a,))
    assert a1.definition_sha256 == a2.definition_sha256 != middle.definition_sha256
    assert len({a1.instance_id, middle.instance_id, a2.instance_id}) == 3


def test_issued_types_reject_ordinary_construction_and_unsealed_forgery():
    for issued_type in (CanonicalRow, TargetInstance, FeasiblePoint):
        with pytest.raises(IssuerValidationError):
            issued_type()
    forged_target = object.__new__(TargetInstance)
    with pytest.raises(IssuerValidationError):
        evaluate_geometry(np.zeros((1, 3)), forged_target)
    forged_point = object.__new__(FeasiblePoint)
    atoms = Atoms("H", positions=[[0, 0, 0]], constraint=FixAtoms([0]))
    target = build_target_instance(atoms, "target")
    with pytest.raises(IssuerValidationError):
        retract_tangent(forged_point, target, np.empty(0))


def test_point_integrity_target_identity_and_zero_step_validation_precede_return():
    atoms = Atoms("H", positions=[[0, 0, 0]], constraint=FixAtoms([0]))
    a1 = build_target_instance(atoms, "a1")
    a2 = build_target_instance(atoms, "a2")
    established = establish_target(atoms.positions, a1)
    assert isinstance(established, SolveSuccess)
    point = established.point
    zero = retract_tangent(point, a1, np.empty(0))
    assert isinstance(zero, SolveSuccess) and zero.point is point
    with pytest.raises(TargetMismatchError):
        retract_tangent(point, a2, np.empty(0))
    with pytest.raises(IssuerValidationError):
        retract_tangent(cast(Any, atoms.positions), a1, np.empty(0))
    with pytest.raises(StepValidationError):
        retract_tangent(point, a1, np.zeros(1))
    corrupted = establish_target(atoms.positions, a1)
    assert isinstance(corrupted, SolveSuccess)
    object.__setattr__(corrupted.point, "_positions_bytes", b"x" * len(point.positions_bytes))
    with pytest.raises(StateIntegrityError, match="hash mismatch"):
        retract_tangent(corrupted.point, a1, np.empty(0))

    malformed_shape = establish_target(atoms.positions, a1)
    assert isinstance(malformed_shape, SolveSuccess)
    object.__setattr__(malformed_shape.point, "_shape", (2, 3))
    with pytest.raises(StateIntegrityError, match="byte length or shape"):
        retract_tangent(malformed_shape.point, a1, np.empty(0))

    drift = np.frombuffer(point.positions_bytes, dtype="<f8").copy()
    drift[0] += 5e-8
    drift_bytes = drift.astype("<f8").tobytes()
    drift_sha = hashlib.sha256(drift_bytes).hexdigest()
    state_payload = json.dumps({"positions_sha256": drift_sha, "shape": point.shape,
                                "target_instance_id": point.target_instance_id},
                               sort_keys=True, separators=(",", ":")).encode()
    object.__setattr__(point, "_positions_bytes", drift_bytes)
    object.__setattr__(point, "_positions_sha256", drift_sha)
    object.__setattr__(point, "_state_id", hashlib.sha256(state_payload).hexdigest())
    with pytest.raises(StateIntegrityError, match="fixed Cartesian"):
        retract_tangent(point, a1, np.empty(0))


@pytest.mark.parametrize("kind", ["angle", "dihedral"])
@pytest.mark.parametrize("source", ["ase", "row_degree", "row_radian"])
def test_round2_none_targets_freeze_canonical_radians_once(kind, source):
    from maple.function.dispatcher.constraint_manifold.geometry import coordinate_value

    positions = ([[1., 0., 0.], [0., 0., 0.], [.5, np.sqrt(3.) / 2., 0.]]
                 if kind == "angle" else
                 [[0., .1, 0.], [1.1, 0., .2], [1.7, 1., -.1], [2.3, 1.2, 1.]])
    atoms = Atoms("H" * len(positions), positions=positions)
    indices = tuple(range(len(positions)))
    expected = coordinate_value(kind, indices, atoms.positions)
    if source == "ase":
        constraint = (FixInternals(angles_deg=[[None, indices]]) if kind == "angle"
                      else FixInternals(dihedrals_deg=[[None, indices]]))
        atoms.set_constraint(constraint)
        target = build_target_instance(atoms, "none-ase")
    else:
        unit = "degree" if source == "row_degree" else "radian"
        target = build_target_instance(atoms, "none-row", additional_rows=(
            RowSpec(kind, indices, None, unit, "resolved_none"),))
    assert target.definition.rows[0].target == expected
    assert evaluate_geometry(atoms.positions, target).max_abs_residual <= 1e-10
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    assert established.evidence.newton_iterations == 0
    assert established.point.copy_positions().tobytes() == atoms.positions.tobytes()
    frozen_value = target.definition.rows[0].target
    atoms.positions[-1, 1] += 0.1
    assert target.definition.rows[0].target == frozen_value


def test_round2_resolved_provenance_with_numeric_degrees_still_converts_once():
    atoms = Atoms("H3", positions=[[1., 0., 0.], [0., 0., 0.], [0., 1., 0.]])
    target = build_target_instance(atoms, "already-resolved", additional_rows=(
        RowSpec("angle", (0, 1, 2), 90., "degree", "resolved_none"),))
    assert target.definition.rows[0].target == math.pi / 2


def _round2_dihedral_target(value, unit):
    atoms = Atoms("H4", positions=[[0., 1., 0.], [0., 0., 0.],
                                  [1., 0., 0.], [1., .5, np.sqrt(3.) / 2.]])
    target = build_target_instance(atoms, "periodic-neighbor", additional_rows=(
        RowSpec("dihedral", (0, 1, 2, 3), value, unit, "explicit"),))
    return target.definition.rows[0].target


@pytest.mark.parametrize("value,expected", [
    (math.pi, -math.pi), (-math.pi, -math.pi),
    (math.nextafter(math.pi, -math.inf), math.nextafter(math.pi, -math.inf)),
    (math.nextafter(math.pi, math.inf), math.nextafter(-math.pi, math.inf)),
    (math.nextafter(-math.pi, -math.inf), math.nextafter(math.pi, -math.inf)),
    (math.nextafter(-math.pi, math.inf), math.nextafter(-math.pi, math.inf)),
    (2 * math.pi, 0.), (-2 * math.pi, 0.),
    (math.nextafter(2 * math.pi, -math.inf), -math.ulp(2 * math.pi)),
    (math.nextafter(2 * math.pi, math.inf), math.ulp(2 * math.pi)),
    (math.nextafter(-2 * math.pi, -math.inf), -math.ulp(2 * math.pi)),
    (math.nextafter(-2 * math.pi, math.inf), math.ulp(2 * math.pi)),
    (math.nextafter(0., -math.inf), math.nextafter(0., -math.inf)),
    (math.nextafter(0., math.inf), math.nextafter(0., math.inf)),
    (-0., 0.),
])
def test_round2_radian_normalization_preserves_representable_neighbors(value, expected):
    actual = _round2_dihedral_target(value, "radian")
    assert actual == expected
    assert -math.pi <= actual < math.pi
    if expected == 0.:
        assert math.copysign(1., actual) == 1.


@pytest.mark.parametrize("value,canonical_degrees", [
    (180., -180.), (-180., -180.), (540., -180.),
    (math.nextafter(180., -math.inf), math.nextafter(180., -math.inf)),
    (math.nextafter(180., math.inf), math.nextafter(-180., math.inf)),
    (math.nextafter(-180., -math.inf), math.nextafter(180., -math.inf)),
    (360., 0.), (-360., 0.),
    (math.nextafter(360., -math.inf), -math.ulp(360.)),
    (math.nextafter(360., math.inf), math.ulp(360.)),
    (math.nextafter(-360., -math.inf), -math.ulp(360.)),
    (math.nextafter(-360., math.inf), math.ulp(360.)),
])
def test_round2_degree_normalization_precedes_radian_conversion(value, canonical_degrees):
    actual = _round2_dihedral_target(value, "degree")
    assert actual == math.radians(canonical_degrees)
    if canonical_degrees == 0.:
        assert math.copysign(1., actual) == 1.


@pytest.mark.parametrize("constraint_type", [FixAtoms, FixCartesian])
@pytest.mark.parametrize("bad_index", [True, 0.75, np.nan])
def test_round2_ase_indices_are_validated_before_integer_coercion(constraint_type, bad_index):
    constraint = constraint_type([0])
    constraint.index = np.asarray([bad_index])
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], constraint=constraint)
    with pytest.raises(ConstraintDomainError):
        build_target_instance(atoms, "bad-stored-ase-index")


@pytest.mark.parametrize("targets", [(0., -0.), (-0., 0.)])
def test_round2_cartesian_duplicate_zero_sign_conflicts_in_both_orders(targets):
    atoms = Atoms("H", positions=[[1., 0., 0.]])
    rows = tuple(RowSpec("cartesian", (0, 0), value, "angstrom", "explicit")
                 for value in targets)
    with pytest.raises(ConstraintDomainError, match="conflicting"):
        build_target_instance(atoms, "signed-zero", additional_rows=rows)


@pytest.mark.parametrize("bad_shape", [(), (2,), (2, 2), ("2", 3), (True, 3), None])
def test_round2_corrupted_point_shape_raises_typed_integrity_error(bad_shape):
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], constraint=FixAtoms([0]))
    target = build_target_instance(atoms, "corrupt-shape")
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    point = established.point
    object.__setattr__(point, "_shape", bad_shape)
    with pytest.raises(StateIntegrityError):
        retract_tangent(point, target, np.zeros(3))


@pytest.mark.parametrize("bad_mask", [np.array([1, 0, 1]), np.array([np.nan, 0., 1.]),
                                       np.array([True, False])])
def test_round2_ase_mask_is_not_silently_coerced_or_shortened(bad_mask):
    constraint = FixCartesian([0])
    constraint.mask = bad_mask
    atoms = Atoms("H", positions=[[0., 0., 0.]], constraint=constraint)
    with pytest.raises(ConstraintDomainError):
        build_target_instance(atoms, "malformed-stored-mask")


@pytest.mark.parametrize("constraint_type", [FixAtoms, FixCartesian])
def test_round2_ase_index_layout_must_be_one_dimensional(constraint_type):
    constraint = constraint_type([0])
    constraint.index = np.array([[0], [1]])
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], constraint=constraint)
    with pytest.raises(ConstraintDomainError):
        build_target_instance(atoms, "malformed-stored-indices")


def test_round2_complex_reduced_step_is_not_silently_cast_to_real():
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], constraint=FixAtoms([0]))
    target = build_target_instance(atoms, "complex-step")
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    with pytest.raises(StepValidationError):
        retract_tangent(established.point, target, np.array([0.1 + 0.2j, 0., 0.]))


def test_round2_corrupted_target_mass_raises_typed_integrity_error():
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], constraint=FixAtoms([0]))
    target = build_target_instance(atoms, "bad-issued-mass")
    object.__setattr__(target, "_masses_amu", ("not-a-number", "not-a-number"))
    with pytest.raises(StateIntegrityError):
        evaluate_geometry(atoms.positions, target)


@pytest.mark.parametrize("api", ["geometry", "reduction", "step"])
@pytest.mark.parametrize("container", ["nested", "object_array"])
def test_round2_mixed_boolean_values_are_rejected_before_dtype_promotion(api, container):
    from maple.function.dispatcher.constraint_manifold import reduce_lagrangian

    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], constraint=FixAtoms([0]))
    target = build_target_instance(atoms, "mixed-bool")
    established = establish_target(atoms.positions, target)
    assert isinstance(established, SolveSuccess)
    raw = ([[True, 0., 0.], [1., 0., 0.]] if api == "geometry"
           else [True, 0., 0., 0., 0., 0.] if api == "reduction"
           else [True, 0., 0.])
    value = np.asarray(raw, dtype=object) if container == "object_array" else raw
    error = StepValidationError if api == "step" else ConstraintDomainError
    with pytest.raises(error):
        if api == "geometry":
            evaluate_geometry(value, target)
        elif api == "reduction":
            reduce_lagrangian(value, np.eye(6), np.array([[1., 0., 0., 0., 0., 0.]]),
                              np.zeros((1, 6, 6)), np.ones(2))
        else:
            retract_tangent(established.point, target, value)
