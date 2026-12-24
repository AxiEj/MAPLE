from __future__ import annotations

from dataclasses import dataclass
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from maple.solvation.coupling import (
    ATOMIC_L1_FIELD_DUAL_SPACE,
    ATOMIC_L1_PAIRING,
    ATOMIC_L1_SOURCE_SPACE,
    MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
    MACE_POLAR_RADIAL_GTO_PAIRING,
    MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
    FieldDualSpace,
    PairingMetric,
    SourceSpace,
    validate_adjoint_dot_product,
)


def test_authoritative_pairing_order_units_and_gauge():
    assert ATOMIC_L1_PAIRING.field_to_source_indices == (0, 2, 3, 1)
    assert ATOMIC_L1_SOURCE_SPACE.components[0] == "net_monopole"
    assert ATOMIC_L1_FIELD_DUAL_SPACE.components == (
        "potential",
        "potential_gradient_x",
        "potential_gradient_y",
        "potential_gradient_z",
    )
    assert ATOMIC_L1_FIELD_DUAL_SPACE.units[0] == "eV/e"
    assert ATOMIC_L1_FIELD_DUAL_SPACE.gauge == "continuum-zero-at-infinity"
    source = np.array([[1.0, 2.0, 3.0, 4.0]])
    field = np.array([[5.0, 7.0, 11.0, 13.0]])
    assert ATOMIC_L1_PAIRING.pair(source, field) == 1 * 5 + 2 * 11 + 3 * 13 + 4 * 7


def test_contract_metadata_is_deeply_immutable_and_constructor_inputs_are_detached():
    components = ["q", "x"]
    units = ["e", "e*angstrom"]
    permutation = [0, 1]
    metric = PairingMetric(
        "test.metric",
        components,
        ["v", "g"],
        units,
        ["eV/e", "eV/(e*angstrom)"],
        permutation,
        "zero",
        "positive",
    )
    source_space = SourceSpace("test.source", "test", components, units)
    components[0] = "mutated"
    units[0] = "mutated"
    permutation[0] = 1
    assert metric.source_components == ("q", "x")
    assert metric.field_to_source_indices == (0, 1)
    assert source_space.components == ("q", "x")
    with pytest.raises(FrozenInstanceError):
        source_space.scalar_id = "mutated"


def test_default_charge_contract_preserves_legacy_metadata_and_explicit_weights_detach():
    assert "charge_weights" not in ATOMIC_L1_SOURCE_SPACE.metadata()
    assert ATOMIC_L1_SOURCE_SPACE.effective_charge_weights == (1.0, 0.0, 0.0, 0.0)
    weights = [1.0, 1.0, 0.0]
    space = SourceSpace(
        "test.weighted-charge",
        "two charge channels",
        ("q0", "q1", "p"),
        ("e", "e", "e*angstrom"),
        charge_weights=weights,
    )
    weights[0] = 9.0
    assert space.charge_weights == (1.0, 1.0, 0.0)
    assert space.metadata()["charge_weights"] == [1.0, 1.0, 0.0]
    source = np.array([[0.2, 0.3, 7.0], [-0.1, 0.6, -3.0]])
    assert space.total_charge(source, atom_count=2) == pytest.approx(1.0)


def test_pairing_dual_transforms_accept_batched_blocks():
    rng = np.random.default_rng(4)
    source = rng.normal(size=(2, 3, 4))
    field = rng.normal(size=(2, 3, 4))
    q_field = ATOMIC_L1_PAIRING.field_to_source_dual(field)
    qt_source = ATOMIC_L1_PAIRING.source_to_field_dual(source)
    assert q_field.shape == field.shape
    assert qt_source.shape == source.shape
    assert np.vdot(source, q_field) == pytest.approx(np.vdot(qt_source, field))
    with pytest.raises(ValueError):
        ATOMIC_L1_PAIRING.field_to_source_dual(np.full((2, 4), np.inf))


def test_space_and_metric_metadata_validation_fails_closed():
    with pytest.raises(ValueError, match="equal lengths"):
        SourceSpace("test", "test", ("q", "x"), ("e",))
    with pytest.raises(ValueError, match="outside"):
        SourceSpace("test", "test", ("q",), ("e",), charge_component=1)
    with pytest.raises(ValueError, match="permutation"):
        PairingMetric(
            "test",
            ("q", "x"),
            ("v", "g"),
            ("e", "ea"),
            ("ev/e", "ev/ea"),
            (0, 0),
            "zero",
            "positive",
        )
    with pytest.raises(TypeError, match="string"):
        SourceSpace(3, "test", ("q",), ("e",))
    with pytest.raises(ValueError, match="component count"):
        SourceSpace("test", "test", ("q", "q2"), ("e", "e"), charge_weights=(1.0,))
    with pytest.raises(ValueError, match="nonzero"):
        SourceSpace("test", "test", ("q", "q2"), ("e", "e"), charge_weights=(0.0, 0.0))


def test_future_six_component_source_with_nonzero_charge_index():
    source_space = SourceSpace(
        "test.atomic-l2",
        "six-component test source",
        ("a", "b", "charge", "d", "e", "f"),
        ("u", "u", "e", "u", "u", "u"),
        charge_component=2,
    )
    source = np.zeros((7, 6))
    source[:, 0] = 1.0
    source[0, 2] = -2.0
    assert source_space.total_charge(source, atom_count=7) == -2.0


def test_radial_gto_space_is_an_identity_energy_dual_with_two_charge_channels():
    assert MACE_POLAR_RADIAL_GTO_PAIRING.field_to_source_indices == tuple(range(8))
    assert MACE_POLAR_RADIAL_GTO_SOURCE_SPACE.effective_charge_weights == (
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    assert (
        MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE.source_space
        is MACE_POLAR_RADIAL_GTO_SOURCE_SPACE
    )
    source = np.arange(1.0, 9.0).reshape(1, 8)
    field = np.arange(11.0, 19.0).reshape(1, 8)
    assert MACE_POLAR_RADIAL_GTO_PAIRING.pair(source, field) == pytest.approx(
        np.vdot(source, field)
    )


def test_field_space_rejects_incompatible_source_binding():
    incompatible = SourceSpace(
        "test.incompatible",
        "wrong units",
        ATOMIC_L1_SOURCE_SPACE.components,
        ("wrong",) * 4,
    )
    with pytest.raises(ValueError, match="incompatible"):
        FieldDualSpace(
            "test.field",
            "test",
            ATOMIC_L1_FIELD_DUAL_SPACE.components,
            ATOMIC_L1_FIELD_DUAL_SPACE.units,
            incompatible,
            ATOMIC_L1_PAIRING,
        )


@dataclass
class _LinearCoupling:
    matrix: np.ndarray
    scalar_id: str = "test.linear-coupling.v1"
    source_space = ATOMIC_L1_SOURCE_SPACE
    field_space = ATOMIC_L1_FIELD_DUAL_SPACE

    def apply_source(self, geometry, source):
        return self.matrix @ source.reshape(-1)

    def apply_adjoint(self, geometry, surface_cotangent):
        q = np.kron(np.eye(geometry), ATOMIC_L1_PAIRING.block)
        return np.linalg.solve(q, self.matrix.T @ surface_cotangent).reshape(
            geometry, 4
        )


def test_coupling_operator_adjoint_dot_product():
    rng = np.random.default_rng(9)
    atoms = 3
    operator = _LinearCoupling(rng.normal(size=(7, atoms * 4)))
    evidence = validate_adjoint_dot_product(
        operator,
        atoms,
        rng.normal(size=(atoms, 4)),
        rng.normal(size=7),
        atom_count=atoms,
    )
    assert evidence.passed
    assert evidence.absolute_error <= 1e-10


@pytest.mark.parametrize(
    "action",
    [
        lambda: ATOMIC_L1_SOURCE_SPACE.validate(np.zeros((2, 3)), atom_count=2),
        lambda: ATOMIC_L1_FIELD_DUAL_SPACE.validate([[0, 0, 0, np.nan]], atom_count=1),
        lambda: ATOMIC_L1_PAIRING.pair(np.zeros((1, 4)), np.zeros((2, 4))),
    ],
)
def test_invalid_shape_and_nonfinite_fail_closed(action):
    with pytest.raises(ValueError):
        action()
