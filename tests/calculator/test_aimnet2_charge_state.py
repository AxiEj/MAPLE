from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from maple.function.calculator.aimnet._aimnet2_calculator import (
    AIMNET2_RAW_CHARGE_TOLERANCE_E,
    AIMNet2Calculator,
)


class _ExportedAIMNet2Interface(torch.nn.Module):
    """Fields of the exported AIMNet2 artifact read by AIMNet2Calculator."""

    cutoff = 5.0
    supports_native_batch = False
    supports_native_pbc_batch = False
    channels = 1
    supports_charged = True

    def __init__(self):
        super().__init__()
        self.long_range = SimpleNamespace(has_coulomb=True, has_d3=False)
        self.supported_species = torch.tensor([1, 8])

    def configure_lr(self, method, cutoff):
        """The fake has no long-range Coulomb term to configure."""


class _FakeAIMNet2(_ExportedAIMNet2Interface):
    def __init__(self, charges):
        super().__init__()
        self._charges = tuple(float(value) for value in charges)

    def forward(self, data):
        coord = data["coord"]
        charges = torch.tensor(
            self._charges,
            dtype=torch.float32,
            device=coord.device,
        )
        if charges.numel() == coord.shape[1]:
            # Native nonperiodic layout: one dense [1, N] system.
            charges = charges.reshape(1, -1)
        # Otherwise a flat [N + 1] vector whose last entry is a padded
        # sentinel atom.
        return {
            "energy": torch.tensor(
                [-12.5],
                dtype=torch.float64,
                device=coord.device,
            ),
            "charges": charges,
        }


class _CoordinateResponsiveFakeAIMNet2(_ExportedAIMNet2Interface):
    def forward(self, data):
        coord = data["coord"]
        # Nonperiodic AIMNet2 inputs are one dense [1, N, 3] system.
        atomic_coord = coord[0]
        base = torch.tensor(
            [-0.6, 0.3, 0.3],
            dtype=coord.dtype,
            device=coord.device,
        )
        x_centered = atomic_coord[:, 0] - atomic_coord[:, 0].mean()
        atomic_charges = base + 0.1 * x_centered
        return {
            "energy": 0.5 * torch.sum(atomic_coord**2).reshape(1),
            "charges": atomic_charges.reshape(1, -1),
        }


def _calculator(monkeypatch, charges, *, model_name="aimnet2"):
    model = _FakeAIMNet2(charges)
    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: model)
    return AIMNet2Calculator(torch.device("cpu"), model=model_name)


def _water(*, charge=0):
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.239987, 0.927297, 0.0],
        ],
        info={"charge": charge, "mult": 1},
    )


def test_charge_state_projects_only_float32_total_charge_residue(monkeypatch):
    calculator = _calculator(
        monkeypatch,
        [-0.68984449, 0.34492224, 0.34492221],
    )

    state = calculator.charge_state(_water())

    assert state.energy_ev == pytest.approx(-12.5)
    assert state.requested_total_charge_e == pytest.approx(0.0)
    assert abs(state.raw_charge_residual_e) < 1.0e-6
    assert state.charge_projection_per_atom_e == pytest.approx(
        -state.raw_charge_residual_e / 3.0
    )
    assert state.raw_charge_sum_e != 0.0
    assert state.projected_charge_sum_e == pytest.approx(0.0, abs=1.0e-15)
    np.testing.assert_allclose(
        state.charges_e,
        state.raw_charges_e + state.charge_projection_per_atom_e,
        rtol=0.0,
        atol=2.0e-16,
    )
    assert state.raw_charges_e.flags.writeable is False
    assert state.charges_e.flags.writeable is False


@pytest.mark.parametrize("model_name", AIMNet2Calculator.MODEL_NAMES)
def test_calculator_ase_charges_property_returns_raw_model_charges(
    monkeypatch,
    model_name,
):
    raw_charges = [-0.68984449, 0.34492224, 0.34492221]
    calculator = _calculator(
        monkeypatch,
        raw_charges,
        model_name=model_name,
    )
    atoms = _water()

    calculator.calculate(atoms, properties=["energy", "charges"])

    assert "charges" in calculator.implemented_properties
    assert set(calculator.results) == {"energy", "free_energy", "charges"}
    assert calculator.results["charges"].shape == (3,)
    np.testing.assert_array_equal(
        calculator.results["charges"],
        np.asarray(raw_charges, dtype=np.float32).astype(np.float64),
    )
    assert calculator.last_charge_state is None


def test_charge_state_respects_a_declared_molecular_charge(monkeypatch):
    calculator = _calculator(
        monkeypatch,
        [0.19632369, 0.40183812, 0.40183812],
    )

    state = calculator.charge_state(_water(charge=1))

    assert state.requested_total_charge_e == pytest.approx(1.0)
    assert state.projected_charge_sum_e == pytest.approx(1.0, abs=1.0e-15)


def test_charge_state_rejects_a_material_total_charge_mismatch(monkeypatch):
    calculator = _calculator(
        monkeypatch,
        [-0.5, 0.2, 0.2],
    )

    with pytest.raises(RuntimeError, match="total-charge constraint"):
        calculator.charge_state(_water())


def test_charge_state_fails_closed_above_the_audited_float_residue_limit(
    monkeypatch,
):
    residual = 2.0 * AIMNET2_RAW_CHARGE_TOLERANCE_E
    calculator = _calculator(
        monkeypatch,
        [-0.7 + residual, 0.35, 0.35],
    )

    with pytest.raises(RuntimeError, match="total-charge constraint"):
        calculator.charge_state(_water())


def test_charge_state_rejects_a_nonzero_padded_sentinel(monkeypatch):
    calculator = _calculator(
        monkeypatch,
        [-0.7, 0.35, 0.35, 1.0e-3],
    )

    with pytest.raises(RuntimeError, match="padded sentinel"):
        calculator.charge_state(_water())


def test_charge_state_rejects_open_shell_use_of_the_closed_shell_model(
    monkeypatch,
):
    calculator = _calculator(
        monkeypatch,
        [-0.7, 0.35, 0.35],
    )
    atoms = _water()
    atoms.info["mult"] = 2

    with pytest.raises(NotImplementedError, match="multiplicity 1"):
        calculator.charge_state(atoms)


def test_nse_charge_channels_fail_closed_until_their_source_is_validated(
    monkeypatch,
):
    calculator = _calculator(
        monkeypatch,
        [-0.7, 0.35, 0.35],
        model_name="aimnet2-nse",
    )

    assert "charges" in calculator.implemented_properties
    with pytest.raises(NotImplementedError, match="NSE two-channel"):
        calculator.charge_state(_water())


def test_charge_position_response_differentiates_energy_and_projected_charges(
    monkeypatch,
):
    model = _CoordinateResponsiveFakeAIMNet2()
    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: model)
    calculator = AIMNet2Calculator(torch.device("cpu"), model="aimnet2")
    atoms = _water()
    cotangent = np.asarray([-2.0, 0.5, 1.5])

    response = calculator.charge_position_response(atoms, cotangent)

    np.testing.assert_allclose(
        response.intrinsic_energy_gradient_ev_per_angstrom,
        atoms.get_positions(),
        rtol=0.0,
        atol=2.0e-7,
    )
    expected_charge_vjp = np.zeros((3, 3))
    expected_charge_vjp[:, 0] = 0.1 * (
        cotangent - float(np.mean(cotangent))
    )
    np.testing.assert_allclose(
        response.charge_position_vjp_ev_per_angstrom,
        expected_charge_vjp,
        rtol=0.0,
        atol=2.0e-7,
    )
    assert response.charge_state.projected_charge_sum_e == pytest.approx(
        0.0,
        abs=1.0e-15,
    )
    assert response.charge_cotangent_ev_per_e.flags.writeable is False
    assert (
        response.intrinsic_energy_gradient_ev_per_angstrom.flags.writeable
        is False
    )
    assert (
        response.charge_position_vjp_ev_per_angstrom.flags.writeable
        is False
    )


def test_charge_position_response_rejects_invalid_cotangent(monkeypatch):
    calculator = _calculator(
        monkeypatch,
        [-0.7, 0.35, 0.35],
    )

    with pytest.raises(ValueError, match="cotangent.*shape"):
        calculator.charge_position_response(
            _water(),
            np.zeros((3, 1)),
        )
