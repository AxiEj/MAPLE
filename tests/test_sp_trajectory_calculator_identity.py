"""Trajectory SP must evaluate each member with its assigned calculator."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from maple.function.dispatcher.sp import sp as sp_module
from maple.function.dispatcher.sp.sp import SinglePoint


class Calculator:
    def __init__(self, label, offset):
        self.label = label
        self.offset = offset


def frame(x, calculator, *, constrained=False):
    atoms = Atoms("H2", positions=[[x, 0, 0], [x + 0.7, 0, 0]])
    atoms.info.update(charge=0, mult=1)
    atoms.calc = calculator
    if constrained:
        atoms.set_constraint(FixAtoms(indices=[0]))
    return atoms


def fake_batch(calls):
    def calculate(calculator, members, properties, batch_size=None):
        calls.append((calculator.label, [member.positions[0, 0] for member in members],
                      tuple(properties), batch_size))
        energies = np.asarray([
            calculator.offset + member.positions[0, 0] for member in members
        ])
        result: dict = {"energy": energies}
        if "forces" in properties:
            result["forces"] = [
                np.full((len(member), 3), calculator.offset) for member in members
            ]
        return result
    return calculate


def test_trajectory_groups_by_calculator_identity_and_restores_member_order(monkeypatch, tmp_path):
    first, second = Calculator("first", 10.0), Calculator("second", 20.0)
    members = [frame(0.0, first), frame(1.0, second), frame(2.0, first)]
    calls = []
    monkeypatch.setattr(sp_module, "calculate_batch", fake_batch(calls))

    task = SinglePoint(str(tmp_path / "sp.out"), members, {"verbose": 0})
    task.run()

    np.testing.assert_array_equal(task.results["energy"], [10.0, 21.0, 12.0])
    assert calls == [
        ("first", [0.0, 2.0], ("energy",), None),
        ("second", [1.0], ("energy",), None),
    ]
    assert "forces" not in task.results


def test_trajectory_preserves_shared_batch_and_applies_each_frame_constraint(monkeypatch, tmp_path):
    calculator = Calculator("shared", 3.0)
    members = [frame(0.0, calculator, constrained=True), frame(1.0, calculator)]
    calls = []
    monkeypatch.setattr(sp_module, "calculate_batch", fake_batch(calls))

    task = SinglePoint(str(tmp_path / "sp.out"), members, {"verbose": 1})
    task.run()

    assert calls == [("shared", [0.0, 1.0], ("energy", "forces"), None)]
    np.testing.assert_array_equal(task.results["energy"], [3.0, 4.0])
    forces = task.results["forces"]
    assert isinstance(forces, list) and forces[0] is not None
    np.testing.assert_array_equal(forces[0][0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(forces[0][1], [3.0, 3.0, 3.0])
    np.testing.assert_array_equal(forces[1], np.full((2, 3), 3.0))


@pytest.mark.parametrize("bad", ["energy", "forces", "shape", "short"])
def test_invalid_group_never_publishes_partial_trajectory(monkeypatch, tmp_path, bad):
    members = [frame(0., Calculator("first", 1.)), frame(1., Calculator("second", 2.))]

    def evaluate(calculator, selected, properties, batch_size):
        result = fake_batch([])(calculator, selected, properties, batch_size)
        if calculator.label == "second":
            if bad == "energy":
                result["energy"][0] = np.nan
            elif bad == "forces":
                result["forces"][0][0, 0] = np.inf
            elif bad == "shape":
                result["forces"][0] = np.zeros((1, 3))
            else:
                result["energy"] = np.empty(0)
        return result

    monkeypatch.setattr(sp_module, "calculate_batch", evaluate)
    task = SinglePoint(str(tmp_path / "sp.out"), members, {"verbose": 1})
    with pytest.raises(RuntimeError, match="Trajectory batch"):
        task.run()
    assert not hasattr(task, "results")
    assert "Frame " not in (tmp_path / "sp.out").read_text()
