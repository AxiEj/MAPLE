"""UMACalculator must run the model once per geometry, not once per property.

FAIR-Chem's check_state reports a change whenever ``self.atoms.info`` differs
from the caller's ``atoms.info``. UMACalculator.calculate hands FAIR-Chem a copy
with added "spin"/"charge" keys, so unless the caller's atoms are stored after
the calculation, every get_* call reruns the model (two passes per optimizer
step that reads E then F). The model is replaced by a stub; ASE state handling
and FAIR-Chem's check_state are the real ones.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from fairchem.core import FAIRChemCalculator

from maple.function.calculator.uma._uma_calculator import UMACalculator


@pytest.fixture
def stub_uma(monkeypatch):
    calls = []

    def model_stub(self, atoms=None, properties=None, system_changes=None):
        Calculator.calculate(self, atoms, properties, system_changes)
        calls.append(np.array(atoms.positions))
        self.results = {
            "energy": -float(np.sum(atoms.positions ** 2)),
            "free_energy": -float(np.sum(atoms.positions ** 2)),
            "forces": 2.0 * np.array(atoms.positions),
        }

    monkeypatch.setattr(FAIRChemCalculator, "calculate", model_stub)
    calc = object.__new__(UMACalculator)
    Calculator.__init__(calc)
    calc.implemented_properties = ["energy", "free_energy", "forces"]
    calc._auto_task = False
    calc._task_name = "omol"
    for name in ("solvent_correction", "chargecalc"):
        try:
            setattr(calc, name, None)
        except AttributeError:  # read-only property on some branches
            setattr(calc, "_" + name, None)
    calc.hessian = "numerical"
    calc._solvation_backend = None  # route4 composition state
    calc._additive_solvation_composer = None
    return calc, calls


def _water():
    atoms = Atoms("OH2", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
    atoms.info.update({"charge": 0, "mult": 1})
    return atoms


def test_energy_then_forces_runs_the_model_once(stub_uma):
    calc, calls = stub_uma
    atoms = _water()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    atoms.get_forces()
    assert atoms.get_potential_energy() == energy
    assert len(calls) == 1


def test_geometry_and_state_changes_still_recalculate(stub_uma):
    calc, calls = stub_uma
    atoms = _water()
    atoms.calc = calc
    atoms.get_forces()
    atoms.positions[0, 2] += 0.01
    atoms.get_forces()
    assert len(calls) == 2
    atoms.info["charge"] = 1
    atoms.info["mult"] = 2
    with pytest.warns(RuntimeWarning):  # omol charged/open-shell notice
        atoms.get_potential_energy()
    assert len(calls) == 3
