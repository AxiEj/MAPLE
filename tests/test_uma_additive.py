"""UMACalculator + bound additive correction, with the UMA model replaced by a stub.

Checks E/F composition in float64 after the eV -> Hartree step, one model and
one correction evaluation per geometry, and the analytic-Hessian composition
including FixAtoms rows/columns.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from fairchem.core import FAIRChemCalculator

from maple.function.calculator.calculator_base import EV2HARTREE
from maple.function.calculator.uma._uma_calculator import UMACalculator


class Correction:
    solvent = "water"

    def __init__(self):
        self.calls = 0

    def evaluate(self, atoms, need_forces=True):
        self.calls += 1
        x = atoms.positions
        return -0.01 + 0.05 * float(np.sum(x ** 3)), (-0.15 * x ** 2 if need_forces else None)

    def evaluate_hessian(self, atoms):
        return np.diag(0.3 * atoms.positions.reshape(-1))


@pytest.fixture
def stub_uma(monkeypatch):
    calls = []

    def model_stub(self, atoms=None, properties=None, system_changes=None):
        Calculator.calculate(self, atoms, properties, system_changes)
        calls.append(np.array(atoms.positions))
        energy = -float(np.sum(atoms.positions ** 2))
        self.results = {"energy": energy, "free_energy": energy,
                        "forces": (2.0 * atoms.positions).astype(np.float32)}

    monkeypatch.setattr(FAIRChemCalculator, "calculate", model_stub)
    calc = object.__new__(UMACalculator)
    Calculator.__init__(calc)
    calc.implemented_properties = ["energy", "free_energy", "forces"]
    calc._auto_task = False
    calc._task_name = "omol"
    calc.solvent_correction = None
    calc.chargecalc = None
    calc.hessian = "analytic"
    calc.additive_correction = None
    calc.bind_additive_correction(Correction())
    return calc, calls


def water():
    atoms = Atoms("OH2", positions=[[0.1, 0.2, 0.119], [0, 0.763, -0.477], [0.3, -0.763, -0.477]])
    atoms.info.update({"charge": 0, "mult": 1})
    return atoms


def test_energy_and_forces_are_composed_once_per_geometry(stub_uma):
    calc, calls = stub_uma
    atoms = water()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    x = atoms.positions
    assert energy == pytest.approx(
        -np.sum(x ** 2) * EV2HARTREE - 0.01 + 0.05 * np.sum(x ** 3), abs=1e-12)
    np.testing.assert_allclose(forces, 2 * x * EV2HARTREE - 0.15 * x ** 2, rtol=1e-6)
    assert calc.results["forces"].dtype == np.float64
    assert len(calls) == 1 and calc.additive_correction.calls == 1
    atoms.positions[0, 0] += 0.01
    atoms.get_forces()
    assert len(calls) == 2 and calc.additive_correction.calls == 2


def test_analytic_hessian_adds_correction_and_zeroes_fixed_atoms(stub_uma):
    calc, _ = stub_uma
    atoms = water()
    gas = np.full((9, 9), 0.01)
    calc._analytic_hessian = lambda atoms: gas.copy()
    np.testing.assert_allclose(calc.get_hessian(atoms),
                               gas + np.diag(0.3 * atoms.positions.reshape(-1)))
    atoms.set_constraint(FixAtoms(indices=[1]))
    hessian = calc.get_hessian(atoms)
    assert not hessian[3:6].any() and not hessian[:, 3:6].any()
    assert hessian[0, 0] == pytest.approx(0.01 + 0.3 * atoms.positions[0, 0])
