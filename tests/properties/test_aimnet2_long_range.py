"""AIMNet2 long-range neighbors (regression found 2026-12-18).

The wrapper passed the 5 A local neighbor list as ``nbmat_lr`` for the
cutoff-free "simple" Coulomb method, so long-range Coulomb and D3 pairs beyond
5 A were dropped: energies differed from the upstream ``AIMNet2Calculator`` by
kcal/mol and jumped by ~4 kcal/mol over 0.01 A when a pair crossed 5 A.
Properties locked here: agreement with upstream, smoothness across the 5 A
local cutoff, energy/force consistency, and batch == single.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from maple.function.read.filereader.mol2_reader import MOL2Reader

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "maple/function/calculator/model/aimnet2.pt"
MOL2 = REPO / "tests/solvation/data/amber_gb_reference/audit/methyl-hexanoate/normalized.mol2"
HA2KCAL = 627.5094740631

pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="local AIMNet2 checkpoint not present")


@pytest.fixture(scope="module")
def setup():
    from maple.function.calculator.set_calculator import SetCalculator

    atoms = MOL2Reader(str(MOL2), charge=0, mult=1)
    atoms = atoms.atoms if hasattr(atoms, "atoms") and not hasattr(atoms, "positions") else atoms
    calc = SetCalculator("cpu", "aimnet2", "/dev/null", atoms=atoms, d4=False,
                         model_options={"hessian": "numerical"}).set_calculator()
    return atoms, calc


def _energy_forces(calc, atoms, positions):
    member = atoms.copy()
    member.info.update(atoms.info)
    member.positions = positions
    member.calc = calc
    return member.get_potential_energy() * HA2KCAL, member.get_forces() * HA2KCAL


def _stretch(atoms, scale):
    """Scale along the longest axis so far pairs cross the 5 A local cutoff."""
    centred = atoms.get_positions() - atoms.get_positions().mean(0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    return centred + (scale - 1.0) * np.outer(centred @ axis, axis)


def test_long_range_pairs_reach_beyond_the_local_cutoff(setup):
    atoms, calc = setup
    distances = atoms.get_all_distances()
    assert (distances > calc.cutoff + 0.5).any()  # the regression needs pairs past 5 A


def test_matches_upstream_aimnet2_calculator(setup):
    aimnet = pytest.importorskip("aimnet.calculators")
    atoms, calc = setup
    upstream = aimnet.AIMNet2ASE(str(MODEL), charge=0, mult=1)
    for scale in (1.0, 1.15, 1.3):
        positions = _stretch(atoms, scale)
        energy, forces = _energy_forces(calc, atoms, positions)
        reference = atoms.copy()
        reference.positions = positions
        reference.calc = upstream
        assert abs(energy - reference.get_potential_energy() * 23.060547830619026) < 2e-3
        np.testing.assert_allclose(forces, reference.get_forces() * 23.060547830619026, atol=2e-3)


def _water_dimer(separation):
    from ase import Atoms

    water = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
    dimer = Atoms("OH2OH2", positions=np.vstack([water, water + [separation, 0.0, 0.0]]))
    dimer.info.update(charge=0, mult=1)
    return dimer


def test_energy_is_smooth_when_pairs_cross_the_local_cutoff(setup):
    """Rigid water dimer, O-O from 4.6 to 5.4 A: every intermolecular pair crosses 5 A."""
    _atoms, calc = setup
    separations = np.arange(4.6, 5.4001, 0.01)
    energies = []
    for separation in separations:
        dimer = _water_dimer(separation)
        dimer.calc = calc
        energies.append(dimer.get_potential_energy() * HA2KCAL)
    # True interaction changes by ~1e-2 kcal/mol per 0.01 A here; dropping one
    # O...O Coulomb pair at 5 A changed the energy by kcal/mol.
    assert np.abs(np.diff(energies)).max() < 0.05


def test_forces_are_minus_the_energy_gradient(setup):
    atoms, calc = setup
    positions = _stretch(atoms, 1.2)
    _, forces = _energy_forces(calc, atoms, positions)
    direction = forces / np.linalg.norm(forces)
    h = 1e-3
    plus, _ = _energy_forces(calc, atoms, positions + h * direction)
    minus, _ = _energy_forces(calc, atoms, positions - h * direction)
    assert abs((plus - minus) / (2 * h) + np.sum(forces * direction)) < 0.05


def test_batch_equals_single(setup):
    atoms, calc = setup
    members = []
    for scale in (1.0, 1.2, 1.4):
        member = atoms.copy()
        member.info.update(atoms.info)
        member.positions = _stretch(atoms, scale)
        members.append(member)
    batch = calc.calculate_many(members, properties=("energy", "forces"))
    for member, energy, forces in zip(members, batch.energies, batch.forces):
        single_energy, single_forces = _energy_forces(calc, atoms, member.positions)
        assert abs(energy * HA2KCAL - single_energy) < 1e-3
        np.testing.assert_allclose(forces * HA2KCAL, single_forces, atol=1e-3)
