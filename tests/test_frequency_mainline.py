"""Frequency: cm^-1 conversion vs SI, fd_step, conformer summary, solvated label."""

import csv
import math

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from scipy.constants import c, physical_constants

from maple.function.calculator._batch import numerical_hessian
from maple.function.dispatcher.frequency import frequency as freq_module
from maple.function.dispatcher.frequency.frequency import (
    HA_AMU_A2_TO_CM1,
    Frequency,
    fd_step_hessian,
)

HARTREE_J = physical_constants["Hartree energy"][0]
AMU_KG = physical_constants["atomic mass constant"][0]


def si_wavenumber(k_ha_a2, reduced_mass_amu):
    """nu = sqrt(k/mu)/(2 pi c), every quantity converted to SI independently."""
    k_si = k_ha_a2 * HARTREE_J / 1e-20
    mu_si = reduced_mass_amu * AMU_KG
    return math.sqrt(k_si / mu_si) / (2 * math.pi * c) / 100.0


def test_conversion_constant_matches_si():
    # Different CODATA releases in scipy move this by ~1e-9 relative.
    assert HA_AMU_A2_TO_CM1 == pytest.approx(si_wavenumber(1.0, 1.0), rel=1e-8)
    assert HA_AMU_A2_TO_CM1 == pytest.approx(2720.2286, abs=1e-3)


class Diatomic(Calculator):
    """E = E0 + k/2 (d - d0)^2 along z; Hessian at the given geometry."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, k=0.5, d0=0.74, e0=-1.0, hessian="analytic"):
        super().__init__()
        self.k, self.d0, self.e0, self.hessian = k, d0, e0, hessian

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        vector = self.atoms.positions[1] - self.atoms.positions[0]
        d = np.linalg.norm(vector)
        force = -self.k * (d - self.d0) * vector / d
        self.results = {"energy": self.e0 + 0.5 * self.k * (d - self.d0) ** 2,
                        "forces": np.array([-force, force])}

    def get_hessian(self, atoms, delta=0.002):
        if self.hessian == "numerical":
            return numerical_hessian(self, atoms, delta)
        stretch = np.array([0, 0, -1, 0, 0, 1.0])
        return self.k * np.outer(stretch, stretch)


def h2(d=0.74, e0=-1.0, calc=None):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, d]])
    atoms.info.update({"charge": 0, "mult": 1})
    atoms.calc = calc or Diatomic(e0=e0)
    return atoms


def test_diatomic_frequency_matches_independent_si(tmp_path):
    atoms = h2()
    job = Frequency(str(tmp_path / "f.out"), atoms, paras={"freq": {}})
    job.run()
    masses = atoms.get_masses()
    mu = masses[0] * masses[1] / masses.sum()
    assert job.results["freqs_cm1"][-1] == pytest.approx(si_wavenumber(0.5, mu), rel=1e-8)


def test_fd_step_is_validated(tmp_path):
    with pytest.raises(ValueError, match="between 1e-4 and 0.05"):
        Frequency(str(tmp_path / "f.out"), h2(), paras={"fd_step": 0.1})
    job = Frequency(str(tmp_path / "f.out"), h2(), paras={"fd_step": 0.005})
    with pytest.raises(ValueError, match="requires a numerical"):
        job.run()


class Quartic(Calculator):
    """E = c sum x^4: the central-difference Hessian is 4c(3x^2 + h^2), so it shows h."""

    implemented_properties = ["energy", "forces"]
    hessian = "numerical"
    C = 0.2

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = self.atoms.positions
        self.results = {"energy": self.C * float(np.sum(x ** 4)), "forces": -4 * self.C * x ** 3}

    def get_hessian(self, atoms, delta=0.002):
        return numerical_hessian(self, atoms, delta)


def quartic_fd_diagonal(atoms, step):
    x = atoms.positions.reshape(-1)
    return 4 * Quartic.C * (3 * x ** 2 + step ** 2)


def test_fd_step_reaches_single_and_member_hessians(tmp_path):
    step = 0.04
    atoms = h2(calc=Quartic())
    np.testing.assert_allclose(np.diag(fd_step_hessian(atoms.calc, atoms, step)),
                               quartic_fd_diagonal(atoms, step), rtol=1e-6)
    job = Frequency(str(tmp_path / "one.out"), atoms, paras={"fd_step": step})
    job.run()
    np.testing.assert_allclose(np.diag(job.results["hessian"]),
                               quartic_fd_diagonal(atoms, step), rtol=1e-6)
    assert "central-difference step: 0.04 Angstrom" in (tmp_path / "one.out").read_text()

    calc = Quartic()
    members = [h2(0.74, calc=calc), h2(0.80, calc=calc)]
    job = Frequency(str(tmp_path / "many.out"), members, paras={"fd_step": step})
    job.run()
    for atoms, result in zip(members, job.results):
        np.testing.assert_allclose(np.diag(result["hessian"]),
                                   quartic_fd_diagonal(atoms, step), rtol=1e-6)


@pytest.mark.parametrize("method", ["mw", "both"])
def test_member_summary_table_and_csv(tmp_path, method):
    calc = Diatomic()
    members = [h2(0.74, calc=calc), h2(0.78, calc=calc)]
    output = tmp_path / "conf.out"
    job = Frequency(str(output), members, paras={"freq": {"method": method}})
    job.run()

    energies = [-1.0, -1.0 + 0.5 * 0.5 * 0.04 ** 2]
    rows = list(csv.DictReader((tmp_path / "conf_summary.csv").open()))
    assert [int(row["member"]) for row in rows] == [1, 2]
    for row, energy, result in zip(rows, energies, job.results):
        analysis = result.get("mw", result)
        gcorr = analysis["thermo"].g_correction_kjmol / freq_module.HARTREE_TO_KJ_PER_MOL
        assert float(row["E_hartree"]) == pytest.approx(energy, abs=1e-12)
        assert float(row["G_hartree"]) == pytest.approx(energy + gcorr, abs=1e-12)
        assert row["output"].endswith(f"conf_{int(row['member']):04d}.out")
    d_e = (energies[1] - energies[0]) * freq_module.HARTREE_TO_KCAL_PER_MOL
    assert float(rows[1]["dE_kcal_mol"]) == pytest.approx(d_e, abs=1e-9)
    rt = 8.314462618 * 298.15 / 4184.0
    assert float(rows[1]["wE_percent"]) == pytest.approx(100 / (1 + math.exp(d_e / rt)), rel=1e-6)
    assert sum(float(row["wG_percent"]) for row in rows) == pytest.approx(100.0)
    assert "CONFORMER SUMMARY" in output.read_text()


def test_solvated_label_only_with_additive_correction(tmp_path):
    class Solvent:
        solvent = "methanol"

    atoms = h2()
    Frequency(str(tmp_path / "gas.out"), atoms, paras={}).run()
    assert "SOLVATED SURFACE" not in (tmp_path / "gas.out").read_text()

    atoms.calc.additive_correction = Solvent()
    Frequency(str(tmp_path / "solv.out"), atoms, paras={}).run()
    text = (tmp_path / "solv.out").read_text()
    assert "SOLVATED SURFACE (gas model + AnySolv, methanol)" in text
    assert "Hessian: analytic (double autograd)" in text


def test_summary_gives_no_relative_values_for_non_isomers_or_nonmw(tmp_path):
    calc = Diatomic()
    triplet = h2(0.78, calc=calc)
    triplet.info["mult"] = 3
    job = Frequency(str(tmp_path / "mixed.out"), [h2(0.74, calc=calc), triplet], paras={})
    job.run()
    rows = list(csv.DictReader((tmp_path / "mixed_summary.csv").open()))
    assert all(row["dE_kcal_mol"] == "" and row["wG_percent"] == "" for row in rows)
    assert all(row["G_hartree"] != "" for row in rows)
    assert "relative energies and weights are not given" in (tmp_path / "mixed.out").read_text()

    job = Frequency(str(tmp_path / "nonmw.out"), [h2(0.74, calc=calc), h2(0.78, calc=calc)],
                    paras={"freq": {"method": "nonmw"}})
    job.run()
    rows = list(csv.DictReader((tmp_path / "nonmw_summary.csv").open()))
    assert all(row["Gcorr_hartree"] == "" and row["dG_kcal_mol"] == "" for row in rows)
    assert rows[1]["dE_kcal_mol"] != ""


def test_fd_step_with_analytic_hessian_fails_before_any_evaluation(tmp_path):
    calls = []

    class Counting(Diatomic):
        def calculate(self, *args, **kwargs):
            calls.append(1)
            super().calculate(*args, **kwargs)

    calc = Counting()
    job = Frequency(str(tmp_path / "f.out"), [h2(calc=calc), h2(0.8, calc=calc)],
                    paras={"fd_step": 0.005})
    with pytest.raises(ValueError, match="requires a numerical"):
        job.run()
    assert calls == []
    with pytest.raises(ValueError, match="must be a number"):
        Frequency(str(tmp_path / "f.out"), h2(), paras={"fd_step": "small"})


def test_label_reports_out_of_memory_fallbacks(tmp_path):
    class Solvent:
        solvent = "water"

    atoms = h2()
    atoms.calc.additive_correction = Solvent()
    atoms.calc.hessian_fallbacks = 1
    Frequency(str(tmp_path / "oom.out"), atoms, paras={}).run()
    assert "1 Hessian(s) in this job ran out of memory" in (tmp_path / "oom.out").read_text()
