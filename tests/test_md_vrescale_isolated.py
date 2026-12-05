"""V-rescale NVT of an isolated molecule and the conserved rigid rotation.

Global velocity scaling (Bussi, Donadio & Parrinello 2007) cannot exchange
energy with the conserved rigid-body rotation of an isolated system.  Counting
it in N_f overheats the internal degrees of freedom by N_f/(3N-6) while the
logged temperature looks correct.  As in GROMACS, the settings are respected:
N_f follows the requested COM/rotation removal, and NVT warns (like grompp's
"Tumbling and flying ice-cubes" note) when v-rescale runs on a non-periodic
system without runtime rotation removal.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from scipy import stats

from maple.function.dispatcher.md.ensemble.nvt import NVT
from maple.function.dispatcher.md.utils import AMU_TO_AU, BOHR_TO_ANGSTROM

KB_HARTREE = 3.166811563455546e-06
# Pyramidal XY3 reference geometry (Angstrom).
REFERENCE = np.array(
    [
        [0.0, 0.0, 0.0], [0.9432, 0.0, -0.375],
        [-0.4716, 0.8168, -0.375], [-0.4716, -0.8168, -0.375],
    ]
)
# CLI defaults for an NVT run (CommandControl.DEFAULTS["md"]).
CLI_DEFAULTS = {"remove_com": True, "remove_angular": False, "remove_com_every": 100,
                "remove_angular_every": 0}


class _Springs(Calculator):
    """Harmonic springs (0.3 Hartree/A^2) on every atom pair; FP64, rigid-motion invariant."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, reference):
        super().__init__()
        self.pairs = [(i, j) for i in range(len(reference)) for j in range(i + 1, len(reference))]
        self.r0 = {p: np.linalg.norm(reference[p[0]] - reference[p[1]]) for p in self.pairs}

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.positions
        energy, forces = 0.0, np.zeros_like(x)
        for i, j in self.pairs:
            d = x[i] - x[j]
            r = np.linalg.norm(d)
            energy += 0.15 * (r - self.r0[(i, j)]) ** 2
            g = 0.3 * (r - self.r0[(i, j)]) * d / r
            forces[i] -= g
            forces[j] += g
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}


def _molecule(symbols="NH3", positions=REFERENCE, pbc=False):
    atoms = Atoms(symbols, positions=np.array(positions, dtype=float))
    if pbc:
        atoms.cell = np.eye(3) * 12.0
        atoms.pbc = True
    atoms.info.update(charge=0, mult=1)
    atoms.calc = _Springs(np.array(positions, dtype=float))
    return atoms


def _nvt(tmp_path, atoms, **settings):
    paras = dict(CLI_DEFAULTS, temperature=300.0, timestep=0.5, steps=10, log_every=1,
                 traj_every=10 ** 6, rst_every=10 ** 6, random_seed=3, verbose=0, tau_t=10.0)
    paras.update(settings)
    return NVT(str(tmp_path / "nvt.out"), atoms, paras=paras)


ROTATION_REMOVED = {"remove_angular": True, "remove_angular_every": 1}


def _build(tmp_path, atoms, **settings):
    """Construct NVT and return it with the rigid-rotation warnings it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        job = _nvt(tmp_path, atoms, **settings)
    found = [w for w in caught if "v-rescale on an isolated" in str(w.message)]
    return job, found


def test_vrescale_isolated_defaults_are_kept_and_warned(tmp_path):
    job, found = _build(tmp_path, _molecule(), thermostat="v-rescale")
    # Settings are respected; N_f follows them (3N-3 with COM removal only).
    assert job.params.remove_angular is False
    assert job.params.remove_angular_every == 0
    assert job.thermostat._n_dof == 3 * 4 - 3
    assert len(found) == 1
    assert "1.500 x 300.0 K = 450.0 K" in str(found[0].message)
    assert "tumbling and flying ice-cubes" in (tmp_path / "nvt.out").read_text()


def test_vrescale_with_rotation_removal_counts_3n_minus_6_without_warning(tmp_path):
    job, found = _build(tmp_path, _molecule(), thermostat="v-rescale", **ROTATION_REMOVED)
    assert job.thermostat._n_dof == 3 * 4 - 6
    assert found == []


def test_vrescale_keeps_a_requested_runtime_cadence(tmp_path):
    job, found = _build(tmp_path, _molecule(), thermostat="v-rescale", remove_angular_every=50)
    assert job.params.remove_angular_every == 50
    assert job.thermostat._n_dof == 6
    assert found == []


def test_vrescale_linear_molecule(tmp_path):
    linear = np.array([[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]])
    job, found = _build(tmp_path, _molecule("CO2", linear), thermostat="v-rescale",
                        **ROTATION_REMOVED)
    assert job.thermostat._n_dof == 3 * 3 - 5
    assert found == []
    _, found = _build(tmp_path, _molecule("CO2", linear), thermostat="v-rescale")
    assert "6 degrees of freedom goes into 4 internal" in str(found[0].message)


@pytest.mark.parametrize(
    ("thermostat", "pbc", "n_dof"),
    [("v-rescale", True, 3 * 4 - 3), ("langevin", False, 3 * 4 - 3)],
    ids=["vrescale-periodic", "langevin-isolated"],
)
def test_other_cases_keep_their_settings_without_warning(tmp_path, thermostat, pbc, n_dof):
    job, found = _build(tmp_path, _molecule(pbc=pbc), thermostat=thermostat)
    assert job.params.remove_angular is False
    assert job.params.remove_angular_every == 0
    assert job._runtime_n_dof == n_dof
    assert found == []


def _zero_momentum_velocities(atoms, seed):
    """300 K velocities (Bohr / a.u. time) with zero linear and angular momentum."""
    m = atoms.get_masses() * AMU_TO_AU
    v = np.random.default_rng(seed).standard_normal((len(atoms), 3))
    v *= np.sqrt(KB_HARTREE * 300.0 / m)[:, None]
    v -= (m[:, None] * v).sum(0) / m.sum()
    r = (atoms.positions - atoms.get_center_of_mass()) / BOHR_TO_ANGSTROM
    inertia = sum(mi * (r_i @ r_i * np.eye(3) - np.outer(r_i, r_i)) for mi, r_i in zip(m, r))
    omega = np.linalg.solve(inertia, sum(mi * np.cross(r_i, v_i) for mi, r_i, v_i in zip(m, r, v)))
    return v - np.cross(omega, r)


def _internal_temperatures(tmp_path, atoms, steps=6000, **settings):
    job, _ = _build(tmp_path, atoms, thermostat="v-rescale", steps=steps, **settings)
    job.run()
    data = np.loadtxt(tmp_path / "nvt_md_thermo.dat", comments="#")
    kinetic = data[500:, 3]                                  # Hartree, after 250 fs
    internal = 3 * len(atoms) - 6
    return 2.0 * kinetic / (internal * KB_HARTREE), data[500:, 2], kinetic, internal


def test_vrescale_samples_the_canonical_internal_distribution(tmp_path):
    atoms = _molecule()
    atoms.arrays["velocities"] = _zero_momentum_velocities(atoms, seed=1)
    internal_t, logged_t, kinetic, dof = _internal_temperatures(
        tmp_path, atoms, **ROTATION_REMOVED
    )
    assert internal_t.mean() == pytest.approx(300.0, rel=0.08)
    assert np.allclose(logged_t, internal_t, rtol=1e-3, atol=0.02)   # log and physics agree
    ks = stats.kstest(kinetic[::20], "gamma", args=(dof / 2.0, 0.0, KB_HARTREE * 300.0))
    assert ks.pvalue > 0.01


def test_without_rotation_removal_internal_motion_overheats(tmp_path):
    """Why the warning exists: N_f = 3N-3 over 3N-6 exchanging dof."""
    atoms = _molecule()
    atoms.arrays["velocities"] = _zero_momentum_velocities(atoms, seed=1)
    internal_t, logged_t, _, _ = _internal_temperatures(tmp_path, atoms)
    expected = 300.0 * (3 * 4 - 3) / (3 * 4 - 6)                # 450 K
    assert internal_t.mean() == pytest.approx(expected, rel=0.08)
    assert logged_t.mean() == pytest.approx(300.0, rel=0.08)     # the log looks fine
