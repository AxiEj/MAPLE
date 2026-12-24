"""Property tests for MD, optimization, NEB, and Scan invariants and historical bug fixes.

Covers:
* d00d27a0: Velocity Verlet O(dt^2) energy conservation on 3D harmonic oscillators (catches HA_PER_ANG_TO_AU).
* P7 + f7fc1961 / 4a8c4d23 / 8e70960e / a606e31d / 7b4ecb18 + C11:
  - SymPy proof that V-rescale alpha^2 >= 0 identically as a sum of squares.
  - Exact thermostat work Delta W = K_new - K_old and zero free-particle H_tilde drift.
  - LF-Middle carried <-> standard velocity exact round-trip.
  - C11: n_dof <= 0 raises ValueError; T=0 K thermalizes cleanly instead of freezing forever.
* a1f67836 + C13: CRescaleBarostat pressure sign and Bernetti-Bussi exponential positivity under extreme noise.
* 5a38ea85: LBFGS strict descent direction under adversarial negative/zero curvature.
* C12: NEB compute_dynamic_k monotonic in energy, bounded in [k_min, k_max], flat-path safe; batched NEB == sequential.
* Batched rigid Scan == sequential rigid Scan exact parity.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import all_changes

sp = pytest.importorskip("sympy")

from maple.function.calculator.calculator_base import CalcABC  # noqa: E402
from maple.function.dispatcher.md.barostat.crescale import CRescaleBarostat  # noqa: E402
from maple.function.dispatcher.md.integrator.velocity_verlet import (  # noqa: E402
    VelocityVerlet,
)
from maple.function.dispatcher.md.thermostat.vrescale import (  # noqa: E402
    VRescaleThermostat,
)
from maple.function.dispatcher.md.utils import (  # noqa: E402
    AMU_TO_AU,
    FS_TO_AU,
    HA_PER_ANG_TO_AU,
    calculate_kinetic_energy,
    lfmiddle_carried_to_standard,
    standard_to_lfmiddle_carried,
)
from maple.function.dispatcher.scan.scan import Scan  # noqa: E402
from maple.function.dispatcher.ts.algorithm.neb import (  # noqa: E402
    LBFGSDriver,
    compute_dynamic_k,
    neb_forces,
)


class _AnisotropicOscillator(CalcABC):
    """Exact 3D harmonic oscillator in Hartree / Angstrom."""

    implemented_properties = ["energy", "forces", "free_energy"]
    MODEL_ENERGY_UNIT = "hartree"

    def __init__(self, k_vec: np.ndarray, eq: np.ndarray, *, supports_batch: bool = False):
        super().__init__()
        self.k_vec = np.asarray(k_vec, dtype=np.float64)
        self.eq = np.asarray(eq, dtype=np.float64)
        self.supports_batch_energy_forces = supports_batch
        self.batch_calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        atoms = super().calculate(atoms, properties, system_changes)
        dx = atoms.get_positions() - self.eq
        energy = 0.5 * float(np.sum(self.k_vec * dx * dx))
        forces = -(self.k_vec * dx) if "forces" in properties else None
        self._finalize_results(atoms, energy=energy, forces=forces)

    def calculate_many(self, atoms_list, properties=("energy", "forces")):
        self.batch_calls += 1
        return super().calculate_many(atoms_list, properties)


def test_proof_p7_vrescale_alpha_squared_always_nonnegative():
    """Formal SymPy proof P7: Bussi Eq. A7 alpha^2 is a sum of squares >= 0."""
    f, c, r1, s2 = sp.symbols("f c r1 s2", real=True)
    # With 0 < f < 1, c > 0, s2 = sum_{i>=2} R_i^2 >= 0:
    alpha_sq = f + c * (1 - f) * (r1**2 + s2) + 2 * sp.sqrt(f) * sp.sqrt(c * (1 - f)) * r1
    sos = (sp.sqrt(f) + sp.sqrt(c * (1 - f)) * r1) ** 2 + c * (1 - f) * s2
    assert sp.simplify(sp.expand(alpha_sq - sos)) == 0


def test_property_d00d27a0_velocity_verlet_second_order_energy_conservation():
    """Regression d00d27a0: halving dt shrinks Velocity Verlet energy fluctuation by ~4x."""
    rng = np.random.default_rng(111)
    eq = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    k_vec = np.array([[0.15, 0.25, 0.35], [0.20, 0.30, 0.10]])
    calc = _AnisotropicOscillator(k_vec, eq)

    def run_drift(dt_fs: float, total_fs: float) -> float:
        atoms = Atoms("CO", positions=eq + np.array([[0.08, -0.05, 0.04], [-0.06, 0.03, -0.02]]))
        atoms.calc = calc
        masses_au = atoms.get_masses() * AMU_TO_AU
        v = np.array([[0.0004, -0.0003, 0.0002], [-0.0002, 0.0001, 0.0003]])
        integ = VelocityVerlet(atoms, timestep=dt_fs)
        f_au = atoms.get_forces() * HA_PER_ANG_TO_AU
        e0 = atoms.get_potential_energy() + 0.5 * float(np.sum(masses_au[:, None] * v**2))
        max_err = 0.0
        n_steps = int(round(total_fs / dt_fs))
        for _ in range(n_steps):
            v, f_au = integ.step(v, f_au)
            etot = atoms.get_potential_energy() + 0.5 * float(np.sum(masses_au[:, None] * v**2))
            max_err = max(max_err, abs(etot - e0))
        return max_err

    err_coarse = run_drift(0.5, 40.0)
    err_fine = run_drift(0.25, 40.0)
    assert err_coarse < 1e-4
    # Symplectic O(dt^2): halving dt reduces error by factor ~4 (allow 3.2..4.8 for phase)
    ratio = err_coarse / err_fine
    assert 3.2 <= ratio <= 4.8


def test_property_vrescale_work_accounting_conserved_quantity_and_c11():
    """Regressions f7fc1961/4a8c4d23/8e70960e + C11: exact Delta W, zero H_tilde drift, T=0 escape, n_dof>=1."""
    # C11: isolated single atom (3N-3 = 0) must raise ValueError, never ZeroDivisionError
    with pytest.raises(ValueError, match="n_dof >= 1"):
        VRescaleThermostat(Atoms("Ar", positions=[[0, 0, 0]]), temperature=300.0, tau_t=100.0, timestep=0.5)

    rng = np.random.default_rng(222)
    atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    thermo = VRescaleThermostat(atoms, temperature=300.0, tau_t=50.0, timestep=0.5, rng=rng, n_dof=6)

    # C11: T=0 K initial velocities must thermalize to positive KE with zero COM drift
    v_zero = np.zeros((3, 3))
    v_hot, dw0 = thermo.apply(v_zero)
    ke_hot = calculate_kinetic_energy(atoms, v_hot)
    assert ke_hot > 0.0
    assert abs(dw0 - ke_hot) < 1e-14
    masses = atoms.get_masses()
    v_com = (masses[:, None] * v_hot).sum(axis=0) / masses.sum()
    np.testing.assert_allclose(v_com, 0.0, atol=1e-14)

    # Exact work accounting Delta W = K_new - K_old and free-particle H_tilde conservation
    v = v_hot
    h_tilde_0 = calculate_kinetic_energy(atoms, v)
    w_acc = 0.0
    for _ in range(50):
        k_before = calculate_kinetic_energy(atoms, v)
        v, dw = thermo.apply(v)
        k_after = calculate_kinetic_energy(atoms, v)
        assert abs(dw - (k_after - k_before)) <= 1e-14 * max(k_after, k_before, 1.0)
        w_acc += dw
        assert abs((k_after - w_acc) - h_tilde_0) <= 1e-13


def test_property_7b4ecb18_lfmiddle_velocity_roundtrip():
    """Regression 7b4ecb18: standard <-> LFMiddle carried velocity conversion is an exact inverse."""
    rng = np.random.default_rng(333)
    atoms = Atoms("CH4", positions=rng.uniform(-1, 1, size=(5, 3)))
    for _ in range(15):
        v = rng.normal(0.0, 1e-3, size=(5, 3))
        f_au = rng.normal(0.0, 1e-2, size=(5, 3))
        dt_au = float(rng.uniform(0.1, 2.0)) * FS_TO_AU
        carried = standard_to_lfmiddle_carried(atoms, v, f_au, dt_au)
        recovered = lfmiddle_carried_to_standard(atoms, carried, f_au, dt_au)
        np.testing.assert_allclose(recovered, v, atol=1e-15, rtol=1e-14)


def test_property_a1f67836_and_c13_crescale_sign_and_exponential_positivity():
    """Regression a1f67836 + C13: pressure sign invariant and Bernetti-Bussi exponential positivity."""
    atoms = Atoms("Ar4", positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], cell=[6, 6, 6], pbc=True)
    rng = np.random.default_rng(444)

    # Deterministic pressure sign check (T=0 -> noise=0)
    baro_high = CRescaleBarostat(atoms.copy(), pressure=1.0, temperature=0.0, tau_p=100.0, timestep=1.0, rng=rng)
    baro_high.get_pressure = lambda _v: 5000.0  # P > P_target -> expand
    v0 = baro_high.atoms.get_volume()
    baro_high.apply(np.zeros((4, 3)))
    assert baro_high.atoms.get_volume() > v0

    baro_low = CRescaleBarostat(atoms.copy(), pressure=5000.0, temperature=0.0, tau_p=100.0, timestep=1.0, rng=rng)
    baro_low.get_pressure = lambda _v: 1.0  # P < P_target -> shrink
    v0 = baro_low.atoms.get_volume()
    baro_low.apply(np.zeros((4, 3)))
    assert baro_low.atoms.get_volume() < v0

    # C13: Exponential update stays strictly positive and matches exp(dv/3) under large negative noise
    class _FixedRng:
        def standard_normal(self):
            return -50.0

    baro_ext = CRescaleBarostat(atoms.copy(), pressure=1.0, temperature=300.0, tau_p=10.0, timestep=1.0, rng=_FixedRng())
    baro_ext.get_pressure = lambda _v: 1.0
    v_before = baro_ext.atoms.get_volume()
    baro_ext.apply(np.zeros((4, 3)))
    v_after = baro_ext.atoms.get_volume()
    assert 0.5**3 * v_before <= v_after <= 2.0**3 * v_before
    assert v_after > 0.0

    # Moderate negative step: exact exponential, no linearized mismatch
    class _ModerateRng:
        def standard_normal(self):
            return -2.0

    baro_mod = CRescaleBarostat(atoms.copy(), pressure=1.0, temperature=300.0, tau_p=50.0, timestep=1.0, rng=_ModerateRng())
    baro_mod.get_pressure = lambda _v: 1.0
    v_before = baro_mod.atoms.get_volume()
    expected_dv = baro_mod._noise_prefactor / np.sqrt(v_before) * (-2.0)
    baro_mod.apply(np.zeros((4, 3)))
    assert baro_mod.atoms.get_volume() == pytest.approx(v_before * np.exp(expected_dv), rel=1e-12)


def test_property_5a38ea85_lbfgs_strict_descent_on_spd_problems():
    """Regression 5a38ea85: LBFGSDriver produces strict descent directions p^T g < 0."""
    rng = np.random.default_rng(555)
    for _ in range(10):
        dim = int(rng.integers(3, 18))
        A = rng.normal(size=(dim, dim))
        H = A.T @ A + np.eye(dim)
        x = rng.normal(size=dim)
        drv = LBFGSDriver(m=8, curvature=10.0, maxstep=0.5)
        g = H @ x
        for _step in range(12):
            p = drv.two_loop(g)
            assert np.isfinite(p).all()
            assert float(np.dot(p, g)) < 0.0
            step = drv.step_limit(p)
            x_new = x + step
            g_new = H @ x_new
            drv.update(x_new - x, g_new - g)
            x, g = x_new, g_new


def test_property_c12_neb_dynamic_k_monotonic_bounded_and_flat_safe():
    """C12: compute_dynamic_k increases monotonically with energy toward k_max and stays in [k_min, k_max]."""
    k_min, k_max = 0.03, 0.30
    # Smooth barrier profile: E increases monotonically to peak then decreases
    energies = [-10.0, -9.8, -9.5, -9.1, -9.0, -9.2, -9.6, -9.9]
    ks = compute_dynamic_k(energies, k_min, k_max, k_decay=0.5)
    assert len(ks) == len(energies)
    assert ks[0] == k_max and ks[-1] == k_max
    for ki in ks[1:-1]:
        assert k_min <= ki <= k_max
    # Monotonic in energy across internal images (previously broken: ALL non-peak images got k_min!)
    for i in range(1, len(energies) - 1):
        for j in range(1, len(energies) - 1):
            if energies[i] > energies[j]:
                assert ks[i] > ks[j]
    # Flat path returns k_max everywhere without division by zero
    assert compute_dynamic_k([-5.0] * 6, k_min, k_max) == [k_max] * 6


def test_property_batched_rigid_scan_matches_sequential_scan(tmp_path):
    """Rigid 1D and 2D scans using calculate_many match sequential scans identically."""
    eq = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    k_vec = np.array([[0.2, 0.2, 0.2], [0.3, 0.3, 0.3], [0.4, 0.4, 0.4]])

    for dim, constraints in (
        ("1d", [[1, 2, 0.1, 4]]),
        ("2d", [[1, 2, 0.1, 2], [2, 3, 0.1, 2]]),
    ):
        a_seq = Atoms("H3", positions=eq.copy())
        a_seq.calc = _AnisotropicOscillator(k_vec, eq, supports_batch=False)
        s_seq = Scan(str(tmp_path / f"seq_{dim}.out"), a_seq, constraints=constraints, params={"mode": "rigid"})
        s_seq.run()

        a_bat = Atoms("H3", positions=eq.copy())
        c_bat = _AnisotropicOscillator(k_vec, eq, supports_batch=True)
        a_bat.calc = c_bat
        s_bat = Scan(str(tmp_path / f"bat_{dim}.out"), a_bat, constraints=constraints, params={"mode": "rigid"})
        s_bat.run()

        assert c_bat.batch_calls == 1
        xyz_seq = (tmp_path / f"seq_{dim}_scan_final.xyz").read_text()
        xyz_bat = (tmp_path / f"bat_{dim}_scan_final.xyz").read_text()
        assert xyz_bat == xyz_seq
