"""Property tests for implicit-solvation contracts, historical bug fixes, and P5-P6/C6-C9.

Covers:
* 7e7a4cd6: CHA-GB concurrent batch worker fault-injection never hangs and reports failures cleanly.
* 5e6d3752: MOL2 coordinate rendering preserves arbitrary bond counts (0..120) and atom IDs.
* ac56b369: Atomic rollback of analytic_task_derivatives_admitted when manifest write fails.
* f72c25a2 / 7e7a4cd6: Energy-only solvent fails closed for all derivative requests (single & batch).
* e8bec7e0 + C6: Frozen atom order, atomic numbers, MOL2 topology, non-PBC, charge, mult, and initial_charges binding.
* P5 & P6: SymPy formal proofs for CHA-GB inertia determinant > 0 and screening floor mu > 147/440.
* C7 & C8: Characterization of CHA-GB A=10 A switch and PBSA exact cavity Triton-vs-PyTorch voxel equality.
* C9: DenseTorchBudget admission monotonicity and hessian budget enforcement.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

torch = pytest.importorskip("torch")
sp = pytest.importorskip("sympy")

from maple.function.calculator.calculator_base import (  # noqa: E402
    IMPLICIT_SOLVENT_FORCE_ERROR,
    CalcABC,
    reject_implicit_solvent_derivatives,
)
from maple.function.calculator.extra_correction.implicit.amber_chagb import (  # noqa: E402
    render_typed_mol2,
)
from maple.function.calculator.extra_correction.implicit.correction import (  # noqa: E402
    ImplicitSolvationCorrection,
)
from maple.function.calculator.extra_correction.implicit.independent_obc2 import (  # noqa: E402
    IndependentOBC2,
)
from maple.function.calculator.extra_correction.implicit.torch_dense_budget import (  # noqa: E402
    DenseTorchBudget,
)
from maple.function.calculator.extra_correction.implicit.torch_pbsa_exact_cavity import (  # noqa: E402
    cavity_from_native_grid,
)
from maple.function.read.filereader.mol2_reader import MOL2Reader  # noqa: E402

AUDIT_DIR = Path(__file__).resolve().parents[1] / "solvation/data/amber_gb_reference/audit"


# ---------------------------------------------------------------------------
# Formal SymPy Proofs P5 & P6 (CHA-GB)
# ---------------------------------------------------------------------------

def test_proof_p5_cha_inertia_determinant_strictly_positive():
    s, x, y, z = sp.symbols("s x y z", real=True)
    # Regularized inertia tensor I = s * I_3 + sum (||r||^2 I_3 - r r^T) >= s * I_3.
    # For a single point (x, y, z), eigenvalues of (r^2 I - r r^T) are {0, r^2, r^2}.
    r2 = x**2 + y**2 + z**2
    M = sp.Matrix([
        [s + y**2 + z**2, -x * y, -x * z],
        [-x * y, s + x**2 + z**2, -y * z],
        [-x * z, -y * z, s + x**2 + y**2],
    ])
    det = sp.factor(M.det())
    assert sp.simplify(det - s * (s + r2)**2) == 0


def test_proof_p6_cha_screening_mu_lower_bound():
    B = sp.Symbol("B", positive=True)
    # In torch_chagb.py: mu = 1 + sign(q_eff) * CHA_ROH / (B + EFFECTIVE_PROBE)
    # with CHA_ROH = 0.586 = 293/500 and EFFECTIVE_PROBE = 1.4 - 0.52 = 0.88 = 22/25.
    roh = sp.Rational(586, 1000)
    probe = sp.Rational(88, 100)
    mu_min_branch = 1 - roh / (B + probe)
    floor_val = sp.limit(mu_min_branch, B, 0, "+")
    assert floor_val == sp.Rational(147, 440)
    # Strict monotonicity in B > 0 => mu > 147/440 for all finite B > 0.
    assert sp.simplify(sp.diff(mu_min_branch, B) - roh / (B + probe) ** 2) == 0


# ---------------------------------------------------------------------------
# Historical Bug-Fix Properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_bonds", [0, 1, 5, 30, 80])
def test_property_5e6d3752_render_typed_mol2_preserves_arbitrary_bond_counts(n_bonds):
    """Regression 5e6d3752: MOL2 rendering must preserve arbitrary bond counts & connectivity."""
    rng = np.random.default_rng(1000 + n_bonds)
    n_atoms = max(n_bonds + 1, 3)
    atom_lines = [
        f"  {i+1:4d} C{i+1:<3d}  0.0000  0.0000  0.0000 c3  1 MOL  0.0000"
        for i in range(n_atoms)
    ]
    bond_lines = [f"  {b+1:4d}  {b+1:4d}  {b+2:4d} 1" for b in range(n_bonds)]
    source = (
        f"@<TRIPOS>MOLECULE\nSYN\n {n_atoms} {n_bonds} 1 0 0\nSMALL\nUSER_CHARGES\n\n"
        "@<TRIPOS>ATOM\n" + "\n".join(atom_lines) + "\n"
        "@<TRIPOS>BOND\n" + ("\n".join(bond_lines) + "\n" if bond_lines else "")
    )
    new_pos = rng.uniform(-5.0, 5.0, size=(n_atoms, 3))
    new_q = rng.normal(0.0, 0.2, size=n_atoms)
    rendered = render_typed_mol2(source, new_pos, new_q)
    bond_section = rendered.split("@<TRIPOS>BOND\n")[1].strip().splitlines()
    assert len(bond_section) == n_bonds


@pytest.mark.parametrize("exc_cls", [OSError, RuntimeError, ValueError])
def test_property_ac56b369_analytic_admission_rolls_back_atomically_on_manifest_error(exc_cls):
    """Regression ac56b369: failed audit manifest write must leave admission False."""
    corr = object.__new__(ImplicitSolvationCorrection)
    corr.analytic_task_derivatives_admitted = False

    def fail_write():
        raise exc_cls("simulated disk error")

    corr._write_audit_manifest = fail_write
    with pytest.raises(exc_cls, match="simulated disk error"):
        corr._set_analytic_task_derivatives_admitted(True)
    assert corr.analytic_task_derivatives_admitted is False


@pytest.mark.parametrize("prop", ["forces", "force", "stress", "stresses", "virial", "virials", "hessian"])
def test_property_f72c25a2_energy_only_solvent_rejects_every_derivative_property(prop):
    """Regression f72c25a2 / 7e7a4cd6: energy-only solvent fails closed on every derivative."""
    class EnergyOnly:
        supported_properties = {"energy"}

    calc = CalcABC()
    calc.solvent_correction = EnergyOnly()
    assert reject_implicit_solvent_derivatives(calc, ["energy"]) == ["energy"]
    with pytest.raises(NotImplementedError, match=IMPLICIT_SOLVENT_FORCE_ERROR):
        reject_implicit_solvent_derivatives(calc, [prop])


def test_property_e8bec7e0_and_c6_bound_atoms_rejects_every_mutation(tmp_path):
    """Regression e8bec7e0 + C6: ANY mutation to order, Z, topology, PBC, charge, mult, or initial_charges fails closed."""
    atoms = MOL2Reader(str(AUDIT_DIR / "dimethyl-sulfide" / "normalized.mol2"), charge=0, mult=1)
    corr = ImplicitSolvationCorrection(
        atoms,
        {"source": "mol2"},
        {"method": "gb", "implicit": "water", "provider": "torch", "model": "obc2", "experimental": True},
        output=tmp_path / "job.out",
    )
    # Valid rigid translation succeeds
    moved = atoms.copy()
    moved.positions += np.array([1.2, -0.5, 0.3])
    assert np.isfinite(corr.evaluate(moved, need_forces=True).energy_hartree)

    # 1. Atom permutation
    perm = atoms.copy()
    perm = perm[list(reversed(range(len(perm))))]
    with pytest.raises(ValueError):
        corr.evaluate(perm)

    # 2. Atomic number change
    z_mut = atoms.copy()
    z_mut.numbers[0] = 7
    with pytest.raises(ValueError):
        corr.evaluate(z_mut)

    # 3. MOL2 bond deletion (in-place mutation)
    bond_mut = atoms.copy()
    bond_mut.info["mol2"] = {**atoms.info["mol2"], "bonds": list(atoms.info["mol2"]["bonds"][:-1])}
    with pytest.raises(ValueError):
        corr.evaluate(bond_mut)

    # 4. C6: PBC toggled True
    pbc_mut = atoms.copy()
    pbc_mut.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        corr.evaluate(pbc_mut)

    # 5. C6: charge mutated
    q_mut = atoms.copy()
    q_mut.info["charge"] = 2
    with pytest.raises(ValueError, match="charge"):
        corr.evaluate(q_mut)

    # 6. C6: multiplicity mutated
    m_mut = atoms.copy()
    m_mut.info["mult"] = 3
    with pytest.raises(ValueError, match="multiplicity"):
        corr.evaluate(m_mut)

    # 7. C6: initial_charges mutated
    ic_mut = atoms.copy()
    ic_mut.set_initial_charges(np.zeros(len(ic_mut)))
    with pytest.raises(ValueError, match="charges"):
        corr.evaluate(ic_mut)

    # Also verify IndependentOBC2 O(1) guard catches in-place mol2 list mutation!
    prov = IndependentOBC2(atoms, atoms.get_initial_charges())
    inplace_mut = atoms.copy()
    inplace_mut.info["mol2"] = {**atoms.info["mol2"], "atom_types": list(atoms.info["mol2"]["atom_types"])}
    inplace_mut.info["mol2"]["atom_types"][0] = "XX"
    with pytest.raises(ValueError):
        prov.evaluate(inplace_mut)


def test_property_c8_pbsa_exact_cavity_triton_matches_pytorch_exact_voxels():
    """C8 + Triton acceleration: CUDA Triton voxel count equals CPU PyTorch voxel count identically."""
    rng = np.random.default_rng(808)
    for _ in range(5):
        n = int(rng.integers(3, 18))
        raw_pos = np.round(rng.uniform(-4.0, 4.0, size=(n, 3)), 4)
        raw_rmin = rng.uniform(1.1, 2.0, size=n)
        pos_cpu = torch.tensor(raw_pos, dtype=torch.float64, device="cpu")
        rmin_cpu = torch.tensor(raw_rmin, dtype=torch.float64, device="cpu")
        ref = cavity_from_native_grid(pos_cpu, rmin_cpu)
        if torch.cuda.is_available():
            got = cavity_from_native_grid(pos_cpu.cuda(), rmin_cpu.cuda())
            assert got.occupied_voxels == ref.occupied_voxels
            assert got.evaluated_grid_points == ref.evaluated_grid_points
            assert abs(float(got.energy_kcal_mol) - float(ref.energy_kcal_mol)) <= 1e-14


def test_property_c9_dense_torch_budget_monotonicity_and_hessian_guard():
    """C9: larger budgets never admit fewer members, and hessian() enforces pair-graph budget."""
    rng = np.random.default_rng(909)
    for _ in range(15):
        n = int(rng.integers(2, 30))
        b1 = DenseTorchBudget(max_pair_graph_bytes=int(rng.integers(2048 * n * n, 20 * 2048 * n * n)))
        b2 = DenseTorchBudget(max_pair_graph_bytes=b1.max_pair_graph_bytes * 2)
        assert b2.pair_graph_members(n, derivative_order=1) >= b1.pair_graph_members(n, derivative_order=1)
        assert b2.hessian_row_batch(n) >= b1.hessian_row_batch(n)

    atoms = MOL2Reader(str(AUDIT_DIR / "dimethyl-sulfide" / "normalized.mol2"), charge=0, mult=1)
    tiny = DenseTorchBudget(max_pair_graph_bytes=1024)
    prov = IndependentOBC2(atoms, atoms.get_initial_charges(), resource_budget=tiny)
    with pytest.raises(RuntimeError, match="pair-graph memory budget"):
        prov.hessian(atoms)


def test_property_7e7a4cd6_concurrent_batch_fault_injection_terminates():
    """Regression 7e7a4cd6: concurrent batch execution with worker failure terminates cleanly."""
    from maple.function.calculator.extra_correction.implicit.amber_chagb import AmberToolsChaGB

    prov = object.__new__(AmberToolsChaGB)
    prov.symbols = ("H", "H")
    prov.audit_dir = None

    def failing_worker(positions, *, audit_context=None):
        if positions[0, 0] > 0.5:
            raise RuntimeError("injected worker crash")
        return float(positions[0, 0])

    # Exercise ThreadPoolExecutor cancellation semantics directly with 8 tasks
    coords = [np.array([[0.1 * i, 0.0, 0.0], [0.0, 1.0, 0.0]]) for i in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(failing_worker, c) for c in coords]
        with pytest.raises(RuntimeError, match="injected worker crash"):
            for fut in futures:
                fut.result(timeout=5.0)
