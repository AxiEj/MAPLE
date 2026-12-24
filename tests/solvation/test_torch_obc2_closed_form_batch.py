"""Closed-form OBC-II forces and the batched geometry evaluation.

The closed-form gradient must be the derivative of the reported scalar on every
descreening branch, and a batch must return what one ``evaluate`` call per
member returns.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Torch optional dependency is not installed")

from maple.function.calculator.extra_correction.implicit.correction import (  # noqa: E402
    ImplicitSolvationCorrection,
)
from maple.function.calculator.extra_correction.implicit.independent_obc2 import (  # noqa: E402
    IndependentOBC2,
)
from maple.function.calculator.extra_correction.implicit.torch_dense_budget import (  # noqa: E402
    DenseTorchBudget,
)
from maple.function.read.filereader.mol2_reader import MOL2Reader  # noqa: E402

AUDIT = Path(__file__).parent / "data" / "amber_gb_reference" / "audit"
CASES = ("dimethyl-sulfide", "iodobenzene", "glucose", "nitralin")


def _atoms(case):
    return MOL2Reader(str(AUDIT / case / "normalized.mol2"), charge=0, mult=1)


def _central_difference_forces(provider, atoms, step):
    forces = np.zeros((len(atoms), 3))
    for i in range(len(atoms)):
        for k in range(3):
            energies = []
            for sign in (1.0, -1.0):
                displaced = atoms.copy()
                positions = displaced.get_positions()
                positions[i, k] += sign * step
                displaced.set_positions(positions)
                energies.append(provider.evaluate(displaced).energy_hartree)
            forces[i, k] = -(energies[0] - energies[1]) / (2.0 * step)
    return forces


def _compressed_iodobenzene(distance_angstrom):
    """An H placed on the iodine: inactive (r + s < o) and L' = -1 pairs appear."""
    atoms = _atoms("iodobenzene")
    symbols = atoms.get_chemical_symbols()
    iodine = symbols.index("I")
    hydrogen = symbols.index("H")
    positions = atoms.get_positions()
    positions[hydrogen] = positions[iodine] + np.array([0.0, 0.0, distance_angstrom])
    atoms.set_positions(positions)
    return atoms


def _branch_counts(provider, atoms):
    kernel = provider.kernel
    positions = torch.tensor(atoms.get_positions(), dtype=kernel.dtype)
    with torch.no_grad():
        *_energies, terms = kernel._forward(positions, derivative_order=1)
    off_diagonal = ~torch.eye(len(atoms), dtype=torch.bool)
    switched = (terms.difference > kernel._or[:, None]) & terms.active_pairs
    above = terms.distance > kernel._sr[None, :]
    return {
        "plus": int((switched & above).sum()),
        "minus": int((switched & ~above).sum()),
        "flat": int((terms.active_pairs & ~switched).sum()),
        "inactive": int((off_diagonal & ~terms.active_pairs).sum()),
    }


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("case", CASES)
def test_closed_form_forces_are_the_energy_derivative(case, nonpolar):
    atoms = _atoms(case)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges(), nonpolar=nonpolar)
    forces = provider.evaluate(atoms, need_forces=True).forces_hartree_per_angstrom
    reference = _central_difference_forces(provider, atoms, 1.0e-5)
    assert np.abs(forces - reference).max() <= 1.0e-8 * np.abs(reference).max()


@pytest.mark.parametrize("distance", [0.3, 0.01])
def test_closed_form_forces_cover_inactive_and_engulfed_descreening_branches(distance):
    atoms = _compressed_iodobenzene(distance)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges())
    counts = _branch_counts(provider, atoms)
    assert counts["inactive"] >= 1 and counts["plus"] >= 1 and counts["flat"] >= 1
    if distance < 0.018:  # below sr(I) - or(H): the iodine sphere engulfs the H
        assert counts["minus"] >= 1
    forces = provider.evaluate(atoms, need_forces=True).forces_hartree_per_angstrom
    step = 1.0e-6 if distance < 0.1 else 1.0e-5
    reference = _central_difference_forces(provider, atoms, step)
    assert np.abs(forces - reference).max() <= 1.0e-6 * np.abs(reference).max()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("case", CASES)
def test_batch_returns_the_single_member_results(case, dtype):
    atoms = _atoms(case)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges(), dtype=dtype)
    rng = np.random.default_rng(7)
    members = []
    for _ in range(5):
        member = atoms.copy()
        member.set_positions(atoms.get_positions() + rng.normal(scale=0.02, size=(len(atoms), 3)))
        members.append(member)
    batch = provider.evaluate_batch(members, need_forces=True)
    energy_only = provider.evaluate_batch(members)
    for member, result, energy in zip(members, batch, energy_only):
        single = provider.evaluate(member, need_forces=True)
        assert result.energy_hartree == single.energy_hartree == energy.energy_hartree
        assert result.components_hartree == single.components_hartree
        np.testing.assert_allclose(
            result.forces_hartree_per_angstrom,
            single.forces_hartree_per_angstrom,
            rtol=0.0,
            atol=(1e-14 if dtype == "float64" else 1e-6)
            * np.abs(single.forces_hartree_per_angstrom).max(),
        )
        assert result.provenance["branch_diagnostics"] == single.provenance["branch_diagnostics"]
        assert energy.forces_hartree_per_angstrom is None


def test_batch_chunks_follow_the_pair_graph_budget():
    atoms = _atoms("glucose")
    count = len(atoms)
    budget = DenseTorchBudget(max_pair_graph_bytes=2 * count * count * 1024)
    assert budget.pair_graph_members(count, derivative_order=1) == 2
    assert DenseTorchBudget(max_pair_graph_bytes=1024 * count * count).pair_graph_members(
        count, derivative_order=1
    ) == 1
    chunked = IndependentOBC2(atoms, atoms.get_initial_charges(), resource_budget=budget)
    whole = IndependentOBC2(atoms, atoms.get_initial_charges())
    members = [atoms.copy() for _ in range(5)]
    for index, member in enumerate(members):
        member.set_positions(atoms.get_positions() + 0.01 * index)
    for left, right in zip(
        chunked.evaluate_batch(members, need_forces=True),
        whole.evaluate_batch(members, need_forces=True),
    ):
        assert left.energy_hartree == right.energy_hartree
        np.testing.assert_array_equal(
            left.forces_hartree_per_angstrom, right.forces_hartree_per_angstrom
        )


def test_batch_domain_failure_names_the_first_failing_member():
    atoms = _atoms("dimethyl-sulfide")
    provider = IndependentOBC2(atoms, atoms.get_initial_charges())
    collided = atoms.copy()
    positions = collided.get_positions()
    positions[1] = positions[0]
    collided.set_positions(positions)
    with pytest.raises(ValueError, match=r"collision.*\(batch member 2\)"):
        provider.evaluate_batch([atoms, atoms.copy(), collided, collided])


def test_correction_batch_uses_the_native_provider_batch_only_for_one_solute():
    calls = []

    class Provider:
        def evaluate_batch(self, atoms_list, need_forces=False):
            calls.append(("batch", len(atoms_list), need_forces))
            return ["native"] * len(atoms_list)

    def evaluate(atoms, *, need_forces=False, calculator=None):
        calls.append(("single", need_forces))
        return "single"

    correction = object.__new__(ImplicitSolvationCorrection)
    correction.provider = Provider()
    correction.inner_mode = None
    correction._validate_bound_atoms = lambda atoms: calls.append(("validate",))
    correction.evaluate = evaluate
    members = [SimpleNamespace(), SimpleNamespace()]
    assert correction.evaluate_batch(members, need_forces=True) == ["native", "native"]
    assert calls == [("validate",), ("validate",), ("batch", 2, True)]

    calls.clear()
    correction.inner_mode = "prebuilt"
    assert correction.evaluate_batch(members) == ["single", "single"]
    assert calls == [("single", False), ("single", False)]


def test_native_batch_splits_instead_of_refusing_when_threads_do_not_fit(monkeypatch):
    """Many OpenMP threads must not refuse a batch whose single member fits."""
    from maple.function.calculator.extra_correction.implicit._obc2_native import (
        get_obc2_native_lib,
    )

    if get_obc2_native_lib() is None:
        pytest.skip("native OBC-II kernel unavailable (no C++ compiler)")
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    atoms = _atoms("glucose")
    count = len(atoms)
    # One member's force working set fits; 16 OpenMP-resident members do not.
    budget = DenseTorchBudget(max_pair_graph_bytes=4 * 32 * count * count)
    provider = IndependentOBC2(atoms, atoms.get_initial_charges(), resource_budget=budget)
    members = [atoms.copy() for _ in range(16)]
    for index, member in enumerate(members):
        member.set_positions(atoms.get_positions() + 0.003 * index)
    batched = provider.evaluate_batch(members, need_forces=True)
    for member, result in zip(members, batched):
        single = provider.evaluate(member, need_forces=True)
        assert result.energy_hartree == single.energy_hartree
        np.testing.assert_array_equal(
            result.forces_hartree_per_angstrom, single.forces_hartree_per_angstrom
        )
    too_small = DenseTorchBudget(max_pair_graph_bytes=32 * count * count - 1)
    with pytest.raises(RuntimeError, match="pair-graph memory budget"):
        IndependentOBC2(
            atoms, atoms.get_initial_charges(), resource_budget=too_small
        ).evaluate_batch(members, need_forces=True)


def test_native_execution_never_builds_torch_pair_constants_and_reports_actual_backend(
    monkeypatch,
):
    """The CPU C++ kernel must not allocate the Torch N x N fallback constants."""
    from maple.function.calculator.extra_correction.implicit._obc2_native import (
        get_obc2_native_lib,
    )

    if get_obc2_native_lib() is None:
        pytest.skip("native OBC-II kernel unavailable (no C++ compiler)")
    atoms = _atoms("dimethyl-sulfide")
    provider = IndependentOBC2(atoms, atoms.get_initial_charges())

    def reject_torch_constants():
        raise AssertionError("native execution built Torch pair constants")

    monkeypatch.setattr(provider.kernel, "_constants", reject_torch_constants)
    energy = provider.evaluate(atoms)
    force = provider.evaluate(atoms, need_forces=True)
    batch = provider.evaluate_batch([atoms, atoms.copy()], need_forces=True)
    hessian = provider.hessian(atoms)
    directional = provider.kernel.directional_derivatives(
        atoms, np.ones(3 * len(atoms), dtype=np.float64)
    )

    for result in (energy, force, *batch):
        assert result.provenance["execution_backend"] == "native-cpp-cpu"
        assert result.provenance["execution_device"] == "cpu"
    assert provider.provenance["configured_device"] == str(provider.device)
    assert provider.provenance["execution_backend"] == "native-cpp-cpu"
    assert provider.provenance["execution_device"] == "cpu"
    assert energy.provenance["derivative_implementation"] == "native-cpp-scalar"
    assert (
        force.provenance["derivative_implementation"]
        == "native-cpp-closed-form-force"
    )
    assert np.isfinite(hessian).all()
    receipt = provider.last_derivative_provenance
    assert receipt is not None
    assert (
        receipt["execution_backend"]
        == "native-cpp-cpu"
    )
    assert (
        receipt["derivative_implementation"]
        == "native-cpp-closed-form-hessian"
    )
    assert directional.provenance["execution_backend"] == "native-cpp-cpu"
    assert (
        directional.provenance["derivative_implementation"]
        == "native-cpp-closed-form-hvp"
    )


def test_native_compile_failure_warns_before_torch_fallback(monkeypatch, tmp_path):
    from maple.function.calculator.extra_correction.implicit import _obc2_native

    monkeypatch.setattr(_obc2_native, "_LOADED", False)
    monkeypatch.setattr(_obc2_native, "_LIB", None)
    monkeypatch.setenv("MAPLE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_obc2_native.shutil, "which", lambda name: "/fake/g++")
    monkeypatch.setattr(
        _obc2_native.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="compile failed"),
    )

    with pytest.warns(RuntimeWarning, match="compilation failed.*Torch backend"):
        assert _obc2_native.get_obc2_native_lib() is None
