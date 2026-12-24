"""Numerical contract for the native FP64 CUDA OBC-II/ACE backend."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip(
    "torch", reason="Torch optional dependency is not installed"
)

from maple.function.calculator.extra_correction.implicit.independent_obc2 import (
    IndependentOBC2,
)
from maple.function.calculator.extra_correction.implicit.torch_dense_budget import (
    DenseTorchBudget,
)
from maple.function.read.filereader.mol2_reader import MOL2Reader

AUDIT = Path(__file__).parent / "data" / "amber_gb_reference" / "audit"
CASES = ("glucose", "nitralin")
SCALAR_ABS_HARTREE = 2.0e-12
FORCE_ABS_HARTREE_PER_ANGSTROM = 5.0e-12
SECOND_ABS_HARTREE_PER_ANGSTROM2 = 5.0e-12


@pytest.fixture(scope="module", autouse=True)
def _native_cuda_runtime():
    if shutil.which("nvcc") is None:
        pytest.skip("native OBC-II CUDA tests require nvcc")
    if not torch.cuda.is_available():
        pytest.skip("native OBC-II CUDA tests require a visible CUDA device")
    if torch.cuda.device_count() < 1:
        pytest.skip("native OBC-II CUDA tests require CUDA device 0")


def _atoms(case: str):
    return MOL2Reader(str(AUDIT / case / "normalized.mol2"), charge=0, mult=1)


def _providers(monkeypatch, atoms, nonpolar: str):
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "off")
    cpu = IndependentOBC2(
        atoms,
        atoms.get_initial_charges(),
        nonpolar=nonpolar,
        device="cpu",
        dtype="float64",
    )
    torch_cuda = IndependentOBC2(
        atoms,
        atoms.get_initial_charges(),
        nonpolar=nonpolar,
        device="cuda:0",
        dtype="float64",
    )
    torch_cuda.kernel._use_native = False

    monkeypatch.setenv("MAPLE_OBC2_CUDA", "require")
    native_cuda = IndependentOBC2(
        atoms,
        atoms.get_initial_charges(),
        nonpolar=nonpolar,
        device="cuda:0",
        dtype="float64",
    )
    assert native_cuda.provenance["execution_backend"] == "native-cpp-cuda"
    assert native_cuda.provenance["execution_device"] == "cuda:0"
    return cpu, torch_cuda, native_cuda


def _assert_diagnostics_close(actual, expected):
    assert set(actual) == set(expected)
    for key, expected_value in expected.items():
        actual_value = actual[key]
        if np.isinf(expected_value):
            assert actual_value == expected_value
        else:
            assert actual_value == pytest.approx(expected_value, abs=1.0e-12)


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("case", CASES)
def test_cuda_energy_force_components_match_independent_backends(
    monkeypatch, case, nonpolar
):
    atoms = _atoms(case)
    cpu, torch_cuda, native_cuda = _providers(monkeypatch, atoms, nonpolar)

    references = [
        provider.evaluate(atoms, need_forces=True) for provider in (cpu, torch_cuda)
    ]
    actual = native_cuda.evaluate(atoms, need_forces=True)

    assert actual.provenance["execution_backend"] == "native-cpp-cuda"
    assert actual.provenance["execution_device"] == "cuda:0"
    assert actual.forces_hartree_per_angstrom is not None
    for expected in references:
        assert expected.forces_hartree_per_angstrom is not None
        assert actual.energy_hartree == pytest.approx(
            expected.energy_hartree, abs=SCALAR_ABS_HARTREE
        )
        assert actual.components_hartree == pytest.approx(
            expected.components_hartree, abs=SCALAR_ABS_HARTREE
        )
        np.testing.assert_allclose(
            actual.forces_hartree_per_angstrom,
            expected.forces_hartree_per_angstrom,
            rtol=0.0,
            atol=FORCE_ABS_HARTREE_PER_ANGSTROM,
        )
        _assert_diagnostics_close(
            actual.provenance["branch_diagnostics"],
            expected.provenance["branch_diagnostics"],
        )


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("case", CASES)
def test_cuda_hessian_matches_independent_backends(monkeypatch, case, nonpolar):
    atoms = _atoms(case)
    cpu, torch_cuda, native_cuda = _providers(monkeypatch, atoms, nonpolar)

    expected_cpu = cpu.hessian(atoms)
    expected_torch = torch_cuda.hessian(atoms)
    actual = native_cuda.hessian(atoms)

    assert actual.shape == (3 * len(atoms), 3 * len(atoms))
    assert np.array_equal(actual, actual.T)
    np.testing.assert_allclose(
        actual,
        expected_cpu,
        rtol=0.0,
        atol=SECOND_ABS_HARTREE_PER_ANGSTROM2,
    )
    np.testing.assert_allclose(
        actual,
        expected_torch,
        rtol=0.0,
        atol=SECOND_ABS_HARTREE_PER_ANGSTROM2,
    )
    assert native_cuda.last_derivative_provenance is not None
    assert native_cuda.last_derivative_provenance["execution_backend"] == (
        "native-cpp-cuda"
    )
    assert native_cuda.last_derivative_provenance["execution_device"] == "cuda:0"


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("case", CASES)
def test_cuda_directional_result_matches_torch(monkeypatch, case, nonpolar):
    atoms = _atoms(case)
    _cpu, torch_cuda, native_cuda = _providers(monkeypatch, atoms, nonpolar)
    direction = np.random.default_rng(20261221).normal(size=3 * len(atoms))
    direction /= np.linalg.norm(direction)

    expected = torch_cuda.directional_derivatives(atoms, direction)
    actual = native_cuda.directional_derivatives(atoms, direction)

    assert actual.energy_hartree == pytest.approx(
        expected.energy_hartree, abs=SCALAR_ABS_HARTREE
    )
    np.testing.assert_allclose(
        actual.forces_hartree_per_angstrom,
        expected.forces_hartree_per_angstrom,
        rtol=0.0,
        atol=FORCE_ABS_HARTREE_PER_ANGSTROM,
    )
    np.testing.assert_allclose(
        actual.hvp_hartree_per_angstrom2,
        expected.hvp_hartree_per_angstrom2,
        rtol=0.0,
        atol=SECOND_ABS_HARTREE_PER_ANGSTROM2,
    )
    assert actual.provenance["execution_backend"] == "native-cpp-cuda"
    assert actual.provenance["execution_device"] == "cuda:0"


@pytest.mark.parametrize("case", CASES)
def test_cuda_hvp_matches_dense_hessian_product(monkeypatch, case):
    atoms = _atoms(case)
    _cpu, _torch_cuda, native_cuda = _providers(monkeypatch, atoms, "ace")
    direction = np.random.default_rng(20261221).normal(size=3 * len(atoms))
    direction /= np.linalg.norm(direction)

    expected = native_cuda.hessian(atoms) @ direction
    actual = native_cuda.hvp(atoms, direction)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.0,
        atol=SECOND_ABS_HARTREE_PER_ANGSTROM2,
    )


def test_cuda_hessian_changes_when_coordinates_change(monkeypatch):
    atoms = _atoms("glucose")
    _cpu, torch_cuda, native_cuda = _providers(monkeypatch, atoms, "ace")
    displaced = atoms.copy()
    displaced.positions += np.random.default_rng(7).normal(
        scale=3.0e-3, size=displaced.positions.shape
    )

    original = native_cuda.hessian(atoms)
    changed = native_cuda.hessian(displaced)
    expected = torch_cuda.hessian(displaced)

    assert np.max(np.abs(changed - original)) > 1.0e-8
    np.testing.assert_allclose(
        changed,
        expected,
        rtol=0.0,
        atol=SECOND_ABS_HARTREE_PER_ANGSTROM2,
    )


def test_cuda_hessian_columns_match_force_finite_differences(monkeypatch):
    atoms = _atoms("glucose")
    _cpu, _torch_cuda, native_cuda = _providers(monkeypatch, atoms, "ace")
    hessian = native_cuda.hessian(atoms)
    step = 1.0e-4

    for coordinate in (0, 5, 17, 31, 48, 70):
        atom, axis = divmod(coordinate, 3)
        forces = []
        for sign in (1.0, -1.0):
            displaced = atoms.copy()
            displaced.positions[atom, axis] += sign * step
            value = native_cuda.evaluate(displaced, need_forces=True)
            assert value.forces_hartree_per_angstrom is not None
            forces.append(value.forces_hartree_per_angstrom.reshape(-1))
        finite_difference = -(forces[0] - forces[1]) / (2.0 * step)
        np.testing.assert_allclose(
            hessian[:, coordinate],
            finite_difference,
            rtol=0.0,
            atol=5.0e-9,
        )


@pytest.mark.parametrize("operation", ["energy-force", "hessian", "hvp"])
def test_cuda_backend_fails_closed_at_collision(monkeypatch, operation):
    atoms = _atoms("glucose")
    atoms.positions[1] = atoms.positions[0]
    _cpu, _torch_cuda, native_cuda = _providers(monkeypatch, atoms, "ace")
    direction = np.ones(3 * len(atoms), dtype=np.float64)

    with pytest.raises(ValueError, match="collision"):
        if operation == "energy-force":
            native_cuda.evaluate(atoms, need_forces=True)
        elif operation == "hessian":
            native_cuda.hessian(atoms)
        else:
            native_cuda.hvp(atoms, direction)


@pytest.mark.parametrize("operation", ["energy-force", "hessian", "hvp"])
def test_cuda_backend_preserves_resource_budget_rejection(monkeypatch, operation):
    atoms = _atoms("glucose")
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "require")
    budget = DenseTorchBudget(
        max_pair_graph_bytes=1,
        max_pair_work_units=10_000_000,
        max_dense_hessian_bytes=10_000_000,
        max_dense_hessian_sweeps=10_000,
    )
    provider = IndependentOBC2(
        atoms,
        atoms.get_initial_charges(),
        nonpolar="ace",
        device="cuda:0",
        dtype="float64",
        resource_budget=budget,
    )
    direction = np.ones(3 * len(atoms), dtype=np.float64)

    with pytest.raises(RuntimeError, match="pair-graph memory budget"):
        if operation == "energy-force":
            provider.evaluate(atoms, need_forces=True)
        elif operation == "hessian":
            provider.hessian(atoms)
        else:
            provider.hvp(atoms, direction)


def test_automatic_dispatch_on_large_molecule_and_nondefault_stream(monkeypatch):
    # Fixed neutral 16-alanine test chain from the size ladder, not an
    # experimental energy reference. Its 163 atoms exercise automatic dispatch.
    path = Path(__file__).parent / "data" / "obc2_ala16.mol2"
    atoms = MOL2Reader(str(path), charge=0, mult=1)
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "auto")
    monkeypatch.delenv("MAPLE_OBC2_DISABLE_NATIVE", raising=False)
    cpu = IndependentOBC2(atoms, atoms.get_initial_charges(), device="cpu")
    gpu = IndependentOBC2(atoms, atoms.get_initial_charges(), device="cuda:0")
    assert "native-cpp-cuda" == gpu.provenance["execution_backend"]
    assert "native-cpp-cpu" == cpu.provenance["execution_backend"]
    direction = np.random.default_rng(17).normal(size=3 * len(atoms))
    direction /= np.linalg.norm(direction)
    expected = cpu.hessian(atoms)
    stream = torch.cuda.Stream(device=0)
    stream.wait_stream(torch.cuda.current_stream(0))
    with torch.cuda.stream(stream):
        energy = gpu.evaluate(atoms)
        ef = gpu.evaluate(atoms, need_forces=True)
        hv = gpu.hvp(atoms, direction)
        h = gpu.hessian(atoms)
    assert energy.forces_hartree_per_angstrom is None
    assert energy.energy_hartree == ef.energy_hartree
    assert (
        abs(energy.energy_hartree - cpu.evaluate(atoms).energy_hartree)
        < SCALAR_ABS_HARTREE
    )
    expected_forces = cpu.evaluate(atoms, True).forces_hartree_per_angstrom
    assert expected_forces is not None
    assert ef.forces_hartree_per_angstrom is not None
    np.testing.assert_allclose(
        ef.forces_hartree_per_angstrom,
        expected_forces,
        atol=FORCE_ABS_HARTREE_PER_ANGSTROM,
        rtol=0,
    )
    np.testing.assert_allclose(
        h, expected, atol=SECOND_ABS_HARTREE_PER_ANGSTROM2, rtol=0
    )
    np.testing.assert_allclose(
        hv, expected @ direction, atol=SECOND_ABS_HARTREE_PER_ANGSTROM2, rtol=0
    )
    # The selected CUDA backend also owns the complete two-member chunk.
    batch = gpu.evaluate_batch([atoms, atoms.copy()], need_forces=True)
    for result in batch:
        assert result.provenance["execution_backend"] == "native-cpp-cuda"
        assert result.provenance["cuda_batch_width"] == 2
        assert result.forces_hartree_per_angstrom is not None
        np.testing.assert_allclose(
            result.forces_hartree_per_angstrom,
            ef.forces_hartree_per_angstrom,
            atol=FORCE_ABS_HARTREE_PER_ANGSTROM,
            rtol=0,
        )
    assert gpu.provenance["execution_backend"] == "native-cpp-cuda"


def test_switching_surface_rejects_both_second_derivatives(monkeypatch):
    atoms = _atoms("glucose")
    _, _, gpu = _providers(monkeypatch, atoms, "ace")
    params = gpu.parameters
    distance = 10 * (params.offset_radii_nm[0] + params.scaled_offset_radii_nm[1])
    atoms.positions[1] = atoms.positions[0] + np.array([distance, 0, 0])
    assert np.isfinite(gpu.evaluate(atoms, True).energy_hartree)
    with pytest.raises(ValueError, match="branch/kink"):
        gpu.hessian(atoms)
    with pytest.raises(ValueError, match="branch/kink"):
        gpu.hvp(atoms, np.ones(3 * len(atoms)))


def test_hvp_has_no_dense_workspace_and_cuda_does_not_bypass_budget(monkeypatch):
    atoms = _atoms("glucose")
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "require")
    budget = DenseTorchBudget(max_pair_graph_bytes=64 * len(atoms) ** 2)
    p = IndependentOBC2(
        atoms, atoms.get_initial_charges(), device="cuda:0", resource_budget=budget
    )
    assert np.isfinite(p.hvp(atoms, np.ones(3 * len(atoms)))).all()
    # The CPU order-2 pair estimate would fit, but CUDA needs J, C and Q too.
    with pytest.raises(RuntimeError, match="CUDA pair-graph memory budget"):
        p.hessian(atoms)


def test_strict_batches_use_cuda_and_propagate_member_errors(monkeypatch):
    atoms = _atoms("glucose")
    _, _, gpu = _providers(monkeypatch, atoms, "ace")
    moved = atoms.copy()
    moved.positions[0, 0] += 0.01
    batch = gpu.evaluate_batch([atoms, moved], True)
    for result, single in zip(batch, (atoms, moved), strict=True):
        assert result.provenance["execution_backend"] == "native-cpp-cuda"
        assert result.energy_hartree == gpu.evaluate(single).energy_hartree
        assert len(result.provenance["cuda_build"]["binary_sha256"]) == 64
    moved.positions[0] = moved.positions[1]
    with pytest.raises(ValueError, match="collision.*batch member 1"):
        gpu.evaluate_batch([atoms, moved], True)


def test_native_nonfinite_and_born_rejections_are_not_retried(monkeypatch):
    atoms = _atoms("nitralin")
    _, _, gpu = _providers(monkeypatch, atoms, "ace")
    # Finite opposing extremes overflow the internal directional difference.
    direction = np.full(3 * len(atoms), np.finfo(float).max)
    direction[0] *= -1
    with pytest.raises(ValueError, match="non-finite"):
        gpu.hvp(atoms, direction)
    # Inject an invalid device parameter in this isolated negative control.
    # A bad Born denominator must be reported ahead of downstream pair errors.
    gpu.kernel._or[0] = float("nan")
    with pytest.raises(ValueError, match="Born-radius domain"):
        gpu.evaluate(atoms, True)


def test_no_fallback_on_cuda_launch_error(monkeypatch):
    atoms = _atoms("glucose")
    _, _, gpu = _providers(monkeypatch, atoms, "ace")
    cuda = gpu.kernel._cuda
    assert cuda is not None
    monkeypatch.setattr(cuda.lib, "obc2_run", lambda *_args: 10001)
    with pytest.raises(RuntimeError, match="CUDA launch failed"):
        gpu.evaluate(atoms)


def _cuda_batch_provider(monkeypatch, atoms, nonpolar, budget=None):
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "require")
    return IndependentOBC2(
        atoms,
        atoms.get_initial_charges(),
        nonpolar=nonpolar,
        device="cuda:0",
        dtype="float64",
        resource_budget=budget or DenseTorchBudget(),
    )


def _shifted_members(atoms, count):
    rng = np.random.default_rng(20261222)
    members = []
    for _ in range(count):
        member = atoms.copy()
        member.positions += rng.normal(scale=1.0e-3, size=member.positions.shape)
        members.append(member)
    return members


def _assert_same_energy_force(actual, expected):
    assert actual.energy_hartree == expected.energy_hartree
    assert actual.components_hartree == expected.components_hartree
    assert actual.forces_hartree_per_angstrom is not None
    assert expected.forces_hartree_per_angstrom is not None
    assert actual.forces_hartree_per_angstrom.tobytes() == (
        expected.forces_hartree_per_angstrom.tobytes()
    )


@pytest.mark.parametrize("nonpolar", ["ace", "none"])
@pytest.mark.parametrize("need_forces", [False, True])
def test_cuda_batch_uses_one_abi_call_and_matches_serial_on_nondefault_stream(
    monkeypatch, nonpolar, need_forces
):
    atoms = _atoms("glucose")
    gpu = _cuda_batch_provider(monkeypatch, atoms, nonpolar)
    members = _shifted_members(atoms, 5)
    expected = [gpu.evaluate(member, need_forces) for member in members]
    cuda = gpu.kernel._cuda
    assert cuda is not None
    grouped = cuda.lib.obc2_run_batch
    calls = []

    def record_batch(*args):
        calls.append(int(args[2]))
        return grouped(*args)

    monkeypatch.setattr(cuda.lib, "obc2_run_batch", record_batch)
    monkeypatch.setattr(
        cuda.lib,
        "obc2_run",
        lambda *_args: pytest.fail("CUDA batch launched the scalar ABI"),
    )
    stream = torch.cuda.Stream(device=0)
    stream.wait_stream(torch.cuda.current_stream(0))
    with torch.cuda.stream(stream):
        actual = gpu.evaluate_batch(members, need_forces)
    stream.synchronize()

    assert calls == [5]
    assert len(actual) == len(expected)
    for observed, reference in zip(actual, expected, strict=True):
        if need_forces:
            _assert_same_energy_force(observed, reference)
        else:
            assert observed.energy_hartree == reference.energy_hartree
            assert observed.components_hartree == reference.components_hartree
            assert observed.forces_hartree_per_angstrom is None
        assert observed.provenance["execution_backend"] == "native-cpp-cuda"
        assert observed.provenance["cuda_batch_width"] == 5


@pytest.mark.parametrize("limiter", ["bytes", "work"])
def test_cuda_batch_splits_five_force_members_as_two_two_one(monkeypatch, limiter):
    atoms = _atoms("glucose")
    pairs = len(atoms) ** 2
    budget = DenseTorchBudget(
        max_pair_graph_bytes=(2 * pairs * 32 if limiter == "bytes" else 1 << 30),
        max_pair_work_units=(2 * pairs if limiter == "work" else 1 << 30),
        max_dense_hessian_bytes=1 << 30,
        max_dense_hessian_sweeps=10_000,
    )
    gpu = _cuda_batch_provider(monkeypatch, atoms, "ace", budget)
    cuda = gpu.kernel._cuda
    assert cuda is not None
    grouped = cuda.lib.obc2_run_batch
    calls = []

    def record_batch(*args):
        calls.append(int(args[2]))
        return grouped(*args)

    monkeypatch.setattr(cuda.lib, "obc2_run_batch", record_batch)
    monkeypatch.setattr(
        cuda.lib,
        "obc2_run",
        lambda *_args: pytest.fail("budgeted batch retried through scalar CUDA"),
    )
    results = gpu.evaluate_batch(_shifted_members(atoms, 5), need_forces=True)

    assert calls == [2, 2, 1]
    assert len(results) == 5
    assert [result.provenance["cuda_batch_width"] for result in results] == [
        2,
        2,
        2,
        2,
        1,
    ]


def test_cuda_batch_reports_global_member_and_stops_after_failed_chunk(monkeypatch):
    atoms = _atoms("glucose")
    pairs = len(atoms) ** 2
    budget = DenseTorchBudget(
        max_pair_graph_bytes=2 * pairs * 32,
        max_pair_work_units=1 << 30,
        max_dense_hessian_bytes=1 << 30,
        max_dense_hessian_sweeps=10_000,
    )
    gpu = _cuda_batch_provider(monkeypatch, atoms, "ace", budget)
    members = _shifted_members(atoms, 5)
    members[3].positions[0] = members[3].positions[1]
    cuda = gpu.kernel._cuda
    assert cuda is not None
    grouped = cuda.lib.obc2_run_batch
    calls = []

    def record_batch(*args):
        calls.append(int(args[2]))
        return grouped(*args)

    monkeypatch.setattr(cuda.lib, "obc2_run_batch", record_batch)
    with pytest.raises(ValueError, match=r"collision.*batch member 3"):
        gpu.evaluate_batch(members, need_forces=True)

    assert calls == [2, 2]


def test_cuda_batch_launch_error_is_not_retried(monkeypatch):
    atoms = _atoms("glucose")
    gpu = _cuda_batch_provider(monkeypatch, atoms, "none")
    cuda = gpu.kernel._cuda
    assert cuda is not None
    calls = []

    def fail_batch(*args):
        calls.append(int(args[2]))
        return 10001

    monkeypatch.setattr(cuda.lib, "obc2_run_batch", fail_batch)
    monkeypatch.setattr(
        cuda.lib,
        "obc2_run",
        lambda *_args: pytest.fail("failed batch retried through scalar CUDA"),
    )
    with pytest.raises(RuntimeError, match="CUDA batch launch failed"):
        gpu.evaluate_batch(_shifted_members(atoms, 3), need_forces=False)

    assert calls == [3]


def test_auto_below_threshold_keeps_cpu_batch(monkeypatch):
    atoms = _atoms("glucose")
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "auto")
    provider = IndependentOBC2(
        atoms, atoms.get_initial_charges(), device="cuda:0", dtype="float64"
    )
    assert provider.kernel._cuda is None
    rows = provider.evaluate_batch(_shifted_members(atoms, 3), need_forces=True)
    for row in rows:
        assert row.provenance["execution_backend"] == "native-cpp-cpu"
        assert "cuda_batch_width" not in row.provenance
        assert row.forces_hartree_per_angstrom is not None
        assert np.isfinite(row.forces_hartree_per_angstrom).all()
