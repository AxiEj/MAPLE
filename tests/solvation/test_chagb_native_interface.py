"""Public contract for an optional private native CHA single-point engine."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from maple.function.calculator.extra_correction.implicit import _cha_native, amber_chagb
from maple.function.calculator.extra_correction.implicit.amber_chagb import (
    KCAL_PER_MOL_PER_HARTREE,
    AmberToolsChaGB,
)
from maple.function.read.filereader.mol2_reader import MOL2Reader

_COMPONENTS_KCAL = (-6.25, 20.5, -18.0)


def _fake_bundle(path: Path) -> Path:
    path.mkdir()
    for name in ("gbnsr6", "pbsa", "parmchk2", "tleap"):
        executable = path / name
        executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        executable.chmod(0o755)
    return path / "gbnsr6"


def _topology_only_run(command, **kwargs):
    cwd = Path(kwargs["cwd"])
    label = Path(command[0]).name
    if label == "parmchk2":
        (cwd / "molecule.frcmod").write_text(
            "MASS\n\nBOND\n\nNONBON\n\n", encoding="utf-8"
        )
    elif label == "tleap":
        (cwd / "molecule.prmtop").write_bytes(b"prepared-native-topology")
        (cwd / "molecule.inpcrd").write_text("coordinates", encoding="utf-8")
        (cwd / "leap.log").write_text("ok", encoding="utf-8")
    else:
        raise AssertionError(f"native CHA called external energy program {label}")
    return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


class _Session:
    def __init__(self, device, calls, *, values=_COMPONENTS_KCAL, diagnostics=None):
        self.identity = {
            "device": device,
            "dtype": "float64",
            "source_sha256": _cha_native.ENGINE_SOURCE_SHA256,
        }
        self._calls = calls
        self._values = values
        self._diagnostics = diagnostics or {
            "grid_nodes": 100,
            "probes": 4,
            "boundary_count": 24,
        }

    def evaluate(self, positions):
        assert isinstance(positions, np.ndarray)
        assert positions.dtype == np.float64
        assert positions.flags.c_contiguous
        self._calls.append(positions.copy())
        return self._values, dict(self._diagnostics)


class _Engine:
    def __init__(self, *, values=_COMPONENTS_KCAL):
        self.values = values
        self.prepared = []
        self.evaluated = []

    def prepare(
        self, prmtop, atom_count, *, device, expected_charges, expected_numbers
    ):
        assert len(expected_charges) == len(expected_numbers) == atom_count
        assert prmtop == b"prepared-native-topology"
        self.prepared.append((prmtop, atom_count, device))
        return _Session(device, self.evaluated, values=self.values)


def _provider(
    water_mol2,
    tmp_path,
    monkeypatch,
    mode,
    *,
    model_device="cpu",
    values=_COMPONENTS_KCAL,
):
    atoms = MOL2Reader(str(water_mol2), charge=0, mult=1)
    executable = _fake_bundle(tmp_path / "amber-bin")
    engine = _Engine(values=values)
    monkeypatch.setenv("MAPLE_CHA_NATIVE", mode)
    monkeypatch.setattr(_cha_native, "load_engine", lambda: engine)
    monkeypatch.setattr(amber_chagb, "_run", _topology_only_run)
    provider = AmberToolsChaGB(
        atoms,
        atoms.get_initial_charges(),
        executable=str(executable),
        audit_dir=tmp_path / "audit",
        model_device=model_device,
    )
    return atoms, provider, engine


@pytest.mark.parametrize("mode", [None, "off"])
def test_unset_or_off_preserves_amber_execution(
    mode, water_mol2, tmp_path, monkeypatch
):
    atoms = MOL2Reader(str(water_mol2), charge=0, mult=1)
    executable = _fake_bundle(tmp_path / "amber-bin")
    if mode is None:
        monkeypatch.delenv("MAPLE_CHA_NATIVE", raising=False)
    else:
        monkeypatch.setenv("MAPLE_CHA_NATIVE", mode)
    monkeypatch.setattr(
        _cha_native,
        "load_engine",
        lambda: pytest.fail("disabled native CHA loaded private code"),
    )
    provider = AmberToolsChaGB(
        atoms,
        atoms.get_initial_charges(),
        executable=str(executable),
        model_device="cuda:0",
    )
    assert provider.provenance["provider"] == "ambertools"
    assert provider.provenance.get("execution_backend") != "native-cpp-cuda"


@pytest.mark.parametrize(
    ("mode", "model_device", "backend"),
    [("cpu", "cuda:0", "native-cpp-cpu"), ("cuda", "cuda:0", "native-cpp-cuda")],
)
def test_native_mode_reports_actual_backend(
    mode, model_device, backend, water_mol2, tmp_path, monkeypatch
):
    atoms, provider, engine = _provider(
        water_mol2, tmp_path, monkeypatch, mode, model_device=model_device
    )
    result = provider.evaluate(atoms)

    assert engine.prepared == [
        (b"prepared-native-topology", len(atoms), "cpu" if mode == "cpu" else "cuda:0")
    ]
    assert result.provenance["execution_backend"] == backend
    assert result.provenance["execution_device"] == (
        "cpu" if mode == "cpu" else "cuda:0"
    )
    assert result.provenance["native_identity"] == {
        "device": "cpu" if mode == "cpu" else "cuda:0",
        "dtype": "float64",
        "source_sha256": _cha_native.ENGINE_SOURCE_SHA256,
    }


def test_native_components_and_audit_are_exact(water_mol2, tmp_path, monkeypatch):
    atoms, provider, _engine = _provider(
        water_mol2, tmp_path, monkeypatch, "cpu", model_device="cpu"
    )
    result = provider.evaluate(atoms)

    polar, cavity, dispersion = _COMPONENTS_KCAL
    assert result.components_hartree == pytest.approx(
        {
            "polar": polar / KCAL_PER_MOL_PER_HARTREE,
            "nonpolar": (cavity + dispersion) / KCAL_PER_MOL_PER_HARTREE,
            "cavity": cavity / KCAL_PER_MOL_PER_HARTREE,
            "dispersion": dispersion / KCAL_PER_MOL_PER_HARTREE,
        }
    )
    assert result.energy_hartree == pytest.approx(
        sum(_COMPONENTS_KCAL) / KCAL_PER_MOL_PER_HARTREE
    )
    recorded = json.loads((tmp_path / "audit/amber-chagb.result.json").read_text())
    assert recorded["energy_hartree"] == result.energy_hartree
    assert recorded["provenance"]["native_diagnostics"] == {
        "grid_nodes": 100,
        "probes": 4,
        "boundary_count": 24,
    }


def test_topology_is_prepared_once_and_serial_and_batch_use_native_session(
    water_mol2, tmp_path, monkeypatch
):
    atoms, provider, engine = _provider(
        water_mol2, tmp_path, monkeypatch, "cpu", model_device="cpu"
    )
    first = atoms.copy()
    first.positions[0, 0] = 0.123456789
    second = atoms.copy()
    second.positions[0, 0] = 0.987654321

    serial = provider.evaluate(first)
    results = provider.evaluate_batch([first, second])

    assert len(engine.prepared) == 1
    assert len(engine.evaluated) == 3
    assert engine.evaluated[0][0, 0] == 0.1234568
    # Worker start order is free; the returned sequence is not.
    assert sorted(x[0, 0] for x in engine.evaluated[1:]) == [0.1234568, 0.9876543]
    assert (
        results[0].provenance["coordinate_input"]
        == serial.provenance["coordinate_input"]
    )
    assert (
        results[1].provenance["coordinate_input"]
        != serial.provenance["coordinate_input"]
    )
    assert [result.provenance["execution_backend"] for result in results] == [
        "native-cpp-cpu",
        "native-cpp-cpu",
    ]


@pytest.mark.parametrize("mode", ["auto", "require", "gpu0", "typo", ""])
def test_unknown_native_mode_fails_at_construction(
    mode, water_mol2, tmp_path, monkeypatch
):
    atoms = MOL2Reader(str(water_mol2), charge=0, mult=1)
    executable = _fake_bundle(tmp_path / "amber-bin")
    monkeypatch.setenv("MAPLE_CHA_NATIVE", mode)
    with pytest.raises(ValueError, match="MAPLE_CHA_NATIVE"):
        AmberToolsChaGB(
            atoms,
            atoms.get_initial_charges(),
            executable=str(executable),
            model_device="cuda:0",
        )


def test_cuda_mode_requires_cuda_model_device(water_mol2, tmp_path, monkeypatch):
    atoms = MOL2Reader(str(water_mol2), charge=0, mult=1)
    executable = _fake_bundle(tmp_path / "amber-bin")
    monkeypatch.setenv("MAPLE_CHA_NATIVE", "cuda")
    monkeypatch.setattr(_cha_native, "load_engine", lambda: _Engine())
    with pytest.raises(ValueError, match="CUDA.*device|device.*CUDA"):
        AmberToolsChaGB(
            atoms,
            atoms.get_initial_charges(),
            executable=str(executable),
            model_device="cpu",
        )


@pytest.mark.parametrize(
    ("values", "message"),
    [((np.nan, 1.0, 2.0), "finite"), ((1.0, 2.0), "three|component")],
)
def test_invalid_native_result_fails_closed(
    values, message, water_mol2, tmp_path, monkeypatch
):
    atoms, provider, _engine = _provider(
        water_mol2,
        tmp_path,
        monkeypatch,
        "cpu",
        model_device="cpu",
        values=values,
    )
    with pytest.raises((ValueError, RuntimeError), match=message):
        provider.evaluate(atoms)


def test_native_exception_propagates_without_amber_fallback(
    water_mol2, tmp_path, monkeypatch
):
    atoms, provider, _engine = _provider(
        water_mol2, tmp_path, monkeypatch, "cpu", model_device="cpu"
    )

    def fail(*args):
        raise RuntimeError("native CHA fault")

    monkeypatch.setattr(_Session, "evaluate", fail)
    with pytest.raises(RuntimeError, match="native CHA fault"):
        provider.evaluate(atoms)


@pytest.mark.parametrize("operation", ["single", "batch"])
def test_native_provider_stays_energy_only(
    operation, water_mol2, tmp_path, monkeypatch
):
    atoms, provider, _engine = _provider(
        water_mol2, tmp_path, monkeypatch, "cpu", model_device="cpu"
    )
    with pytest.raises(NotImplementedError, match="energy-only"):
        if operation == "single":
            provider.evaluate(atoms, need_forces=True)
        else:
            provider.evaluate_batch([atoms], need_forces=True)


def test_private_engine_missing_or_drifted_is_not_a_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(_cha_native.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="separately installed"):
        _cha_native.load_engine()
    from types import SimpleNamespace

    origin = tmp_path / "__init__.py"
    origin.write_text("raise AssertionError('untrusted code was imported')")
    monkeypatch.setattr(
        _cha_native.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(origin)),
    )
    with pytest.raises(RuntimeError, match="source identity"):
        _cha_native.load_engine()


def test_changed_native_topology_rejected_before_next_call(
    water_mol2, tmp_path, monkeypatch
):
    atoms, provider, engine = _provider(water_mol2, tmp_path, monkeypatch, "cpu")
    provider.evaluate(atoms)
    prepared = provider._prepared_topology
    assert prepared is not None
    prepared.prmtop.write_bytes(b"changed topology")
    with pytest.raises(RuntimeError, match="topology"):
        provider.evaluate(atoms)
    assert len(engine.evaluated) == 1


def test_unrepresentable_native_coordinates_are_not_truncated(
    water_mol2, tmp_path, monkeypatch
):
    atoms, provider, engine = _provider(water_mol2, tmp_path, monkeypatch, "cpu")
    atoms.positions[0, 0] = -1000.0
    with pytest.raises(ValueError, match="F12.7"):
        provider.evaluate(atoms)
    assert not engine.evaluated


@pytest.mark.parametrize("charge, mult, drift", [(1, 1, 0), (0, 2, 0), (0, 1, 1.0e-5)])
def test_native_neutrality_cannot_be_bypassed(
    charge, mult, drift, water_mol2, tmp_path, monkeypatch
):
    atoms = MOL2Reader(str(water_mol2), charge=charge, mult=mult)
    charges = atoms.get_initial_charges()
    charges[0] += drift
    monkeypatch.setenv("MAPLE_CHA_NATIVE", "cpu")
    with pytest.raises(ValueError, match="neutral"):
        AmberToolsChaGB(
            atoms, charges, executable=str(_fake_bundle(tmp_path / "amber-bin"))
        )


def test_matching_disk_does_not_authorize_stale_loaded_code(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    origin = tmp_path / "__init__.py"
    source = b'NATIVE_RELEASE = "release"\n'
    origin.write_bytes(source)
    disk = hashlib.sha256(
        b"__init__.py\0" + hashlib.sha256(source).digest()
    ).hexdigest()
    monkeypatch.setattr(_cha_native, "ENGINE_SOURCE_SHA256", disk)
    monkeypatch.setattr(
        _cha_native.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(origin)),
    )
    old = SimpleNamespace(IMPORT_FINGERPRINT="stale", NATIVE_RELEASE="older")
    monkeypatch.setattr(_cha_native.importlib, "import_module", lambda name: old)
    with pytest.raises(RuntimeError, match="Stale"):
        _cha_native.load_engine()
    old.IMPORT_FINGERPRINT = disk
    with pytest.raises(RuntimeError, match="Stale"):
        _cha_native.load_engine()


def test_native_parallel_results_and_shared_audit_follow_request_order(
    water_mol2, tmp_path, monkeypatch
):
    import threading

    atoms, provider, engine = _provider(water_mol2, tmp_path, monkeypatch, "cpu")
    frames = []
    for marker in (0.0, 0.1111111, 0.2222222):
        frame = atoms.copy()
        frame.positions[0, 0] = marker
        frames.append(frame)

    gate = threading.Event()
    original = _Session.evaluate

    def finish_second_before_first(self, positions):
        marker = float(positions[0, 0])
        if marker == 0.0:
            assert gate.wait(timeout=5)
        values, diagnostics = original(self, positions)
        if marker == 0.1111111:
            gate.set()
        return (values[0] + marker, *values[1:]), diagnostics

    monkeypatch.setattr(_Session, "evaluate", finish_second_before_first)
    parallel = provider.evaluate_batch(frames)
    order = [float(x[0, 0]) for x in engine.evaluated]
    assert order.index(0.1111111) < order.index(0.0)
    recorded = json.loads((tmp_path / "audit/amber-chagb.result.json").read_text())
    assert (
        recorded["provenance"]["coordinate_input"]
        == parallel[-1].provenance["coordinate_input"]
    )

    serial = [provider.evaluate(frame) for frame in frames]
    assert [r.energy_hartree for r in parallel] == [r.energy_hartree for r in serial]


def test_native_parallel_failure_leaves_later_audit_directories_empty(
    water_mol2, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    atoms, provider, _ = _provider(water_mol2, tmp_path, monkeypatch, "cpu")
    contexts = []
    for index in range(3):
        directory = tmp_path / str(index)
        directory.mkdir()
        contexts.append(SimpleNamespace(path=directory))
    frames = []
    for marker in (0.0, 0.1111111, 0.2222222):
        frame = atoms.copy()
        frame.positions[0, 0] = marker
        frames.append(frame.positions)
    original = _Session.evaluate

    def fail_second(self, positions):
        if float(positions[0, 0]) == 0.1111111:
            raise ValueError("member 1 failed")
        return original(self, positions)

    monkeypatch.setattr(_Session, "evaluate", fail_second)
    with pytest.raises(ValueError, match="member 1 failed"):
        provider.evaluate_coordinate_batch(
            frames, audit_contexts=contexts, max_workers=2
        )

    assert (contexts[0].path / "amber-chagb.result.json").is_file()
    assert not (contexts[1].path / "amber-chagb.result.json").exists()
    assert not list(contexts[2].path.iterdir())


def test_native_parallel_stops_queued_work_after_known_failure(
    water_mol2, tmp_path, monkeypatch
):
    import threading

    atoms, provider, engine = _provider(water_mol2, tmp_path, monkeypatch, "cpu")
    frames = []
    for marker in (0.0, 0.1111111, 0.2222222, 0.3333333):
        frame = atoms.copy()
        frame.positions[0, 0] = marker
        frames.append(frame.positions)
    second_started = threading.Event()
    original = _Session.evaluate

    def fail_first_after_second_starts(self, positions):
        marker = float(positions[0, 0])
        if marker == 0.0:
            assert second_started.wait(timeout=5)
            raise RuntimeError("member 0 failed")
        if marker == 0.1111111:
            second_started.set()
        return original(self, positions)

    monkeypatch.setattr(_Session, "evaluate", fail_first_after_second_starts)
    with pytest.raises(RuntimeError, match="member 0 failed"):
        provider.evaluate_coordinate_batch(frames, max_workers=2)

    assert [float(x[0, 0]) for x in engine.evaluated] == [0.1111111]


def test_removed_grouped_interfaces_are_not_exposed():
    import inspect

    coordinate_parameters = inspect.signature(
        AmberToolsChaGB.evaluate_coordinate_batch
    ).parameters
    atoms_parameters = inspect.signature(AmberToolsChaGB.evaluate_batch).parameters

    assert "grouped" not in coordinate_parameters
    assert "grouped" not in atoms_parameters
    assert not hasattr(AmberToolsChaGB, "evaluate_molecule_batch")
    assert not hasattr(_cha_native.Session, "evaluate_many")


def test_failed_log_copy_does_not_mask_energy_failure(water_mol2, tmp_path, monkeypatch):
    atoms, provider, _ = _provider(water_mol2, tmp_path, monkeypatch, "cpu")

    def fail_energy(self, positions):
        raise ValueError("invalid surface")

    def fail_copy(work, audit_dir):
        raise OSError("audit device full")

    monkeypatch.setattr(_Session, "evaluate", fail_energy)
    monkeypatch.setattr(provider, "_copy_run_logs", fail_copy)
    try:
        with pytest.raises(ValueError, match="invalid surface") as error:
            provider.evaluate_batch([atoms, atoms])
        assert isinstance(error.value.__cause__, OSError)
        assert str(error.value.__cause__) == "audit device full"
    finally:
        provider.close()
