"""Independent behavioral acceptance probes for the SP collection boundary repair.

Synthetic-only.  These tests never load a pretrained model or perform a real model
forward.  MAPLE_REPO_ROOT may point at a checkout; otherwise the exact cwd is used.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import textwrap
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from ase import Atoms


ROOT = Path(os.environ.get("MAPLE_REPO_ROOT", os.getcwd())).resolve()
assert ROOT == Path.cwd().resolve(), "run from the exact repository root"
BASE = Path(
    "/mnt/c/Users/29860/.codex-artifacts/"
    "maple-route2-full-acceptance-20261108/boundary-repair-base"
)


def _existing_scaffold():
    path = ROOT / "tests/route2_vnext/test_v4_sp_collection.py"
    spec = importlib.util.spec_from_file_location("_boundary_scaffold", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_runtime(tmp_path, monkeypatch, count=1):
    scaffold = _existing_scaffold()
    frames = scaffold._frames(count)
    runtime = scaffold._runtime(tmp_path, frames)
    state = {"forwards": 0}
    runtime.authority = scaffold._authority(monkeypatch, state)
    point = scaffold.SinglePoint(
        str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}
    )
    return scaffold, frames, runtime, state, point


def test_public_set_calculator_sink_failure_is_once_and_preserves_exception(tmp_path):
    from maple.function.calculator.set_calculator import SetCalculator

    original = LookupError("original construction failure")
    sink_error = OSError("owned sink failed")
    calls = []

    def sink(text):
        calls.append(text)
        raise sink_error

    calculator = SetCalculator("cpu", "macepolm", str(tmp_path / "foreign"), log_sink=sink)

    def fail_build(self):
        raise original

    calculator._build_calculator = MethodType(fail_build, calculator)
    with pytest.raises(OSError) as captured:
        calculator.set_calculator()
    assert captured.value is sink_error
    assert len(calls) == 1
    assert "LookupError: original construction failure" in calls[0]
    assert not (tmp_path / "foreign").exists()


def test_legacy_log_info_second_write_failure_keeps_first_line_and_propagates(monkeypatch):
    from maple.function.calculator.set_calculator import SetCalculator

    writes = []

    class Handle:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def write(self, text):
            writes.append(text)
            if len(writes) == 2:
                raise OSError("second legacy write failed")

    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: Handle())
    calculator = SetCalculator("cpu", "macepolm", "legacy.log")
    with pytest.raises(OSError, match="second legacy write failed"):
        calculator.log_info(["first\n", "second\n", "third\n"])
    assert writes == ["first\n", "second\n"]


def test_adapter_configuration_drift_rejects_all_frames_before_build_or_forward(
    tmp_path, monkeypatch
):
    import maple.function.calculator.route2._mace_polar_torch_calculator as calcmod
    from maple.function.dispatcher.sp.collection import SPCollectionFailure, run_sp_collection

    actual_preflight = calcmod.RegisteredSPCollectionCalculatorFactory.preflight
    scaffold = _existing_scaffold()
    frames = []
    for index in range(4):
        frame = Atoms(
            "OHH",
            positions=[[0, 0, index], [0.96, 0, index], [-0.24, 0.93, index]],
            info={"charge": 0, "mult": 1, "index": index},
        )
        frames.append(frame)
    runtime = scaffold._runtime(tmp_path, frames)
    state = {"forwards": 0}
    point = scaffold.SinglePoint(
        str(tmp_path / "unused"), frames, {"mode": "collection", "verbose": 1}
    )
    calls = {"expected": 0, "build": 0}

    class PESFactory:
        def expected_configuration(self, symbols):
            calls["expected"] += 1
            raise RuntimeError("adapter configuration drift")

    authority = object.__new__(calcmod.RegisteredSPCollectionCalculatorFactory)
    object.__setattr__(authority, "_pes_factory", PESFactory())
    object.__setattr__(authority, "record", SimpleNamespace(
        profile="pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4",
        solvent="water", scalar_contract_id="scalar", device="cpu",
        dtype="float32", provider_id="provider", model_provider_id="model-provider",
        model_profile_id="model-profile", model_configuration_sha256="a" * 64,
        checkpoint_sha256="b" * 64, source_configuration_epoch="epoch",
    ))
    object.__setattr__(authority, "_registration_token",
                       calcmod._REGISTERED_COLLECTION_CALCULATOR_FACTORY_TOKEN)

    def forbidden_build(atoms):
        calls["build"] += 1
        raise AssertionError("global drift must not build a child")

    monkeypatch.setattr(
        calcmod.RegisteredSPCollectionCalculatorFactory, "preflight", actual_preflight
    )
    monkeypatch.setattr(
        calcmod.RegisteredSPCollectionCalculatorFactory,
        "build",
        lambda self, atoms: forbidden_build(atoms),
    )
    runtime.authority = authority
    with pytest.raises(SPCollectionFailure) as captured:
        run_sp_collection(runtime, point)
    assert captured.value.outcome.counts == (4, 0, 0, 0, 4)
    assert captured.value.outcome.model_forward_count == state["forwards"] == 0
    assert calls == {"expected": 1, "build": 0}
    assert all(frame.calc is None for frame in frames)


def test_missing_input_preserves_foreign_output_and_publishes_legacy_error(tmp_path):
    from maple.function.read.input_reader import InputReader

    output = tmp_path / "missing.out"
    output.write_text("foreign prior run\n")
    with pytest.raises(OSError):
        InputReader()(str(tmp_path / "missing.inp"), str(output))
    backup = tmp_path / "#missing.out.1#"
    assert backup.read_text() == "foreign prior run\n"
    text = output.read_text()
    assert "M   A   P   L   E" in text
    assert "ERROR:" in text
    assert "foreign prior run" not in text


def test_malformed_legacy_sp_emits_banner_and_error_without_parse_transcript(tmp_path):
    from maple.function.read.input_reader import InputReader

    source = tmp_path / "bad.inp"
    source.write_text("#sp(verbose=2)\n0 1\nNOT_COORDINATES\n")
    output = tmp_path / "bad.out"
    with pytest.raises(ValueError):
        InputReader()(str(source), str(output))
    text = output.read_text()
    assert "M   A   P   L   E" in text and "ERROR:" in text
    assert "Settings Parsing" not in text
    assert "Task information" not in text


@pytest.mark.parametrize("fp32,device", [(True, "cpu"), (False, "cpu"), (True, "cuda:7")])
def test_canonical_fingerprint_matches_frozen_payload_and_real_sha(
    monkeypatch, fp32, device
):
    import maple.solvation.experimental.mace_polar_torch as current

    source = (BASE / "mace_polar_torch.py").read_text()
    node = next(n for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.FunctionDef) and n.name == "_current_configuration_hash")
    segment = ast.get_source_segment(source, node)
    assert segment
    captured = []

    def oracle_sha(payload):
        captured.append(payload)
        return hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()).hexdigest()

    controlled = "9" * 64
    namespace = {
        "Path": Path, "_sha": oracle_sha,
        "source_files_sha256": lambda paths: controlled,
        "mace_polar_learned_source_embedding_matrix":
            lambda: np.array([[1.0, 2.0], [3.0, 4.0]]),
        "_SOURCE_CHARGE_ATOL_E": current._SOURCE_CHARGE_ATOL_E,
        "_HESSIAN_PARITY_BUDGET_EV_A2": current._HESSIAN_PARITY_BUDGET_EV_A2,
        "_SECOND_ORDER_CONTINUUM_LIMIT_BYTES": current._SECOND_ORDER_CONTINUUM_LIMIT_BYTES,
        "_MODEL_RUNTIME_RESERVE_BYTES": current._MODEL_RUNTIME_RESERVE_BYTES,
        "_CUDA_MODEL_RUNTIME_RESERVE_BYTES": current._CUDA_MODEL_RUNTIME_RESERVE_BYTES,
        "__file__": current.__file__,
    }
    exec(textwrap.dedent(segment), namespace)
    components = ("1" * 64, "2" * 64, "3" * 64)
    old = SimpleNamespace(
        provider_id="provider", scalar_contract_id="scalar", profile_id="profile",
        symbols=("O", "H", "H"), solvent="water", device=device, _fp32=fp32,
        _testing=False, _current_component_hashes=lambda: components,
    )
    old_sha = namespace["_current_configuration_hash"](old)
    monkeypatch.setattr(current, "source_files_sha256", lambda paths: controlled)
    monkeypatch.setattr(current, "mace_polar_learned_source_embedding_matrix",
                        lambda: np.array([[1.0, 2.0], [3.0, 4.0]]))
    new_sha = current.mace_polar_torch_configuration_fingerprint(
        provider_id=old.provider_id, scalar_contract_id=old.scalar_contract_id,
        profile_id=old.profile_id, symbols=old.symbols, solvent=old.solvent,
        device=old.device, fp32=old._fp32, component_hashes=components,
        testing=old._testing,
    )
    expected_real_sha = hashlib.sha256(json.dumps(
        captured[0], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    assert len(captured) == 1
    assert new_sha == old_sha == expected_real_sha


def test_green_outcome_has_three_v3_receipts_and_disk_has_no_terminal_flags(
    tmp_path, monkeypatch
):
    from maple.function.dispatcher.sp.collection import run_sp_collection

    _, _, runtime, state, point = _synthetic_runtime(tmp_path, monkeypatch, 4)
    outcome = run_sp_collection(runtime, point)
    api = outcome.to_api_record()
    assert state["forwards"] == 4
    assert api["completed"] is api["task_success"] is True
    assert set(api["receipts"]) == {"frames", "log", "status"}
    assert all(set(receipt) == {
        "artifact", "path", "device", "inode", "sha256", "byte_count",
        "record_count", "record_count_semantics",
    } for receipt in api["receipts"].values())
    status = json.loads(Path(runtime.spec.status_path).read_text())
    assert status["schema"] == "maple-route2-sp-collection-artifact-v3"
    assert "task_success" not in status and "completed" not in status


def test_persistence_failure_retains_receipt_orders_issues_and_closes_once(
    tmp_path, monkeypatch
):
    import maple.function.dispatcher.sp.collection as collection

    _, _, runtime, _, point = _synthetic_runtime(tmp_path, monkeypatch, 1)
    log_fd = runtime.output_owner._log_fd
    status_fd = runtime.output_owner._status_fd
    real_close = os.close
    closes = []

    def injected_close(fd):
        closes.append(fd)
        if fd == log_fd:
            raise OSError("log close fault")
        if fd == status_fd:
            raise OSError("status cleanup fault")
        return real_close(fd)

    monkeypatch.setattr(collection.os, "close", injected_close)
    with pytest.raises(collection.SPCollectionFailure) as captured:
        collection.run_sp_collection(runtime, point)
    outcome = captured.value.outcome
    assert outcome.frame_receipt is not None
    assert outcome.frame_receipt.record_count == 1
    assert [(i.sequence, i.artifact, i.operation) for i in outcome.persistence_issues] == [
        (0, "log", "close"), (1, "status", "cleanup_close")
    ]
    assert closes.count(log_fd) == closes.count(status_fd) == 1


@pytest.mark.parametrize("artifact", ["log", "status"])
def test_log_and_status_write_faults_retain_all_prior_verified_receipts(
    tmp_path, monkeypatch, artifact
):
    import maple.function.dispatcher.sp.collection as collection

    _, _, runtime, _, point = _synthetic_runtime(tmp_path, monkeypatch, 1)
    target = getattr(runtime.output_owner, f"_{artifact}_fd")
    real_write = collection._write_all

    def fail_target(descriptor, data):
        if descriptor == target:
            raise OSError(f"injected {artifact} write fault")
        return real_write(descriptor, data)

    monkeypatch.setattr(collection, "_write_all", fail_target)
    with pytest.raises(collection.SPCollectionFailure) as captured:
        collection.run_sp_collection(runtime, point)
    outcome = captured.value.outcome
    assert [(issue.artifact, issue.operation) for issue in outcome.persistence_issues] == [
        (artifact, "write")
    ]
    assert outcome.frame_receipt is not None
    assert (outcome.log_receipt is not None) is (artifact == "status")
    assert outcome.status_receipt is None
    assert all(getattr(runtime.output_owner, f"_{name}_fd") == -1
               for name in ("frames", "log", "status"))


def test_invalid_json_readback_is_typed_and_closes_all_descriptors_once(
    tmp_path, monkeypatch
):
    import maple.function.dispatcher.sp.collection as collection

    _, _, runtime, _, point = _synthetic_runtime(tmp_path, monkeypatch, 1)
    owned = {runtime.output_owner._log_fd, runtime.output_owner._frames_fd,
             runtime.output_owner._status_fd}
    real_loads, real_close = collection.json.loads, collection.os.close
    closes = []

    def invalid_frames(value, *args, **kwargs):
        if isinstance(value, (bytes, bytearray)) and b'"frame_id"' in value:
            raise json.JSONDecodeError("injected invalid JSON", "x", 0)
        return real_loads(value, *args, **kwargs)

    def track_close(fd):
        closes.append(fd)
        return real_close(fd)

    monkeypatch.setattr(collection.json, "loads", invalid_frames)
    monkeypatch.setattr(collection.os, "close", track_close)
    monkeypatch.setattr(
        collection,
        "_readback_owned",
        lambda path, device, inode: Path(path).read_bytes(),
    )
    with pytest.raises(collection.SPCollectionFailure) as captured:
        collection.run_sp_collection(runtime, point)
    assert [(i.artifact, i.operation) for i in captured.value.outcome.persistence_issues] == [
        ("frames", "parse")
    ]
    assert all(closes.count(fd) == 1 for fd in owned)


@pytest.mark.parametrize("succeeds,expected_exit", [(True, None), (False, 1)])
def test_public_cli_uses_process_outcome_not_disk_flags(
    tmp_path, monkeypatch, succeeds, expected_exit, capsys
):
    from maple import main as cli
    import maple.function.engine as engine_module
    from maple.function.dispatcher.sp.collection import SPCollectionFailure, SPCollectionOutcome

    source = tmp_path / "job.inp"
    source.write_text("synthetic fake backend only\n")
    output = tmp_path / "job.out"

    def fake_call(self, input_path, output_path):
        if succeeds:
            return object()
        outcome = SPCollectionOutcome(
            1, 0, 0, 0, 1, 0, "a" * 64, ("not_attempted",), False,
            "persistence_failure", None, None, None, (),
        )
        output.write_text(json.dumps(outcome.to_status_record()))
        raise SPCollectionFailure("synthetic persistence fault", outcome)

    monkeypatch.setattr(engine_module.engine, "__call__", fake_call)
    monkeypatch.setattr(cli.sys, "argv", ["maple", str(source), str(output)])
    if expected_exit is None:
        cli.main()
    else:
        with pytest.raises(SystemExit) as captured:
            cli.main()
        assert captured.value.code == expected_exit
        disk = json.loads(output.read_text())
        assert "task_success" not in disk and "completed" not in disk
