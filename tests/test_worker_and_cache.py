# -*- coding: utf-8 -*-
"""Tests for persistent MapleWorker, `maple batch`/`maple worker` CLI, and safe calculator caching."""
from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from ase import Atoms
from ase.build import molecule

from maple.function.calculator.set_calculator import (
    SetCalculator,
    clear_calculator_cache,
    get_calculator_cache_stats,
)
from maple.function.engine import engine
from maple.function.worker import MapleWorker, load_job_list, parse_job_line


def _write_aimnet2_sp_inp(path: Path, atoms: Atoms, device: str = "cpu", charge: int = 0, mult: int = 1) -> Path:
    lines = [
        "#model=aimnet2",
        f"#device={device}",
        "#sp",
        "",
        f"{charge} {mult}",
    ]
    for sym, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
        lines.append(f"{sym:2s}  {x:14.8f}  {y:14.8f}  {z:14.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _extract_energy(out_path: Path) -> float:
    text = out_path.read_text(encoding="utf-8")
    m = re.search(r"Energy:\s*([+-]?\d+\.\d+)", text)
    assert m is not None, f"Could not find Energy in {out_path}:\n{text[-500:]}"
    return float(m.group(1))


def test_parse_job_line_and_load_job_list(tmp_path):
    assert parse_job_line("") is None
    assert parse_job_line("   # comment") is None
    assert parse_job_line("mol1.inp") == ("mol1.inp", None)
    assert parse_job_line("mol1.inp out1.out") == ("mol1.inp", "out1.out")
    with pytest.raises(ValueError):
        parse_job_line("a.inp b.out extra.txt")

    lst = tmp_path / "jobs.txt"
    lst.write_text("# header\n\n a.inp \n b.inp custom.out \n", encoding="utf-8")
    assert load_job_list(str(lst)) == [("a.inp", None), ("b.inp", "custom.out")]


def test_calculator_cache_hits_resets_state_and_keys_options(tmp_path, monkeypatch):
    clear_calculator_cache()
    created = []

    class DummyCalc:
        SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
        SUPPORTS_CHARGE_MULT = True
        SUPPORTS_PBC = False
        CHECKPOINT_FILENAME = None
        REQUIRES_LOCAL_MODEL_FILE = False
        OPTION_KEYS = ("lr",)

        @classmethod
        def build_kwargs_from_options(cls, model, options, *, resolved_model_path=None):
            return {"lr": options.get("lr", "auto")}

        def __init__(self, device, model, implicit="none", solvent="none", lr="auto"):
            self.device = device
            self.model = model
            self.lr = lr
            self.hessian = "analytic"
            self.results = {"energy": -1.23}
            self.atoms = molecule("H2O")
            self.hessian_fallbacks = 3
            self._static_cache = ("stale",)
            created.append(self)

    monkeypatch.setattr(SetCalculator, "_discover_calculator_class", lambda self, name: DummyCalc)

    out1 = str(tmp_path / "o1.out")
    out2 = str(tmp_path / "o2.out")
    out3 = str(tmp_path / "o3.out")
    a = molecule("H2O")

    c1 = SetCalculator("cpu", "dummy", out1, atoms=a, model_options={"lr": "auto"}, reuse_cache=True).set_calculator()
    c1.results = {"energy": -99.0}
    c1.atoms = a
    c1.hessian_fallbacks = 2

    c2 = SetCalculator("cpu", "dummy", out2, atoms=a, model_options={"lr": "auto"}, reuse_cache=True).set_calculator()
    assert c2 is c1
    assert c2.results == {}
    assert c2.atoms is None
    assert c2.hessian_fallbacks == 0
    assert c2._static_cache is None
    assert len(created) == 1

    # Different option must miss cache
    c3 = SetCalculator("cpu", "dummy", out3, atoms=a, model_options={"lr": "dsf"}, reuse_cache=True).set_calculator()
    assert c3 is not c1
    assert len(created) == 2

    stats = get_calculator_cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 2
    clear_calculator_cache()
    assert get_calculator_cache_stats()["size"] == 0


def test_calculator_cache_isolates_composition_locked_keys(tmp_path):
    a_h2o = molecule("H2O")
    a_ch4 = molecule("CH4")
    a_h2o_chg = molecule("H2O")
    a_h2o_chg.info["charge"] = 1
    a_h2o_chg.info["mult"] = 2

    class FakeUMA:
        pass
    FakeUMA.__name__ = "UMACalculator"

    sc1 = SetCalculator("cuda", "uma", str(tmp_path / "1.out"), atoms=a_h2o, model_options={"inference": "turbo"}, reuse_cache=True)
    sc2 = SetCalculator("cuda", "uma", str(tmp_path / "2.out"), atoms=a_ch4, model_options={"inference": "turbo"}, reuse_cache=True)
    sc3 = SetCalculator("cuda", "uma", str(tmp_path / "3.out"), atoms=a_h2o_chg, model_options={"inference": "turbo"}, reuse_cache=True)
    sc4 = SetCalculator("cuda", "uma", str(tmp_path / "4.out"), atoms=a_h2o.copy(), model_options={"inference": "turbo"}, reuse_cache=True)

    k1 = sc1._make_cache_key(FakeUMA, "uma", {"inference": "turbo"}, {}, False)
    k2 = sc2._make_cache_key(FakeUMA, "uma", {"inference": "turbo"}, {}, False)
    k3 = sc3._make_cache_key(FakeUMA, "uma", {"inference": "turbo"}, {}, False)
    k4 = sc4._make_cache_key(FakeUMA, "uma", {"inference": "turbo"}, {}, False)
    assert k1 != k2
    assert k1 != k3
    assert k1 == k4


def test_anysolv_provenance_logged_on_cache_hit(tmp_path, monkeypatch):
    clear_calculator_cache()

    class DummyGasCalc:
        SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
        SUPPORTS_CHARGE_MULT = True
        SUPPORTS_PBC = False
        CHECKPOINT_FILENAME = None
        REQUIRES_LOCAL_MODEL_FILE = False
        OPTION_KEYS = ()

        @classmethod
        def build_kwargs_from_options(cls, model, options, *, resolved_model_path=None):
            return {}

        def __init__(self, device, model, implicit="none", solvent="none"):
            self.device = device
            self.results = {}
            self.atoms = None
            self.additive_correction = None

        def bind_additive_correction(self, corr):
            self.additive_correction = corr

    fake_src = tmp_path / "anysolv_src"
    fake_src.mkdir()
    fake_ckpt = tmp_path / "model_moe.pt"
    fake_ckpt.write_bytes(b"fake-ckpt")

    class FakeCorr:
        def __init__(self, solvent, source_root, model_path=None, device="cpu", hessian_chunk=None, tf32=False):
            self.solvent = solvent
            self.provenance = {
                "correction": "anysolv-quaternion-fp32",
                "solvent": solvent,
                "anysolv_checkpoint": str(fake_ckpt),
                "anysolv_checkpoint_sha256": "0" * 64,
                "anysolv_source_root": str(fake_src),
                "anysolv_source_revision": "a4fa252e9030e8b58f034d5af5b66f04d292fe7d",
                "device": device,
                "model_dtype": "float32 (TF32 off)",
                "hessian_rows": "one reverse pass per row",
                "composition_dtype": "float64",
            }

    import maple.function.calculator.extra_correction.anysolv as anysolv_mod
    monkeypatch.setattr(SetCalculator, "_discover_calculator_class", lambda self, name: DummyGasCalc)
    monkeypatch.setattr(anysolv_mod, "AnySolvCorrection", FakeCorr)

    solv_opts = {"experimental": True, "source_root": str(fake_src), "model_path": str(fake_ckpt)}
    out1 = tmp_path / "job1.out"
    out2 = tmp_path / "job2.out"
    a = molecule("H2O")

    c1 = SetCalculator("cpu", "dummy", str(out1), atoms=a, implicit="anysolv", solvent="methanol",
                       solvation_options=solv_opts, reuse_cache=True).set_calculator()
    c2 = SetCalculator("cpu", "dummy", str(out2), atoms=a, implicit="anysolv", solvent="methanol",
                       solvation_options=solv_opts, reuse_cache=True).set_calculator()
    assert c2 is c1
    for p in (out1, out2):
        txt = p.read_text(encoding="utf-8")
        assert "[EXPERIMENTAL] Implicit solvation: gas model + AnySolv (additive)" in txt
        assert "AnySolv(methanol)" in txt
    clear_calculator_cache()


def test_worker_batch_exact_match_and_error_isolation(tmp_path):
    """Real AIMNet2 multi-job batch matches standalone runs exactly and isolates failing jobs."""
    clear_calculator_cache()
    m1 = molecule("H2O")
    m2 = molecule("CH4")
    m3 = molecule("NH3")

    inp1 = _write_aimnet2_sp_inp(tmp_path / "m1.inp", m1, device="cpu")
    inp2 = _write_aimnet2_sp_inp(tmp_path / "m2.inp", m2, device="cpu")
    inp3 = _write_aimnet2_sp_inp(tmp_path / "m3.inp", m3, device="cpu")
    missing = tmp_path / "does_not_exist.inp"

    # Reference standalone runs (no cache)
    ref_e = {}
    for name, inp in (("m1", inp1), ("m2", inp2), ("m3", inp3)):
        out_ref = tmp_path / f"{name}_ref.out"
        engine()(str(inp), str(out_ref), reuse_calculator=False)
        ref_e[name] = _extract_energy(out_ref)

    # Persistent batch run with an injected error job in the middle
    worker = MapleWorker(cache_calculators=True)
    buf = io.StringIO()
    results = worker.run_batch(
        [
            (str(inp1), str(tmp_path / "m1_batch.out")),
            (str(missing), str(tmp_path / "missing.out")),
            (str(inp2), str(tmp_path / "m2_batch.out")),
            (str(inp3), str(tmp_path / "m3_batch.out")),
        ],
        fail_fast=False,
        stream=buf,
    )
    assert [r.ok for r in results] == [True, False, True, True]
    assert get_calculator_cache_stats()["hits"] == 2
    assert get_calculator_cache_stats()["misses"] == 1

    # Exact energy match & clean isolated timing summary in every output
    for name in ("m1", "m2", "m3"):
        out_b = tmp_path / f"{name}_batch.out"
        assert _extract_energy(out_b) == pytest.approx(ref_e[name], abs=1e-10)
        txt = out_b.read_text(encoding="utf-8")
        assert txt.count("TIMING SUMMARY") == 1

    # Test fail_fast stops on error
    res_ff = worker.run_batch(
        [(str(missing), str(tmp_path / "ff1.out")), (str(inp1), str(tmp_path / "ff2.out"))],
        fail_fast=True,
        stream=io.StringIO(),
    )
    assert len(res_ff) == 1 and not res_ff[0].ok

    # Test persistent stdin/stdout stream protocol
    stdin = io.StringIO(
        f"PING\n"
        f"{inp1} {tmp_path / 'stream1.out'}\n"
        f"STATS\n"
        f"CLEAR_CACHE\n"
        f"STATS\n"
        f"QUIT\n"
    )
    stdout = io.StringIO()
    rc = worker.serve_stream(stdin=stdin, stdout=stdout)
    assert rc == 0
    lines = [ln.strip() for ln in stdout.getvalue().splitlines() if ln.strip()]
    assert lines[0] == "PONG"
    assert lines[1].startswith("OK ")
    assert "hits=3" in lines[2]
    assert lines[3] == "CLEARED"
    assert "size=0 hits=0 misses=0" in lines[4]
    assert lines[5] == "BYE"
    assert _extract_energy(tmp_path / "stream1.out") == pytest.approx(ref_e["m1"], abs=1e-10)
    worker.close()


def test_anysolv_rechecks_replaced_files_at_same_path(tmp_path, monkeypatch):
    """No real models: stop just after validation and replace each pinned input."""
    from maple.function.calculator.extra_correction import anysolv as module

    src = tmp_path / "__init__.py"
    ckpt = tmp_path / "model.pt"
    src.write_bytes(b"source")
    ckpt.write_bytes(b"weights")
    monkeypatch.setattr(module, "ANYSOLV_SOURCE_SHA256", {src.name: module._sha256(src)})
    monkeypatch.setattr(module, "ANYSOLV_CHECKPOINT_SHA256", module._sha256(ckpt))

    def stop(root):
        raise ImportError("validated")

    monkeypatch.setattr(module, "_import_source", stop)
    with pytest.raises(ImportError, match="validated"):
        module.AnySolvCorrection("water", tmp_path, ckpt)
    for path in [ckpt, src]:
        original = path.read_bytes()
        path.write_bytes(b"x" * len(original))
        with pytest.raises(ValueError, match="does not match"):
            module.AnySolvCorrection("water", tmp_path, ckpt)
        path.write_bytes(original)


def test_old_unchanged_checkpoint_is_not_read_twice(tmp_path, monkeypatch):
    import time
    from maple.function.calculator.extra_correction import anysolv as module

    asset = tmp_path / "weights"
    asset.write_bytes(b"pinned")
    later = time.time_ns() + 10_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: later)
    digest = module._sha256(asset)
    original = Path.open

    def no_read(path, *args, **kwargs):
        if path == asset:
            pytest.fail("reread an unchanged checkpoint")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", no_read)
        assert module._sha256(asset) == digest
    other = tmp_path / "new"
    other.write_bytes(b"edited")
    other.replace(asset)
    assert module._sha256(asset) != digest


def test_anysolv_gas_checkpoint_bytes_participate_in_cache_identity(tmp_path):
    gas = tmp_path / "uma.pt"
    gas.write_bytes(b"checkpoint-one")
    owner = SetCalculator(
        "cpu", "uma", str(tmp_path / "job.out"), atoms=molecule("H2O"),
        implicit="anysolv", solvent="water", solvation_options={"source_root": str(tmp_path)},
    )

    def key():
        return owner._make_cache_key(
            Atoms, "uma", {"checkpoint_path": str(gas)}, {"checkpoint_path": str(gas)}, True
        )

    before = key()
    gas.write_bytes(b"checkpoint-two")
    assert before != key()


def test_anysolv_provenance_rejects_replaced_assets(tmp_path, monkeypatch):
    from maple.function.calculator.extra_correction import anysolv

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"model")
    monkeypatch.setattr(anysolv, "ANYSOLV_SOURCE_SHA256", {})
    monkeypatch.setattr(anysolv, "ANYSOLV_CHECKPOINT_SHA256", anysolv._sha256(checkpoint))
    correction = object.__new__(anysolv.AnySolvCorrection)
    correction.source_root = tmp_path
    correction.checkpoint = checkpoint
    correction.device = "cpu"
    correction.tf32 = False
    correction.hessian_chunk = 1
    correction.execution_mode = "general"
    correction.solvent = "water"
    correction.reset_job_state()
    assert correction.provenance["anysolv_checkpoint_sha256"] == anysolv._sha256(checkpoint)
    checkpoint.write_bytes(b"drift")
    with pytest.raises(ValueError, match="checkpoint SHA256"):
        _ = correction.provenance


def test_multicalculator_batches_isolate_process_precision(monkeypatch):
    import numpy as np
    import threading
    from types import SimpleNamespace
    from maple.function.calculator import _batch
    from maple.function.calculator.extra_correction.anysolv import AnySolvCorrection

    owner = threading.get_ident()
    workers = []
    gas = SimpleNamespace(additive_correction=None)
    solvent = SimpleNamespace(additive_correction=object.__new__(AnySolvCorrection))

    def evaluate(calc, members, properties, batch_size):
        workers.append(threading.get_ident())
        return {"energy": np.asarray([float(len(member)) for member in members])}

    monkeypatch.setattr(_batch, "calculate_batch", evaluate)
    atoms = [molecule("H2O"), molecule("CH4")]
    result = _batch.calculate_batch_multi_gpu([gas, solvent], atoms)
    assert result["energy"].tolist() == [3.0, 5.0]
    assert workers == [owner, owner]
    workers.clear()
    _batch.calculate_batch_multi_gpu([gas, SimpleNamespace(additive_correction=None)], atoms)
    assert len(workers) == 2 and owner not in workers
