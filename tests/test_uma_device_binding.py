"""Device selection must agree between MAPLE, FAIR-Chem, and AnySolv."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from fairchem.core.common.distutils import CURRENT_DEVICE_TYPE_STR, get_device_for_local_rank

from maple.function.calculator.set_calculator import SetCalculator
from maple.function.calculator.uma import _uma_calculator as uma
from maple.function.calculator.uma._uma_calculator import UMACalculator


@pytest.fixture
def devices(monkeypatch):
    """Exercise FAIR-Chem's real local-rank resolver without requiring three GPUs."""
    stack = [0]
    events = []

    @contextmanager
    def select(index):
        stack.append(index)
        events.append(("enter", index))
        try:
            yield
        finally:
            events.append(("exit", stack.pop()))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: stack[-1])
    monkeypatch.setattr(torch.cuda, "device", select)
    return events


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "uma.pt"
    path.touch()
    monkeypatch.setattr(UMACalculator, "_prepare_compat_checkpoint", staticmethod(lambda _name, p: str(p)))
    return str(path)


def test_normalize_device_preserves_explicit_cuda_ordinal(devices):
    assert UMACalculator._normalize_device("cuda") == "cuda:0"
    assert UMACalculator._normalize_device(torch.device("cuda:2")) == "cuda:2"
    assert UMACalculator._normalize_device("cpu") == "cpu"


@pytest.mark.parametrize("device", ["mps", "gpu0", "cuda:abc", None])
def test_unsupported_or_malformed_device_is_rejected(device):
    with pytest.raises(ValueError, match="Invalid device"):
        UMACalculator._normalize_device(device)


@pytest.mark.parametrize("index", [1, 256])
def test_unavailable_index_fails_before_checkpoint_loading(monkeypatch, checkpoint, devices, index):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(uma, "load_predict_unit", lambda *a, **kw: pytest.fail("unexpected model load"))
    with pytest.raises(ValueError, match=rf"index {index}.*1 device"):
        UMACalculator._build_predictor("local", None, f"cuda:{index}", checkpoint_path=checkpoint)
    assert devices == []


@pytest.mark.parametrize("initial", [None, "cpu", "cuda"])
@pytest.mark.parametrize("route", ["explicit", "filename", "pretrained", "hub"])
def test_predictor_binds_and_restores_cuda(monkeypatch, checkpoint, devices, initial, route):
    if initial is None:
        monkeypatch.delenv(CURRENT_DEVICE_TYPE_STR, raising=False)
    else:
        monkeypatch.setenv(CURRENT_DEVICE_TYPE_STR, initial)

    def load(path, **kwargs):
        assert path == ("registered" if route == "pretrained" else checkpoint)
        assert kwargs["device"] == os.environ[CURRENT_DEVICE_TYPE_STR] == "cuda"
        devices.append(("load", torch.cuda.current_device()))
        return SimpleNamespace(device=get_device_for_local_rank())

    monkeypatch.setattr(uma, "load_predict_unit", load)
    monkeypatch.setattr(uma, "pretrained_mlip",
                        SimpleNamespace(available_models={"registered"}, get_predict_unit=load))
    monkeypatch.setattr(uma, "hf_hub_download", lambda **kw: checkpoint)
    monkeypatch.setattr(uma, "OmegaConf", SimpleNamespace(load=lambda _path: {"refs": {}}))
    name = {"explicit": "local", "filename": checkpoint, "pretrained": "registered", "hub": "uma-s-1p1"}[route]
    path = checkpoint if route == "explicit" else None
    predictor = UMACalculator._build_predictor(name, None, "cuda:2", checkpoint_path=path)

    assert predictor.device == "cuda:2"
    assert devices == [("enter", 2), ("load", 2), ("exit", 2)]
    assert torch.cuda.current_device() == 0
    assert os.environ.get(CURRENT_DEVICE_TYPE_STR) == initial


def test_predictor_mismatch_is_rejected(monkeypatch, checkpoint, devices):
    monkeypatch.setenv(CURRENT_DEVICE_TYPE_STR, "cpu")
    monkeypatch.setattr(uma, "load_predict_unit", lambda *a, **kw: SimpleNamespace(device="cuda:0"))
    with pytest.raises(RuntimeError, match=r"cuda:2.*cuda:0"):
        UMACalculator._build_predictor("local", None, "cuda:2", checkpoint_path=checkpoint)
    assert os.environ[CURRENT_DEVICE_TYPE_STR] == "cpu"
    assert devices == [("enter", 2), ("exit", 2)]


def test_failure_restores_environment_after_compatibility_retry(monkeypatch, checkpoint, devices):
    def fail_load(*args, **kwargs):
        assert kwargs["device"] == os.environ[CURRENT_DEVICE_TYPE_STR] == "cuda"
        devices.append(("load", torch.cuda.current_device()))
        raise RuntimeError("load failed")

    monkeypatch.setenv(CURRENT_DEVICE_TYPE_STR, "cpu")
    monkeypatch.setattr(uma, "load_predict_unit", fail_load)
    with pytest.raises(RuntimeError, match="load failed"):
        UMACalculator._build_predictor("local", None, "cuda:1", checkpoint_path=checkpoint)
    assert os.environ[CURRENT_DEVICE_TYPE_STR] == "cpu"
    assert devices == [("enter", 1), ("load", 1), ("load", 1), ("exit", 1)]


def test_cpu_predictor_does_not_enter_cuda_context(monkeypatch, checkpoint, devices):
    def load(path, **kwargs):
        assert kwargs["device"] == os.environ[CURRENT_DEVICE_TYPE_STR] == "cpu"
        return SimpleNamespace(device=get_device_for_local_rank())

    monkeypatch.setattr(uma, "load_predict_unit", load)
    monkeypatch.setenv(CURRENT_DEVICE_TYPE_STR, "cuda")
    predictor = UMACalculator._build_predictor("local", None, "cpu", checkpoint_path=checkpoint)
    assert predictor.device == "cpu" and not devices
    assert os.environ[CURRENT_DEVICE_TYPE_STR] == "cuda"


def test_anysolv_binds_to_the_gas_calculators_device(monkeypatch, tmp_path):
    from maple.function.calculator.extra_correction import anysolv

    bound = []
    gas = SimpleNamespace(device=torch.device("cuda:2"), bind_additive_correction=bound.append)
    monkeypatch.setattr(anysolv, "AnySolvCorrection", lambda **kw: SimpleNamespace(device=kw["device"]))
    builder = SetCalculator("cuda:2", "uma", str(tmp_path / "out"), implicit="anysolv",
                            solvent="water", solvation_options={"source_root": "fixture"})
    monkeypatch.setattr(builder, "_log_anysolv_provenance", lambda *args: None)
    correction = builder._bind_anysolv(gas, None)
    assert correction.device == "cuda:2" and bound == [correction]
