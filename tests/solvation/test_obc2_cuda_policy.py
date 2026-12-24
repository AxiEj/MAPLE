"""CUDA is optional. These selection and packaging checks also run without a GPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from maple.function.calculator import set_calculator
from maple.function.calculator.extra_correction.implicit import _obc2_cuda as cuda


def _select(n, dtype=torch.float64, device="cuda:0"):
    return cuda.select_cuda(torch.device(device), dtype, n)


@pytest.fixture(autouse=True)
def clean_backend_env(monkeypatch):
    monkeypatch.delenv("MAPLE_OBC2_DISABLE_NATIVE", raising=False)
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "auto")


def test_auto_does_not_probe_cuda_for_cpu_small_or_fp32(monkeypatch):
    def unexpected(*args):
        pytest.fail("ineligible input tried to initialize CUDA")

    monkeypatch.setattr(cuda, "_load", unexpected)
    assert _select(163, device="cpu") is None
    assert _select(163, dtype=torch.float32) is None
    assert _select(42) is None
    assert _select(1025) is None
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "off")
    assert _select(163) is None
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "auto")
    monkeypatch.setenv("MAPLE_OBC2_DISABLE_NATIVE", "1")
    assert _select(163) is None


def test_auto_selects_large_fp64_and_require_selects_small(monkeypatch):
    loaded = SimpleNamespace()
    monkeypatch.setattr(cuda, "_load", lambda device: loaded)
    assert _select(163) == (loaded, False)
    monkeypatch.delenv("MAPLE_OBC2_CUDA")
    assert _select(163) is None
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "require")
    assert _select(24) == (loaded, True)
    with pytest.raises(ValueError, match="float64"):
        _select(24, dtype=torch.float32)
    with pytest.raises(ValueError, match="1024"):
        _select(1025)
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "typo")
    with pytest.raises(ValueError, match="MAPLE_OBC2_CUDA"):
        _select(163)


def test_unavailable_compiler_auto_is_visible_require_is_strict(monkeypatch):
    def missing(device):
        raise FileNotFoundError("nvcc unavailable")

    monkeypatch.setattr(cuda, "_load", missing)
    with pytest.warns(RuntimeWarning, match="nvcc unavailable"):
        assert _select(163) is None
    monkeypatch.setenv("MAPLE_OBC2_CUDA", "require")
    with pytest.raises(RuntimeError, match="nvcc unavailable"):
        _select(163)


def test_installed_source_gate_covers_native_compilation_inputs():
    inventory = set_calculator._installed_runtime_source_inventory()
    directory = "maple/function/calculator/extra_correction/implicit"
    for name in ("_obc2_pair.h", "_obc2_cuda.cu", "_obc2_cuda.py"):
        assert f"{directory}/{name}" in inventory
        assert Path(cuda.__file__).with_name(name).is_file()
