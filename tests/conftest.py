"""Asset discovery shared by CPU, CUDA and CLI integration tests."""

import os
from pathlib import Path

import pytest


def _asset(name, default, *, directory=False):
    path = Path(os.environ.get(name) or default).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        if os.environ.get("MAPLE_ANYSOLV_REAL") == "1":
            pytest.fail(f"MAPLE_ANYSOLV_REAL=1 requires an existing {name}: {path}")
        pytest.skip(f"Set {name} to run the real-model checks")
    return str(path)


@pytest.fixture(scope="session")
def uma_checkpoint():
    return _asset("MAPLE_UMA_CHECKPOINT", "~/.cache/fairchem/native/uma-s-1p2p1.pt")


@pytest.fixture(scope="session")
def anysolv_assets():
    default = Path(__file__).resolve().parents[1] / "maple/function/calculator/model/anysolv/model_moe.pt"
    source = _asset(
        "MAPLE_ANYSOLV_SOURCE_ROOT", "~/.cache/maple/anysolv-quaternion-fp32/anysolv", directory=True,
    )
    return source, _asset("MAPLE_ANYSOLV_MODEL", default)
