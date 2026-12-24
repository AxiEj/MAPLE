"""Verify optional charge engine bytes before using any provider code."""

import importlib.util
import py_compile
import sys
from types import ModuleType

import pytest

from maple.function.calculator.extra_correction.implicit import _charge_native as native


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / "maple_charge_native"
    for name in native.RUNTIME_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    (root / "__init__.py").write_text(
        "from .python.route1_am1bcc import calculate\n"
        "API_VERSION = 3\n"
        "PROFILE = 'neutral-typed-mol2-am1-bcc-abcg2-v3'\n"
        "IMPORT_FINGERPRINT = 'fixture'\n",
        encoding="utf-8",
    )
    (root / "python/route1_am1bcc.py").write_text("def calculate(): return 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return root


def test_missing_native_charge_package(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="maple_charge_native"):
        native.load_engine()


@pytest.mark.parametrize(
    "changed",
    ["__init__.py", "assets/ATOMTYPE_ABCG2.DEF", "build/cpu/libroute1_am1.so"],
)
def test_payload_changes_rejected_before_import(package, monkeypatch, changed):
    monkeypatch.setattr(native, "ENGINE_SHA256", native._payload(package)[0])
    (package / changed).write_bytes(b"raise AssertionError('changed payload executed')")
    with pytest.raises(RuntimeError, match="identity"):
        native.load_engine()


def test_neither_stale_bytecode_nor_preloaded_provider_is_used(package, monkeypatch):
    source = package / "python/route1_am1bcc.py"
    valid = source.read_bytes()
    source.write_text("raise AssertionError('stale bytecode')\n")
    py_compile.compile(
        str(source),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    source.write_bytes(valid)
    stale = ModuleType("maple_charge_native")
    stale.__file__ = str(package / "__init__.py")
    stale.__spec__ = importlib.util.spec_from_file_location(
        stale.__name__, stale.__file__
    )
    monkeypatch.setitem(sys.modules, stale.__name__, stale)
    _, sources = native._payload(package)
    monkeypatch.setattr(native, "_payload", lambda root: ("fixture", sources))
    monkeypatch.setattr(native, "ENGINE_SHA256", "fixture")
    assert native.load_engine().calculate() == 3
    assert sys.modules[stale.__name__] is stale
