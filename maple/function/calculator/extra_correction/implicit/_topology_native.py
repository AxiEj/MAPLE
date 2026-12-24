"""Select a local, source-bound GAFF2 installation. Never retry a failed build."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

from ._verified_source import VerifiedSource

TOPOLOGY_SHA256 = "5d7c4af9a249be33a761241edac0bdca8eae2dab0efbe20793d4bade77452b57"
PROVIDER = "route1-full-topology"


class TopologyProvider(Protocol):
    def identity(self) -> str: ...
    def build(self, mol2: bytes, work: Path, timeout: float) -> dict: ...
    def perceive(self, gcrt: bytes, output: Path, timeout: float) -> dict: ...


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_verified(folder: Path, package_code: bytes, worker_code: bytes) -> ModuleType:
    """Compile exactly the verified bytes; installed bytecode is not part of the receipt."""
    package = ModuleType("maple_topology")
    package.__file__ = str(folder / "__init__.py")
    package.__package__ = f"{__name__}._v2_{id(package):x}"
    worker_name = package.__package__ + ".worker"
    worker = ModuleType(worker_name)
    worker.__file__ = str(folder / "worker.py")
    worker.__package__ = package.__package__
    VerifiedSource(worker_name, worker.__file__, worker_code).exec_module(worker)
    # Only the verified initializer needs this relative import. Never replace a
    # process-wide maple_topology or reuse a previously imported worker.
    sys.modules[worker_name] = worker
    try:
        VerifiedSource(package.__name__, package.__file__, package_code).exec_module(package)
    finally:
        sys.modules.pop(worker_name, None)
    return package


def resolve_topology() -> TopologyProvider | None:
    """The companion installation opts in; a missing explicit request is an error."""
    requested = os.environ.get("MAPLE_TOPOLOGY", "").strip().lower()
    if requested == "ambertools":
        return None
    if requested not in ("", "native"):
        raise ValueError("MAPLE_TOPOLOGY must be native or ambertools.")

    name = "maple_topology"
    spec = importlib.util.find_spec(name)
    if spec is None:
        if requested or importlib.util.find_spec("_maple_topology_v2") is not None:
            raise ImportError(
                "MAPLE_TOPOLOGY=native requires the matching V2 installation."
            )
        return None
    if (
        not spec.origin
        or not spec.submodule_search_locations
        or Path(spec.origin).name != "__init__.py"
    ):
        raise ImportError(
            "Invalid maple_topology package; expected the V2 installation."
        )

    # Check the two Python entry files before executing either of them.
    folder = Path(spec.origin).parent
    raw = (folder.parent / "identity.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOPOLOGY_SHA256:
        raise RuntimeError("Unexpected topology runtime identity.")
    manifest = json.loads(raw)
    if manifest.get("profile") != "gaff2-bondi-v1":
        raise RuntimeError("Unexpected native topology profile.")

    def verified(filename: str) -> bytes:
        path = folder / filename
        content = path.read_bytes()
        if (
            path.is_symlink()
            or hashlib.sha256(content).hexdigest()
            != manifest["files"][f"{name}/{filename}"]
        ):
            raise RuntimeError(f"Topology source changed: {filename}")
        return content

    with _load_lock:
        module = _load_verified(folder, verified("__init__.py"), verified("worker.py"))
    if (
        not all(
            callable(getattr(module, key, None))
            for key in ("build", "perceive", "identity")
        )
        or getattr(module, "PREFIX", None) != folder.parent.resolve()
        or module.identity() != TOPOLOGY_SHA256
    ):
        raise RuntimeError(
            "Topology installation changed; restart with the matching V2 package."
        )
    return cast(TopologyProvider, module)


def verify_receipt(generator: TopologyProvider, receipt: dict, payload: bytes) -> None:
    if (
        generator.identity() != TOPOLOGY_SHA256
        or receipt.get("identity") != TOPOLOGY_SHA256
        or receipt.get("provider") != PROVIDER
        or receipt.get("fallback_used") is not False
        or receipt.get("input_sha256") != hashlib.sha256(payload).hexdigest()
    ):
        raise RuntimeError(
            "Native topology receipt does not match its inputs or installation."
        )
