"""Strict optional CHA single-point interface. No private implementation is shipped."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Protocol

import numpy as np

ENGINE_SOURCE_SHA256 = (
    "1df5b69a21d56ba295d568a2a26b51ec7ff2168a928be840a37f43df53e555fa"
)
PROFILE_SHA256 = "a154da197bd7d54eeba722b6e8d2bb7f555bd042a3dfd8918a377a285973973d"


class Session(Protocol):
    identity: dict

    def evaluate(
        self, positions: np.ndarray
    ) -> tuple[tuple[float, float, float], dict]: ...


def requested_device(model_device) -> str | None:
    """Read once: this choice affects the solvent only, never the gas model."""
    mode = os.environ.get("MAPLE_CHA_NATIVE", "off").strip().lower()
    if mode == "off":
        return None
    if mode == "cpu":
        return "cpu"
    if mode != "cuda":
        raise ValueError("MAPLE_CHA_NATIVE must be off, cpu, or cuda.")
    import torch

    device = torch.device(model_device or "cpu")
    if device.type != "cuda":
        raise ValueError("MAPLE_CHA_NATIVE=cuda requires a CUDA model device.")
    index = torch.cuda.current_device() if device.index is None else device.index
    return f"cuda:{index}"


def load_engine():
    name = "maple_cha_native"
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin:
        raise ImportError(
            "MAPLE_CHA_NATIVE requires the separately installed maple_cha_native engine."
        )
    root = Path(spec.origin).resolve().parent
    files = [*root.glob("*.py")]
    for suffix in ("h", "cpp", "cu"):
        files.extend((root / "src").glob(f"*.{suffix}"))
    source = hashlib.sha256()
    for path in sorted(files):
        source.update(path.relative_to(root).as_posix().encode() + b"\0")
        source.update(hashlib.sha256(path.read_bytes()).digest())
    if source.hexdigest() != ENGINE_SOURCE_SHA256:
        raise RuntimeError("Unexpected private CHA engine source identity.")
    engine = importlib.import_module(name)
    if (
        getattr(engine, "IMPORT_FINGERPRINT", None) != ENGINE_SOURCE_SHA256
        or f'NATIVE_RELEASE = "{getattr(engine, "NATIVE_RELEASE", "")}"'
        not in Path(spec.origin).read_text(encoding="utf-8").splitlines()
    ):
        raise RuntimeError(
            "Stale private CHA module; restart with one matching installation."
        )
    if engine.API_VERSION != 1 or engine.PROFILE != "chagb-bondi-pbsa-inp2":
        raise RuntimeError("Incompatible private CHA engine API or profile.")
    return engine


@dataclass(frozen=True)
class NativeBinding:
    """One validated session per prepared topology, including batch calls."""

    session: Session
    topology_sha256: str
    identity: dict

    @classmethod
    def prepare(cls, path, charges, numbers, device, profile_sha256):
        if profile_sha256 != PROFILE_SHA256:
            raise RuntimeError("Native CHA does not implement this physical profile.")
        raw = path.read_bytes()
        session = load_engine().prepare(
            raw,
            len(charges),
            device=device,
            expected_charges=charges,
            expected_numbers=numbers,
        )
        identity = deepcopy(session.identity)
        if (
            identity.get("source_sha256") != ENGINE_SOURCE_SHA256
            or identity.get("device") != device
            or identity.get("dtype") != "float64"
        ):
            raise RuntimeError("Unexpected CHA execution identity.")
        return cls(session, hashlib.sha256(raw).hexdigest(), identity)

    def evaluate(self, coordinates: Path, topology_sha256: str):
        if (
            topology_sha256 != self.topology_sha256
            or self.session.identity != self.identity
        ):
            raise RuntimeError(
                "Native CHA topology or engine identity changed after binding."
            )
        # Read the exact F12.7 fields sent to Amber. NumPy round or splitting
        # at whitespace would change ties or adjacent full-width fields.
        lines = coordinates.read_bytes().splitlines()
        count = int(lines[1])
        if any(len(row) % 12 for row in lines[2:]):
            raise ValueError("Native CHA requires Amber F12.7 coordinates.")
        positions = np.array(
            [
                float(row[i : i + 12])
                for row in lines[2:]
                for i in range(0, len(row), 12)
            ],
            dtype=np.float64,
        ).reshape(count, 3)
        values, diagnostics = self.session.evaluate(positions)
        if not isinstance(values, tuple) or len(values) != 3:
            raise ValueError("Native CHA must return three energy components.")
        if any(
            isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
            for x in values
        ):
            raise ValueError("Native CHA components must be finite real numbers.")
        polar, cavity, dispersion = map(float, values)
        if not math.isfinite(cavity + dispersion) or not math.isfinite(
            polar + cavity + dispersion
        ):
            raise ValueError("Native CHA returned a non-finite sum.")
        if not isinstance(diagnostics, dict) or any(
            type(diagnostics.get(k)) is not int or diagnostics[k] <= 0
            for k in ("grid_nodes", "boundary_count")
        ):
            raise ValueError("Native CHA did not return a valid surface.")
        return (
            polar,
            cavity,
            dispersion,
            {
                "native_identity": deepcopy(self.identity),
                "native_diagnostics": deepcopy(diagnostics),
            },
        )
