"""Explicit, fixed-charge interface to the separately installed AM1 V3 engine."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np

from ._verified_source import VerifiedSource
from .obc2_topology import OBC2Topology

ENGINE_SHA256 = "c6d5f3ede02a84bd42d90f4c2045a3753863ba4af6be06d060e9d328e472616c"
PARAMETER_SHA256 = {
    "am1bcc": "05f034901d058ad9331325b6ee3fafa25c75b1ce4f52839fe85032eb92941276",
    "abcg2": "7412ef2c6283aa96a12ab44a881a2e755bbdaa4318a55bec5cebc7895fe8a94f",
}
RULES_SHA256 = "7fb77a85268789c59995540ecadc0322d67fb6de8c9dd3e59e8fc460c483b6f4"
RUNTIME_FILES = (
    "python/route1_am1.py",
    "python/route1_abcg2_rules.py",
    "python/route1_abcg2.py",
    "python/route1_am1bcc.py",
    "__init__.py",
    "assets/ATOMTYPE_ABCG2.DEF",
    "assets/BCCPARM_ABCG2.DAT",
    "assets/BCCPARM.DAT",
    "build/cpu/libroute1_am1.so",
    "build/cuda/libroute1_am1.so",
)


def _payload(root: Path) -> tuple[str, tuple[tuple[str, bytes], ...]]:
    sources = {}
    digest = hashlib.sha256()
    for relative in sorted(RUNTIME_FILES):
        path = root / relative
        if path.resolve() != path or not path.is_file():
            raise RuntimeError(
                f"Missing or redirected native charge component: {relative}"
            )
        digest.update(relative.encode() + b"\0")
        data = path.read_bytes()
        digest.update(hashlib.sha256(data).digest())
        if relative.endswith(".py"):
            sources[relative] = data
    return digest.hexdigest(), tuple(
        (p, sources[p]) for p in RUNTIME_FILES if p in sources
    )


@lru_cache(maxsize=1)
def _load_verified(root: Path, sources: tuple[tuple[str, bytes], ...]) -> ModuleType:
    """Load the pinned sources in dependency order under a temporary private name."""
    engine = ModuleType("maple_charge_native")
    namespace = f"{__name__}._v3_{id(engine):x}"
    modules = {
        namespace: engine,
        namespace + ".python": ModuleType(namespace + ".python"),
    }
    with ExitStack() as cleanup:
        for name, module in modules.items():
            module.__path__ = []
            sys.modules[name] = module
            cleanup.callback(sys.modules.pop, name, None)
        for path, data in sources:
            if path == "__init__.py":
                module = engine
                module.__package__ = namespace
            else:
                name = namespace + ".python." + Path(path).stem
                module = ModuleType(name)
                module.__package__ = namespace + ".python"
                sys.modules[name] = module
                cleanup.callback(sys.modules.pop, name, None)
            module.__file__ = str(root / path)
            VerifiedSource(module.__name__, module.__file__, data).exec_module(module)
    return engine


def load_engine():
    name = "maple_charge_native"
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin:
        raise ImportError(
            "#charge(source=native) requires the separately installed maple_charge_native V3 package."
        )
    origin = Path(spec.origin)
    root = origin.parent.resolve()
    identity, sources = _payload(root)
    if origin.name != "__init__.py" or identity != ENGINE_SHA256:
        raise RuntimeError("Unexpected native charge engine identity.")
    engine = _load_verified(root, sources)
    if (
        getattr(engine, "IMPORT_FINGERPRINT", None) != ENGINE_SHA256
        or getattr(engine, "API_VERSION", None) != 3
        or getattr(engine, "PROFILE", None) != "neutral-typed-mol2-am1-bcc-abcg2-v3"
    ):
        raise RuntimeError("Stale or incompatible native charge engine identity.")
    return engine


def _vector(values, n: int, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (n,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid native {label} charges.")
    return vector


def prepare(atoms, method: str, device: str) -> tuple[np.ndarray, dict]:
    if "mol2" not in atoms.info:
        raise ValueError("#charge(source=native) requires a GAFF-typed MOL2 input.")
    if np.any(atoms.pbc) or not np.isfinite(atoms.positions).all():
        raise ValueError("Native charges require finite, nonperiodic coordinates.")
    graph = OBC2Topology.from_atoms(atoms)
    n = len(atoms)
    if graph.component_count != 1 or not 2 <= n <= 128 or sum(graph.atomic_numbers) % 2:
        raise ValueError(
            "Native charges require one closed-shell solute of 2–128 atoms."
        )
    # The companion validates the typed graph, valences and file hash on its
    # own copy. No provider geometry or metadata is adopted by the gas model.
    owned = atoms.copy()
    owned.info = {"mol2": deepcopy(atoms.info["mol2"]), "charge": 0, "mult": 1}
    result = load_engine().calculate(owned, method=method, device=device)
    am1 = result.am1
    if (
        result.method != method
        or result.graph_sha256 != graph.identity_sha256
        or result.parameter_sha256 != PARAMETER_SHA256[method]
        or result.rules_sha256 != (RULES_SHA256 if method == "abcg2" else None)
        or not re.fullmatch(r"[0-9a-f]{64}", result.input_sha256)
        or am1.cycles <= 0
        or am1.evaluations <= 0
        or am1.cuda_focks != (am1.cycles if device == "cuda:0" else 0)
    ):
        raise RuntimeError(
            "Native charge result does not match the requested calculation."
        )
    if (
        len(result.atom_types) != n
        or any(not re.fullmatch(r"[0-9][0-9A-Z]", label) for label in result.atom_types)
        or tuple((i, j) for i, j, _ in result.bond_types)
        != tuple(bond.indices for bond in graph.bonds)
        or any(code not in {1, 2, 3, 7, 8, 9, 10} for _, _, code in result.bond_types)
    ):
        raise ValueError(
            "Native charge atom types or directed bonds do not match the input."
        )
    raw = _vector(result.raw, n, "raw")
    charges = _vector(result.charges, n, "final")
    printed = _vector(result.printed, n, "Mulliken")
    residual = -float(raw.sum())
    # SQM precharges have three decimal places. The AC equivalence average
    # contributes at most another half microelectron per atom.
    if (
        abs(float(printed.sum())) > n * 0.0005 + 1e-12
        or abs(float(printed.sum()) + residual) > n * 0.0000005 + 1e-12
        or not np.array_equal(charges, raw + residual / n)
    ):
        raise ValueError("Invalid native charge conservation or rounding correction.")
    return charges.copy(), {
        "source": "native",
        "provider": "maple_charge_native",
        "provider_version": 3,
        "engine_sha256": ENGINE_SHA256,
        "method": method,
        "device": device,
        "fallback_used": False,
        "geometry_policy": "keep",
        "charge_evaluation_geometry": "AM1-optimized",
        "source_mol2_sha256": atoms.info["mol2"]["source_sha256"],
        "input_sha256": result.input_sha256,
        "graph_sha256": graph.identity_sha256,
        "parameter_sha256": result.parameter_sha256,
        "rules_sha256": result.rules_sha256,
        "atom_types": result.atom_types,
        "bond_types": result.bond_types,
        "am1": {
            "diagonalizer": am1.diagonalizer,
            "pseudo_enabled": am1.pseudo_enabled,
            "cycles": am1.cycles,
            "cuda_focks": am1.cuda_focks,
            "evaluations": am1.evaluations,
        },
        "printed_mulliken_e": printed.tolist(),
        "provider_charges_e": raw.tolist(),
        "correction_per_atom_e": residual / n,
        "used_charges_e": charges.tolist(),
        "sum_e": float(charges.sum()),
    }
