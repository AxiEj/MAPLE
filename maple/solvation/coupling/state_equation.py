"""Stable geometry and provider-implementation identities."""

from __future__ import annotations

import hashlib
import inspect
import json
import marshal
import types
from typing import Any

import numpy as np


def geometry_sha256(geometry: Any) -> str:
    """Hash a finite numeric geometry or an ASE-compatible geometry identity."""

    if all(
        callable(getattr(geometry, name, None))
        for name in ("get_atomic_numbers", "get_positions", "get_cell", "get_pbc")
    ):
        numbers = np.asarray(geometry.get_atomic_numbers())
        positions = np.asarray(geometry.get_positions(), dtype=np.float64)
        cell = np.asarray(geometry.get_cell(), dtype=np.float64)
        pbc = np.asarray(geometry.get_pbc(), dtype=bool)
        if (
            numbers.ndim != 1
            or numbers.size < 1
            or not np.issubdtype(numbers.dtype, np.integer)
        ):
            raise ValueError(
                "ASE geometry atomic numbers must be a non-empty integer vector."
            )
        numbers = numbers.astype(np.int64, copy=False)
        if np.any(numbers <= 0):
            raise ValueError("ASE geometry atomic numbers must be positive.")
        if positions.shape != (numbers.size, 3) or not np.all(np.isfinite(positions)):
            raise ValueError(
                "ASE geometry positions must be finite with shape (atom_count, 3)."
            )
        if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
            raise ValueError("ASE geometry cell must be finite with shape (3, 3).")
        if pbc.shape != (3,):
            raise ValueError("ASE geometry pbc must have shape (3,).")
        payload = {
            "kind": "ase-geometry-v1",
            "atomic_numbers": numbers.tolist(),
            "positions_A": positions.tolist(),
            "cell_A": cell.tolist(),
            "pbc": pbc.tolist(),
        }
    else:
        values = np.asarray(geometry, dtype=np.float64)
        if values.ndim == 0 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("Numeric geometry must be a non-empty finite array.")
        payload = {
            "kind": "numeric-geometry-v1",
            "shape": list(values.shape),
            "values": values.tolist(),
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def provider_behavior_sha256(
    provider: object,
    method_names: tuple[str, ...],
    *,
    label: str,
) -> str:
    """Hash class-defined provider callables and reject instance shadows.

    A configuration digest binds numerical parameters, but cannot detect a
    derivative method replaced while retaining the old digest.  Operational
    providers therefore expose behavior through class descriptors only.  This
    runtime implementation seal is recomputed at every equation/scalar entry.
    """

    instance_attributes = getattr(provider, "__dict__", {})

    def dependency_digest(value: object, stack: frozenset[int] = frozenset()) -> str:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            header = json.dumps(
                {"dtype": array.dtype.str, "shape": list(array.shape)},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            return hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest()
        if isinstance(value, np.generic):
            return dependency_digest(value.item(), stack)
        if isinstance(value, (str, int, float, bool, type(None))):
            return hashlib.sha256(repr(value).encode()).hexdigest()
        identity = id(value)
        if identity in stack:
            cycle = f"cycle:{type(value).__module__}.{type(value).__qualname__}"
            return hashlib.sha256(cycle.encode()).hexdigest()
        next_stack = stack | {identity}
        if isinstance(value, dict):
            parts = tuple(
                (str(key), dependency_digest(item, next_stack))
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            )
            return hashlib.sha256(repr(parts).encode()).hexdigest()
        if isinstance(value, (tuple, list)):
            parts = tuple(dependency_digest(item, next_stack) for item in value)
            return hashlib.sha256(repr(parts).encode()).hexdigest()
        if isinstance(value, (frozenset, set)):
            parts = tuple(sorted(dependency_digest(item, next_stack) for item in value))
            return hashlib.sha256(repr(parts).encode()).hexdigest()
        if isinstance(value, types.FunctionType):
            closure = tuple(
                dependency_digest(cell.cell_contents, next_stack)
                for cell in (value.__closure__ or ())
            )
            defaults = dependency_digest(value.__defaults__ or (), next_stack)
            keyword_defaults = dependency_digest(
                tuple(sorted((value.__kwdefaults__ or {}).items())), next_stack
            )
            referenced_globals: tuple[tuple[str, str], ...] = ()
            global_namespace = value.__globals__
            dependencies: list[tuple[str, str]] = []
            for name in sorted(set(value.__code__.co_names)):
                if name not in global_namespace:
                    continue
                dependency = global_namespace[name]
                if isinstance(dependency, (types.ModuleType, type, np.ufunc)):
                    continue
                dependencies.append((name, dependency_digest(dependency, next_stack)))
            referenced_globals = tuple(dependencies)
            payload = (
                value.__module__,
                value.__qualname__,
                hashlib.sha256(marshal.dumps(value.__code__)).hexdigest(),
                defaults,
                keyword_defaults,
                closure,
                referenced_globals,
            )
            return hashlib.sha256(repr(payload).encode()).hexdigest()
        return hashlib.sha256(
            f"{type(value).__module__}.{type(value).__qualname__}".encode()
        ).hexdigest()

    payload: list[dict[str, object]] = []
    for name in method_names:
        if name in instance_attributes:
            raise TypeError(
                f"{label}.{name} must be a class-defined method; "
                "instance-level callable rebinding is forbidden."
            )
        owner = next(
            (cls for cls in type(provider).__mro__ if name in vars(cls)),
            None,
        )
        if owner is None:
            raise TypeError(f"{label}.{name} must be a class-defined callable.")
        descriptor = inspect.getattr_static(owner, name)
        implementation = (
            descriptor.__func__
            if isinstance(descriptor, (staticmethod, classmethod))
            else descriptor
        )
        if not callable(getattr(provider, name, None)) or not callable(implementation):
            raise TypeError(f"{label}.{name} must be callable.")
        code = getattr(implementation, "__code__", None)
        code_digest = hashlib.sha256(
            marshal.dumps(code)
            if code is not None
            else repr(type(implementation)).encode("utf-8")
        ).hexdigest()
        global_dependencies: dict[str, str] = {}
        if code is not None:
            global_namespace = getattr(implementation, "__globals__", {})
            for dependency_name in sorted(set(code.co_names)):
                if dependency_name not in global_namespace:
                    continue
                dependency = global_namespace[dependency_name]
                if isinstance(
                    dependency,
                    (types.ModuleType, type, np.ufunc),
                ):
                    continue
                global_dependencies[dependency_name] = dependency_digest(dependency)
        payload.append(
            {
                "method": name,
                "owner_module": owner.__module__,
                "owner_qualname": owner.__qualname__,
                "implementation_module": getattr(implementation, "__module__", ""),
                "implementation_qualname": getattr(
                    implementation, "__qualname__", type(implementation).__qualname__
                ),
                "code_sha256": code_digest,
                "defaults_sha256": dependency_digest(
                    getattr(implementation, "__defaults__", ()) or ()
                ),
                "keyword_defaults_sha256": dependency_digest(
                    tuple(
                        sorted(
                            (
                                getattr(implementation, "__kwdefaults__", {}) or {}
                            ).items()
                        )
                    )
                ),
                "closure_sha256": dependency_digest(
                    tuple(
                        cell.cell_contents
                        for cell in (getattr(implementation, "__closure__", ()) or ())
                    )
                ),
                "referenced_globals": global_dependencies,
            }
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "geometry_sha256",
    "provider_behavior_sha256",
]
