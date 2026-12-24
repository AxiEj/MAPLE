"""Immutable result contracts for coordinate-connected analytic derivatives.

This contract is deliberately separate from the numerical Richardson result.
It records what a Torch autograd evaluation actually produced without
inventing displacement steps or numerical error estimates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import hashlib
import json
from types import MappingProxyType
from typing import Any

import numpy as np

from maple.solvation.api.scalar_registry import (
    MACE_POLAR_REALSPACE_NODE_FP64_V2,
    PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID,
)

ANALYTIC_HESSIAN_DERIVATIVE_POLICY = MappingProxyType(
    {
        "policy_id": "maple-coordinate-connected-torch-autograd-hessian-v1",
        "derivative_method": "torch-autograd",
        "coordinate_finite_differences": False,
        "hessian_symmetrization": "none",
        "numerical_uncertainty": "unavailable-unless-independently-audited",
    }
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


ANALYTIC_HESSIAN_DERIVATIVE_POLICY_SHA256 = hashlib.sha256(
    _canonical_bytes(dict(ANALYTIC_HESSIAN_DERIVATIVE_POLICY))
).hexdigest()

# Step of the force-difference Hessian/HVP memory fallbacks (V5; audited
# 2026-12-03 against FP64 analytic Hessians, docs/route2/PURE_MACE_POLAR_TORCH_V5.md).
FORCE_DIFFERENCE_STEP_ANGSTROM = 0.005

# A Hessian whose columns are central differences of analytic (autograd)
# forces.  Used only when the analytic Hessian does not fit in memory; the
# step and the raw antisymmetry are recorded in the evaluation diagnostics.
FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY = MappingProxyType(
    {
        "policy_id": "maple-central-difference-of-torch-autograd-forces-hessian-v1",
        "derivative_method": "central-difference-of-autograd-forces",
        "coordinate_finite_differences": True,
        "hessian_symmetrization": "none",
        "numerical_uncertainty": "step-and-raw-antisymmetry-in-diagnostics",
    }
)

FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY_SHA256 = hashlib.sha256(
    _canonical_bytes(dict(FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY))
).hexdigest()

_HESSIAN_DERIVATIVE_POLICY_SHA256 = {
    "torch-autograd": ANALYTIC_HESSIAN_DERIVATIVE_POLICY_SHA256,
    "central-difference-of-autograd-forces": (
        FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY_SHA256
    ),
}

ANALYTIC_FORCE_DERIVATIVE_POLICY = MappingProxyType(
    {
        "policy_id": "maple-coordinate-connected-torch-autograd-force-v1",
        "derivative_method": "torch-autograd",
        "coordinate_finite_differences": False,
        "numerical_uncertainty": "unavailable-unless-independently-audited",
    }
)

ANALYTIC_FORCE_DERIVATIVE_POLICY_SHA256 = hashlib.sha256(
    _canonical_bytes(dict(ANALYTIC_FORCE_DERIVATIVE_POLICY))
).hexdigest()

ANALYTIC_HVP_DERIVATIVE_POLICY = MappingProxyType(
    {
        "policy_id": "maple-coordinate-connected-torch-autograd-hvp-v1",
        "derivative_method": "torch-autograd",
        "hvp_evaluation": "direct",
        "coordinate_finite_differences": False,
        "dense_hessian_materialization": False,
        "numerical_uncertainty": "unavailable-unless-independently-audited",
    }
)

ANALYTIC_HVP_DERIVATIVE_POLICY_SHA256 = hashlib.sha256(
    _canonical_bytes(dict(ANALYTIC_HVP_DERIVATIVE_POLICY))
).hexdigest()

# ``Hv = -|v| (F(x + h v/|v|) - F(x - h v/|v|)) / 2h`` from analytic forces,
# used only when the analytic HVP does not fit in memory (V5).
FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY = MappingProxyType(
    {
        "policy_id": "maple-central-difference-of-torch-autograd-forces-hvp-v1",
        "derivative_method": "central-difference-of-autograd-forces",
        "hvp_evaluation": "two-point-central-along-unit-direction",
        "step_angstrom": FORCE_DIFFERENCE_STEP_ANGSTROM,
        "coordinate_finite_differences": True,
        "dense_hessian_materialization": False,
        "numerical_uncertainty": "unavailable",
    }
)

FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY_SHA256 = hashlib.sha256(
    _canonical_bytes(dict(FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY))
).hexdigest()

_HVP_DERIVATIVE_POLICY_SHA256 = {
    "torch-autograd": ANALYTIC_HVP_DERIVATIVE_POLICY_SHA256,
    "central-difference-of-autograd-forces": (
        FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY_SHA256
    ),
}

_REGISTERED_TORCH_V3_SCALAR_PREFIX = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-"
)
_TORCH_DERIVATIVE_CONTRACTS = {
    "v3": ("float64", PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID),
    "v4": ("float32", PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID),
    "v5": ("float32", PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID),
}
# Opt-in exploratory Branch-A SM8-CDS scalar with v5 execution.
_REGISTERED_TORCH_SM8OLS_A_SCALAR_PREFIX = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-sm8ols-a-torch-"
)
_SUPPORTED_COMPUTATION_DTYPES = frozenset({"float32", "float64"})


def _bind_energy_accumulation(payload: dict) -> None:
    """Check the V6 scalar/ledger pair and bind it into each immutable digest."""
    scalar = payload["scalar_contract_id"]
    if not (scalar.startswith(_REGISTERED_TORCH_V3_SCALAR_PREFIX) and scalar.endswith("-v6")):
        return
    kind = payload["device"].split(":")[0]
    profile = f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v6"
    if (
        kind not in {"cpu", "cuda"} or scalar != f"route2-experimental-{profile}"
        or payload["profile_id"] != profile
        or payload["provider_id"] != "maple.pure-macepolar-frozen-ddpcm-smooth-cds.torch-v6"
        or payload["verification_evidence_id"] != PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID
        or payload["dtype"] != "float32"
    ):
        raise ValueError("V6 requires its registered device, profile, model precision and evidence.")
    terms = payload["component_energies_eV"]
    if set(terms) != {"vacuum", "ddpcm", "cds"}:
        raise ValueError("V6 requires a complete component energy ledger.")
    total = terms["vacuum"] + terms["ddpcm"] + terms["cds"]
    if abs(total - payload["energy_eV"]) > abs(np.spacing(total)):
        raise ValueError("V6 FP64 energy does not reconcile with its component ledger.")
    payload.update(energy_accumulation_dtype="float64",
                   energy_accumulation_policy_id=MACE_POLAR_REALSPACE_NODE_FP64_V2)


def _check_registered_sm8ols_a(
    scalar_contract_id: str,
    provider_id,
    profile_id,
    verification_evidence_id,
    computation_dtype: str,
) -> None:
    """Bind the v5-sm8ols-a scalar to its evidence ID and float32."""
    if not (
        scalar_contract_id.startswith(_REGISTERED_TORCH_SM8OLS_A_SCALAR_PREFIX)
        and scalar_contract_id.endswith("-v5")
    ):
        return
    if any(value is None for value in (provider_id, profile_id, verification_evidence_id)):
        raise ValueError(
            "registered Torch analytic results require non-empty "
            "provider_id, profile_id, and verification_evidence_id."
        )
    if verification_evidence_id != PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID:
        raise ValueError(
            "registered Torch v5-sm8ols-a analytic results require the bound FP32 "
            "engineering verification evidence ID."
        )
    if computation_dtype != "float32":
        raise ValueError(
            "registered Torch v5-sm8ols-a analytic results require float32 computation."
        )


def _validate_registered_torch(
    scalar_contract_id: str,
    provider_id: str | None,
    profile_id: str | None,
    verification_evidence_id: str | None,
    computation_dtype: str,
    *,
    force: bool,
) -> None:
    if not scalar_contract_id.startswith(_REGISTERED_TORCH_V3_SCALAR_PREFIX):
        _check_registered_sm8ols_a(
            scalar_contract_id, provider_id, profile_id,
            verification_evidence_id, computation_dtype,
        )
        return

    version = scalar_contract_id.rsplit("-", 1)[-1]
    if version not in _TORCH_DERIVATIVE_CONTRACTS:
        # V6 additionally needs the component ledger in _bind_energy_accumulation.
        return
    dtype, evidence_id = _TORCH_DERIVATIVE_CONTRACTS[version]
    kind = "analytic force" if force else "analytic"
    if any(value is None for value in (provider_id, profile_id, verification_evidence_id)):
        raise ValueError(
            f"registered Torch {kind} results require non-empty provider_id, "
            "profile_id, and verification_evidence_id."
        )
    if verification_evidence_id != evidence_id:
        if force:
            raise ValueError(
                "registered Torch analytic force results require the bound "
                "verification evidence ID."
            )
        qualifier = "contract" if version == "v3" else "FP32 engineering"
        raise ValueError(
            f"registered Torch {version} analytic results require the bound "
            f"{qualifier} verification evidence ID."
        )
    if computation_dtype != dtype:
        raise ValueError(
            f"registered Torch {version} {kind} results require {dtype} computation."
        )


def _digest(value: object, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA256 digest.")
    return value


def _nonempty_string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _optional_identity(value: object, *, name: str) -> str | None:
    return None if value is None else _nonempty_string(value, name=name)


def _component_energies(value: object) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise TypeError("component_energies_eV must be a mapping.")
    if not value:
        raise ValueError("component_energies_eV must not be empty.")
    components = {}
    for name, energy in value.items():
        component_name = _nonempty_string(name, name="component energy name")
        component_energy = float(energy)
        if not np.isfinite(component_energy):
            raise ValueError("component energies must be finite.")
        components[component_name] = component_energy
    return MappingProxyType(dict(sorted(components.items())))


def _immutable_float64_array(
    value: object, *, name: str, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match required {shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    immutable = np.frombuffer(
        np.ascontiguousarray(array, dtype=np.float64).tobytes(), dtype=np.float64
    ).reshape(array.shape)
    immutable.flags.writeable = False
    return immutable


def _freeze_json(value: object, *, path: str) -> object:
    """Normalize JSON-compatible diagnostics into recursively immutable data."""

    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"{path} keys must be non-empty strings.")
            normalized[key] = _freeze_json(item, path=f"{path}.{key}")
        return MappingProxyType(normalized)
    if isinstance(value, np.ndarray):
        return tuple(_freeze_json(item, path=f"{path}[]") for item in value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, path=f"{path}[]") for item in value)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        normalized_float = float(value)
        if not np.isfinite(normalized_float):
            raise ValueError(f"{path} must contain only finite values.")
        return normalized_float
    raise TypeError(f"{path} must contain only JSON-compatible values.")


def _plain_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_json(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class AnalyticHessianEvaluation:
    """One immutable analytic energy/force/Hessian evaluation.

    ``hessian_eV_per_A2`` is retained exactly as evaluated so raw
    antisymmetry remains observable. Consumers may symmetrize only for the
    eigensolve and must not rewrite this record.  ``derivative_method`` is
    ``torch-autograd`` unless the Hessian is the memory fallback
    ``central-difference-of-autograd-forces`` (energy and forces stay
    analytic); each method binds its own derivative policy digest.
    """

    hessian_eV_per_A2: np.ndarray
    forces_eV_per_A: np.ndarray
    energy_eV: float
    geometry_sha256: str
    configuration_sha256: str
    scalar_contract_id: str
    device: str
    component_energies_eV: Mapping[str, float]
    diagnostics: Mapping[str, Any]
    provider_id: str | None = None
    profile_id: str | None = None
    verification_evidence_id: str | None = None
    computation_dtype: str = "float64"
    evaluation_sha256: str = ""
    derivative_method: str = "torch-autograd"
    maximum_antisymmetry_eV_per_A2: float = field(init=False)
    derivative_policy_sha256: str = field(init=False)
    energy_accumulation_dtype: str = field(init=False)
    energy_accumulation_policy_id: str | None = field(init=False)

    def __post_init__(self) -> None:
        policy_sha256 = _HESSIAN_DERIVATIVE_POLICY_SHA256.get(self.derivative_method)
        if policy_sha256 is None:
            raise ValueError(
                f"Unsupported Hessian derivative_method {self.derivative_method!r}."
            )
        forces = _immutable_float64_array(self.forces_eV_per_A, name="forces_eV_per_A")
        if forces.ndim != 2 or forces.shape[1] != 3 or forces.shape[0] == 0:
            raise ValueError("forces_eV_per_A must have non-empty shape (N,3).")
        dimension = forces.size
        hessian = _immutable_float64_array(
            self.hessian_eV_per_A2,
            name="Hessian",
            shape=(dimension, dimension),
        )
        energy = float(self.energy_eV)
        if not np.isfinite(energy):
            raise ValueError("energy_eV must be finite.")
        geometry_sha256 = _digest(self.geometry_sha256, name="geometry_sha256")
        configuration_sha256 = _digest(
            self.configuration_sha256, name="configuration_sha256"
        )
        scalar_contract_id = _nonempty_string(
            self.scalar_contract_id, name="scalar_contract_id"
        )
        device = _nonempty_string(self.device, name="device")
        provider_id = _optional_identity(self.provider_id, name="provider_id")
        profile_id = _optional_identity(self.profile_id, name="profile_id")
        verification_evidence_id = _optional_identity(
            self.verification_evidence_id, name="verification_evidence_id"
        )
        computation_dtype = _nonempty_string(
            self.computation_dtype, name="computation_dtype"
        )
        if computation_dtype not in _SUPPORTED_COMPUTATION_DTYPES:
            raise ValueError("computation_dtype must be 'float32' or 'float64'.")
        _validate_registered_torch(
            scalar_contract_id,
            provider_id,
            profile_id,
            verification_evidence_id,
            computation_dtype,
            force=False,
        )

        frozen_components = _component_energies(self.component_energies_eV)

        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("diagnostics must be a mapping.")
        frozen_diagnostics = _freeze_json(self.diagnostics, path="diagnostics")
        antisymmetry = float(np.max(np.abs(hessian - hessian.T)))
        payload = {
            "derivative_policy_sha256": policy_sha256,
            "hessian_eV_per_A2": hessian.tolist(),
            "forces_eV_per_A": forces.tolist(),
            "energy_eV": energy,
            "geometry_sha256": geometry_sha256,
            "configuration_sha256": configuration_sha256,
            "scalar_contract_id": scalar_contract_id,
            "provider_id": provider_id,
            "profile_id": profile_id,
            "verification_evidence_id": verification_evidence_id,
            "device": device,
            # Keep this legacy payload key so default-FP64 records retain their
            # historical digest while FP32 computation is explicitly hash-bound.
            "dtype": computation_dtype,
            "component_energies_eV": dict(frozen_components),
            "diagnostics": _plain_json(frozen_diagnostics),
            "maximum_antisymmetry_eV_per_A2": antisymmetry,
        }
        _bind_energy_accumulation(payload)
        object.__setattr__(self, "energy_accumulation_dtype",
                           payload.get("energy_accumulation_dtype", computation_dtype))
        object.__setattr__(self, "energy_accumulation_policy_id",
                           payload.get("energy_accumulation_policy_id"))
        expected_sha256 = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
        if self.evaluation_sha256 and self.evaluation_sha256 != expected_sha256:
            raise ValueError(
                "evaluation_sha256 does not match analytic Hessian content."
            )

        object.__setattr__(self, "hessian_eV_per_A2", hessian)
        object.__setattr__(self, "forces_eV_per_A", forces)
        object.__setattr__(self, "energy_eV", energy)
        object.__setattr__(self, "geometry_sha256", geometry_sha256)
        object.__setattr__(self, "configuration_sha256", configuration_sha256)
        object.__setattr__(self, "scalar_contract_id", scalar_contract_id)
        object.__setattr__(self, "provider_id", provider_id)
        object.__setattr__(self, "profile_id", profile_id)
        object.__setattr__(self, "verification_evidence_id", verification_evidence_id)
        object.__setattr__(self, "computation_dtype", computation_dtype)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "component_energies_eV", frozen_components)
        object.__setattr__(self, "diagnostics", frozen_diagnostics)
        object.__setattr__(self, "maximum_antisymmetry_eV_per_A2", antisymmetry)
        object.__setattr__(self, "derivative_policy_sha256", policy_sha256)
        object.__setattr__(self, "evaluation_sha256", expected_sha256)

    @property
    def dtype(self) -> str:
        """Dtype used by the producing computation, not NumPy storage."""

        return self.computation_dtype

    @property
    def storage_dtype(self) -> str:
        """Normalized immutable NumPy storage dtype for forces and Hessian."""

        return "float64"

    @property
    def numerical_uncertainty_eV_per_A2(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class AnalyticForceEvaluation:
    """One detached, identity-bound analytic energy/force evaluation."""

    forces_eV_per_A: np.ndarray
    energy_eV: float
    geometry_sha256: str
    model_input_sha256: str
    configuration_sha256: str
    scalar_contract_id: str
    device: str
    component_energies_eV: Mapping[str, float]
    provider_id: str | None = None
    profile_id: str | None = None
    verification_evidence_id: str | None = None
    computation_dtype: str = "float64"
    evaluation_sha256: str = ""
    derivative_policy_sha256: str = field(init=False)
    energy_accumulation_dtype: str = field(init=False)
    energy_accumulation_policy_id: str | None = field(init=False)

    def __post_init__(self) -> None:
        forces = _immutable_float64_array(self.forces_eV_per_A, name="forces_eV_per_A")
        if forces.ndim != 2 or forces.shape[1] != 3 or forces.shape[0] == 0:
            raise ValueError("forces_eV_per_A must have non-empty shape (N,3).")
        energy = float(self.energy_eV)
        if not np.isfinite(energy):
            raise ValueError("energy_eV must be finite.")
        geometry_sha256 = _digest(self.geometry_sha256, name="geometry_sha256")
        model_input_sha256 = _digest(self.model_input_sha256, name="model_input_sha256")
        configuration_sha256 = _digest(
            self.configuration_sha256, name="configuration_sha256"
        )
        scalar_contract_id = _nonempty_string(
            self.scalar_contract_id, name="scalar_contract_id"
        )
        device = _nonempty_string(self.device, name="device")
        provider_id = _optional_identity(self.provider_id, name="provider_id")
        profile_id = _optional_identity(self.profile_id, name="profile_id")
        verification_evidence_id = _optional_identity(
            self.verification_evidence_id, name="verification_evidence_id"
        )
        computation_dtype = _nonempty_string(
            self.computation_dtype, name="computation_dtype"
        )
        if computation_dtype not in _SUPPORTED_COMPUTATION_DTYPES:
            raise ValueError("computation_dtype must be 'float32' or 'float64'.")

        _validate_registered_torch(
            scalar_contract_id,
            provider_id,
            profile_id,
            verification_evidence_id,
            computation_dtype,
            force=True,
        )

        frozen_components = _component_energies(self.component_energies_eV)

        payload = {
            "derivative_policy_sha256": ANALYTIC_FORCE_DERIVATIVE_POLICY_SHA256,
            "forces_eV_per_A": forces.tolist(),
            "energy_eV": energy,
            "geometry_sha256": geometry_sha256,
            "model_input_sha256": model_input_sha256,
            "configuration_sha256": configuration_sha256,
            "scalar_contract_id": scalar_contract_id,
            "provider_id": provider_id,
            "profile_id": profile_id,
            "verification_evidence_id": verification_evidence_id,
            "device": device,
            "dtype": computation_dtype,
            "component_energies_eV": dict(frozen_components),
        }
        _bind_energy_accumulation(payload)
        object.__setattr__(self, "energy_accumulation_dtype",
                           payload.get("energy_accumulation_dtype", computation_dtype))
        object.__setattr__(self, "energy_accumulation_policy_id",
                           payload.get("energy_accumulation_policy_id"))
        expected_sha256 = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
        if self.evaluation_sha256 and self.evaluation_sha256 != expected_sha256:
            raise ValueError("evaluation_sha256 does not match analytic force content.")

        object.__setattr__(self, "forces_eV_per_A", forces)
        object.__setattr__(self, "energy_eV", energy)
        object.__setattr__(self, "geometry_sha256", geometry_sha256)
        object.__setattr__(self, "model_input_sha256", model_input_sha256)
        object.__setattr__(self, "configuration_sha256", configuration_sha256)
        object.__setattr__(self, "scalar_contract_id", scalar_contract_id)
        object.__setattr__(self, "provider_id", provider_id)
        object.__setattr__(self, "profile_id", profile_id)
        object.__setattr__(self, "verification_evidence_id", verification_evidence_id)
        object.__setattr__(self, "computation_dtype", computation_dtype)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "component_energies_eV", frozen_components)
        object.__setattr__(
            self,
            "derivative_policy_sha256",
            ANALYTIC_FORCE_DERIVATIVE_POLICY_SHA256,
        )
        object.__setattr__(self, "evaluation_sha256", expected_sha256)

    @property
    def derivative_method(self) -> str:
        return "torch-autograd"

    @property
    def dtype(self) -> str:
        return self.computation_dtype

    @property
    def storage_dtype(self) -> str:
        return "float64"


@dataclass(frozen=True, slots=True)
class AnalyticHVPEvaluation:
    """One detached direct-HVP evaluation composed with its force result.

    ``direction`` must be the probe values actually used by the producing
    computation. The producer, rather than this storage contract, owns any
    rounding into the computation dtype.  ``derivative_method`` is
    ``torch-autograd`` unless the HVP is the memory fallback
    ``central-difference-of-autograd-forces``.
    """

    force_evaluation: AnalyticForceEvaluation
    direction: np.ndarray
    hvp_eV_per_A2: np.ndarray
    evaluation_sha256: str = ""
    derivative_method: str = "torch-autograd"
    derivative_policy_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        policy_sha256 = _HVP_DERIVATIVE_POLICY_SHA256.get(self.derivative_method)
        if policy_sha256 is None:
            raise ValueError(
                f"Unsupported HVP derivative_method {self.derivative_method!r}."
            )
        force_evaluation = self.force_evaluation
        if type(force_evaluation) is not AnalyticForceEvaluation:
            raise TypeError("force_evaluation must be an AnalyticForceEvaluation.")
        try:
            # Reconstructing revalidates the nested content against its supplied
            # digest, including instances tampered with after initialization.
            force_evaluation = replace(force_evaluation)
        except (AttributeError, TypeError, ValueError) as exc:
            raise TypeError(
                "force_evaluation must be a valid AnalyticForceEvaluation."
            ) from exc

        shape = force_evaluation.forces_eV_per_A.shape
        direction = _immutable_float64_array(
            self.direction,
            name="direction",
            shape=shape,
        )
        hvp = _immutable_float64_array(
            self.hvp_eV_per_A2,
            name="hvp_eV_per_A2",
            shape=shape,
        )
        payload = {
            "derivative_policy_sha256": policy_sha256,
            "force_evaluation_sha256": force_evaluation.evaluation_sha256,
            "direction": direction.tolist(),
            "hvp_eV_per_A2": hvp.tolist(),
        }
        expected_sha256 = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
        if self.evaluation_sha256 and self.evaluation_sha256 != expected_sha256:
            raise ValueError("evaluation_sha256 does not match analytic HVP content.")

        object.__setattr__(self, "force_evaluation", force_evaluation)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "hvp_eV_per_A2", hvp)
        object.__setattr__(self, "derivative_policy_sha256", policy_sha256)
        object.__setattr__(self, "evaluation_sha256", expected_sha256)

    @property
    def energy_accumulation_dtype(self) -> str:
        return self.force_evaluation.energy_accumulation_dtype

    @property
    def energy_accumulation_policy_id(self) -> str | None:
        return self.force_evaluation.energy_accumulation_policy_id

    @property
    def computation_dtype(self) -> str:
        return self.force_evaluation.computation_dtype

    @property
    def dtype(self) -> str:
        return self.force_evaluation.dtype

    @property
    def storage_dtype(self) -> str:
        return self.force_evaluation.storage_dtype


__all__ = [
    "ANALYTIC_FORCE_DERIVATIVE_POLICY",
    "ANALYTIC_FORCE_DERIVATIVE_POLICY_SHA256",
    "ANALYTIC_HESSIAN_DERIVATIVE_POLICY",
    "ANALYTIC_HESSIAN_DERIVATIVE_POLICY_SHA256",
    "ANALYTIC_HVP_DERIVATIVE_POLICY",
    "ANALYTIC_HVP_DERIVATIVE_POLICY_SHA256",
    "AnalyticForceEvaluation",
    "AnalyticHessianEvaluation",
    "AnalyticHVPEvaluation",
    "FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY",
    "FORCE_DIFFERENCE_STEP_ANGSTROM",
    "FORCE_DIFFERENCE_HESSIAN_DERIVATIVE_POLICY_SHA256",
    "FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY",
    "FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY_SHA256",
]
