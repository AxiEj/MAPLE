"""One coordinate-connected Torch scalar for the pure frozen solution PES.

The legacy evaluator remains independent. This backend composes the same
zero-field MACE-POLAR energy/source, ddPCM, and legacy SMD-CDS equations;
forces and second derivatives are generated from their summed scalar. No
coordinate finite differences or compiled-solvent fallback are used here.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import InitVar, asdict, dataclass, field
import functools
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from maple.function.calculator.extra_correction.implicit.smd_cds import (
    BRANCH_A_COULOMB_OFFSET_ANGSTROM,
    BRANCH_A_COULOMB_SCALE,
)
from maple.function.route2_smd_profiles import (
    TORCH_PROFILE_VERSIONS,
    resolve_route2_smd_profile,
    route2_smd_profile_spec,
    torch_profile_name,
)
from maple.solvation.coupling.exact_gto import (
    mace_polar_learned_source_embedding_matrix,
)
from maple.solvation.coupling.state_equation import geometry_sha256
from maple.solvation.coupling.operator import source_files_sha256
from maple.solvation.derivatives.analytic import (
    FORCE_DIFFERENCE_STEP_ANGSTROM,
    AnalyticForceEvaluation,
    AnalyticHessianEvaluation,
    AnalyticHVPEvaluation,
)
from maple.solvation.models.base import model_input_sha256
from maple.solvation.api.scalar_registry import (
    MACE_POLAR_REALSPACE_NODE_FP64_V2,
    PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID,
    PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID,
)

_TEST_COMPONENTS_TOKEN = object()
_REGISTERED_BUILDER_TOKEN = object()
_REGISTERED_COLLECTION_FACTORY_TOKEN = object()
_SOURCE_CHARGE_ATOL_E = 1.0e-8  # Existing frozen-source charge contract.
_HESSIAN_PARITY_BUDGET_EV_A2 = 1.0e-4
_PROVIDER_ID = "maple.pure-macepolar-frozen-ddpcm-legacy-cds.torch-v3"
_SECOND_ORDER_CONTINUUM_LIMIT_BYTES = 4_000_000_000
_MODEL_RUNTIME_RESERVE_BYTES = 2 * 1024**3
_CUDA_MODEL_RUNTIME_RESERVE_BYTES = 512 * 1024**2

# Registered profile versions.  v3: FP64/l15/n1202 + DAREAL CDS (historical).
# v4: FP32/l5/n194 + DAREAL CDS (historical, archival).  v5: the v4 ddPCM
# equations and parameters with fast execution policies, and SMD-CDS on the
# smooth Lebedev accessible surface (a distinct scalar identity).
# v5-sm8ols-a: v5 execution with a different scalar, the exploratory neutral
# Branch-A candidate of docs/route2/CDS_FIRST_OLS_STATUS.md: ddPCM Coulomb radii
# 1.1 R_SMD(original solvent) + 0.10 A and the fitted SM8-form CDS on the v5
# smooth surface (sphere radius 0.95 Bondi + 0.4 A).  Opt-in only; never the
# default and without admission.
_SM8_OLS_A_VERSION = "v5-sm8ols-a"
_FP32_PROFILE_VERSIONS = frozenset({"v4", "v5", "v6", _SM8_OLS_A_VERSION})
# Versions with the v5 execution, resource, guard and Hessian policies.
_V5_EXECUTION_VERSIONS = frozenset({"v5", "v6", _SM8_OLS_A_VERSION})
_PROVIDER_IDS = {
    "v3": _PROVIDER_ID,
    "v4": "maple.pure-macepolar-frozen-ddpcm-legacy-cds.torch-v4",
    "v5": "maple.pure-macepolar-frozen-ddpcm-smooth-cds.torch-v5",
    "v6": "maple.pure-macepolar-frozen-ddpcm-smooth-cds.torch-v6",
    _SM8_OLS_A_VERSION: "maple.pure-macepolar-frozen-ddpcm-sm8ols-a-smooth-cds.torch-v5",
}
_VERIFICATION_EVIDENCE_IDS = {
    "v3": PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
    "v4": PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
    "v5": PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
    "v6": PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID,
    _SM8_OLS_A_VERSION: PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID,
}
# FP32 Hessian antisymmetry factor (budget = max(1e-4, factor*eps*max|H|)).
# v5: 1000 after the FP32-vs-FP64 Hessian audit of 2026-12-01 (ethanol,
# paracetamol, ibuprofen): FP32 error 1.5-2.5e-3 eV/A^2, same size as the raw
# antisymmetry (0.65-2.5e-3); harmonic frequencies within 0.039 cm^-1; FP64
# 5-72x slower.  v3/v4 keep the historical 100 (v3 is FP64: fixed 1e-4).
_HESSIAN_SAFETY_FACTORS = {
    "v3": 100.0,
    "v4": 100.0,
    "v5": 1000.0,
    "v6": 1000.0,
    _SM8_OLS_A_VERSION: 1000.0,
}
# V5 numerical Hessian fallback (``_force_difference_hessian``).  The step was
# chosen against FP64 analytic Hessians (2026-12-03): with FP32 force noise of
# ~1e-3 eV/A, h=0.0025/0.005/0.01 A gave max frequency errors of 5.5/5.7/12.7
# (ethanol), 13.3/3.6/5.0 (paracetamol) and -/6.4/8.7 cm^-1 (ibuprofen); a
# four-point stencil was no better at twice the cost.
_FD_HESSIAN_STEP_ANGSTROM = FORCE_DIFFERENCE_STEP_ANGSTROM
_FD_HESSIAN_MAX_BATCH = 32
# V5 analytic Hessians differentiate up to this many copies of the molecule in
# one disjoint batch (``_copy_batched_hessian``).  On CUDA the copy count is
# sized from the measured peak of one copy so that the batch uses at most this
# fraction of the memory available then: the static envelope underestimated
# the second-order MACE graph (measured ~29 MiB/atom/copy, RTX 4060, 2026-12-17)
# and an over-full WSL GPU spills to host memory instead of raising (ibuprofen
# with 8 copies: 57 s instead of 16 s).
_HESSIAN_COPY_BATCH_MAX = 32
_HESSIAN_MEMORY_FRACTION = 0.5
# V5 has no fixed dense-memory cap.  Every evaluation compares the continuum
# envelope plus the runtime reserve with the memory available now (free CUDA
# memory plus reusable cache, or host MemAvailable on CPU).  This nominal
# ceiling only keeps TorchDDPCM's positive-integer limit defined.  v3/v4 keep
# the historical 1 GB first-order and 4 GB second-order caps.
_V5_MAX_DENSE_BYTES = 1 << 40
_SECOND_ORDER_LIMIT_BYTES = {
    "v3": _SECOND_ORDER_CONTINUUM_LIMIT_BYTES,
    "v4": _SECOND_ORDER_CONTINUUM_LIMIT_BYTES,
    "v5": _V5_MAX_DENSE_BYTES,
    "v6": _V5_MAX_DENSE_BYTES,
    _SM8_OLS_A_VERSION: _V5_MAX_DENSE_BYTES,
}
# The continuum envelope does not model MACE-POLAR.  Measured whole-PES CUDA
# peaks exceeded it by up to 0.66 GiB for E+F (73-243 atoms) and 1.3 GiB for
# HVP (63-83 atoms) on (Ala)n peptides (RTX 4060, 2026-12-02), so the V5
# device-bound check adds this per-atom model reserve to the fixed reserve.
_V5_MODEL_RESERVE_BYTES_PER_ATOM = (4 * 1024**2, 4 * 1024**2, 20 * 1024**2)
_HISTORICAL_DDPCM_POLICIES = {
    "operator_assembly": "device-default",
    "stability_check": "full-spectrum-svd",
    "memory_policy": "retain",
    "topology_ambiguity": "reject",
}
# V5 records (does not reject) the FP32 ddPCM f=1 branch ambiguity and the
# MACE-POLAR neighbour-cutoff guard; user decision of 2026-12-02 (evidence in
# torch_ddpcm.py and models/mace_polar_torch.py).
# Since 2026-12-16 V5 on CUDA executes the same ddX 0.8.0 equations
# matrix-free: sparse overlap blocks of L, matrix-free D, block-Jacobi GMRES
# certified by the unpreconditioned residual, and exact adjoint first/second
# derivatives with O(N * P) memory.  FreeSolv 642 (CUDA FP32):
# |dG(matrix-free) - dG(dense batched-fp32)| <= 1.1e-5 kcal/mol; E+F 1.5-3.4x
# faster at 20-163 atoms and twice the largest molecule on an 8 GB GPU
# (bench-3routes-20261216).  Its CPU fallback is 14x slower than the dense
# batched assembly (ethanol), so V5 on CPU keeps the dense policy.  The V3/V4
# policies are unchanged.
_V5_CUDA_DDPCM_POLICIES = {
    "operator_assembly": "matrix-free",
    "stability_check": "residual-certified",
    "memory_policy": "adjoint",
    "topology_ambiguity": "warn",
}
_V5_CPU_DDPCM_POLICIES = {
    "operator_assembly": "batched-fp32",
    "stability_check": "guarded-lu-power-estimate",
    "memory_policy": "recompute-pair-chunks",
    "topology_ambiguity": "warn",
}


def registered_ddpcm_policies(version: str, device: object) -> dict[str, str]:
    """ddPCM execution policies of a registered profile version on a device."""

    if version not in _V5_EXECUTION_VERSIONS:
        return dict(_HISTORICAL_DDPCM_POLICIES)
    cpu = str(device) == "cpu"
    return dict(_V5_CPU_DDPCM_POLICIES if cpu else _V5_CUDA_DDPCM_POLICIES)


def _torch_profile_version(profile: str, kind: str) -> str:
    for version in TORCH_PROFILE_VERSIONS:
        if profile == torch_profile_name(kind, version):
            return version
    raise ValueError("Torch PES profile must match the requested device/version.")


def _registered_cds(version: str) -> tuple[type, type]:
    """Keep the CDS implementation and its configuration type paired."""
    if version == _SM8_OLS_A_VERSION:
        from maple.solvation.nonpolar.smooth_sm8_cds import SmoothSM8CDSConfig, TorchSmoothSM8CDS

        return TorchSmoothSM8CDS, SmoothSM8CDSConfig
    if version in {"v5", "v6"}:
        from maple.solvation.nonpolar.smooth_smd_cds import SmoothSMDCDSConfig, TorchSmoothSMDCDS

        return TorchSmoothSMDCDS, SmoothSMDCDSConfig
    from maple.solvation.nonpolar.legacy_smd_cds import LegacySMDCDSConfig, TorchLegacySMDCDS

    return TorchLegacySMDCDS, LegacySMDCDSConfig


def _registered_coulomb_radii(symbols, solvent: str, version: str) -> np.ndarray:
    """ddPCM Coulomb radii (Angstrom) of a registered profile version."""
    from maple.function.calculator.extra_correction.implicit.smd_cds import (
        smd_coulomb_radii,
    )

    radii = smd_coulomb_radii(symbols, solvent=solvent)
    if version == _SM8_OLS_A_VERSION:
        # Branch A: R = 1.1 R_SMD(original solvent) + 0.10 A, same operation
        # order as the private scan's candidate_radii.
        return BRANCH_A_COULOMB_SCALE * radii + BRANCH_A_COULOMB_OFFSET_ANGSTROM
    return radii


class _HVPTensors(NamedTuple):
    """Transient graph data, consumed by one public HVP return and never cached."""

    total: Any
    terms: dict[str, Any]
    central_gradient: Any
    product: Any
    probe: Any
    input_sha256: str
    direction_snapshot: np.ndarray


def _require_graph_inspection_api() -> None:
    import torch

    if not callable(getattr(torch.autograd.graph, "get_gradient_edge", None)):
        raise RuntimeError(
            "Torch v3 requires PyTorch >=2.2 with autograd.graph.get_gradient_edge; "
            "no legacy or finite-difference fallback is available."
        )


def _graph_has_path(output, target, *, stop_at=()) -> bool:
    """Check graph reachability without extra backward passes or detached probes.

    A tensor merely having ``requires_grad`` is insufficient: it may be a new
    detached leaf. Stopping at the source also distinguishes the continuum's
    explicit geometry path from the geometry path through model multipoles.
    """
    import torch

    if not output.requires_grad or not target.requires_grad:
        return False
    target_node = torch.autograd.graph.get_gradient_edge(target).node
    blocked = {torch.autograd.graph.get_gradient_edge(value).node for value in stop_at}
    pending = [torch.autograd.graph.get_gradient_edge(output).node]
    seen = set()
    while pending:
        node = pending.pop()
        if node is target_node:
            return True
        if node in seen or node in blocked:
            continue
        seen.add(node)
        pending.extend(child for child, _ in node.next_functions if child is not None)
    return False


def _available_host_memory_bytes() -> int:
    """Use Linux's reclaim-aware MemAvailable, not misleading free pages."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError) as error:
        raise RuntimeError(
            "Cannot establish the Torch v3 host-memory preflight."
        ) from error
    raise RuntimeError("Torch v3 memory preflight requires Linux MemAvailable.")


def _resource_preflight(
    continuum,
    device: str,
    limit_bytes: int = _SECOND_ORDER_CONTINUUM_LIMIT_BYTES,
    *,
    derivative_order: int = 2,
    members: int = 1,
) -> dict[str, object]:
    """Check one derivative order's continuum envelope against free memory.

    v3/v4 use it for the second backward only (4 GB cap; the first order keeps
    the unchanged 1 GB TorchDDPCM cap).  v5 uses it for every order with the
    nominal ceiling, so the device memory available now is the binding limit.
    The continuum estimate is an engineering envelope, not a formal allocator
    upper bound. The reserve covers the model, Python/autograd and runtime;
    an allocation failure still propagates and never triggers another backend.
    ``members`` evaluations of the molecule in one batched graph need the
    per-member continuum envelope and model reserve ``members`` times.
    """
    estimate = continuum.preflight_resources(
        derivative_order=derivative_order, limit_bytes=limit_bytes
    )
    order = ("energy", "first-order", "second-order")[derivative_order]
    host_available = _available_host_memory_bytes()
    reserve = (
        _MODEL_RUNTIME_RESERVE_BYTES
        if device == "cpu"
        else _CUDA_MODEL_RUNTIME_RESERVE_BYTES
    )
    member_reserve = (
        _V5_MODEL_RESERVE_BYTES_PER_ATOM[derivative_order] * estimate.atom_count
        if limit_bytes == _V5_MAX_DENSE_BYTES
        else 0
    )
    reserve += members * member_reserve
    required = members * estimate.conservative_peak_bytes + reserve
    if device == "cpu":
        available = host_available
    else:
        import torch

        free, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        available = int(free + reusable)
        if host_available < _MODEL_RUNTIME_RESERVE_BYTES:
            raise MemoryError(
                f"Insufficient host memory for the Torch {order} runtime."
            )
    if required > available:
        raise MemoryError(
            f"Torch {order} preflight requires an estimated {required} bytes "
            f"including runtime reserve, but {device} has {available} bytes available."
        )
    batch = {"batch_members": members} if members != 1 else {}
    return {
        **batch,
        "policy": (
            "torch-v3-second-order-memory-envelope-v1"
            if limit_bytes == _SECOND_ORDER_CONTINUUM_LIMIT_BYTES
            else "torch-v5-device-memory-envelope-v1"
        ),
        "continuum": asdict(estimate),
        "model_runtime_reserve_bytes": reserve,
        "host_runtime_reserve_bytes": _MODEL_RUNTIME_RESERVE_BYTES,
        "estimated_total_bytes": required,
        "device_available_bytes": available,
        "host_available_bytes": host_available,
        "claim_boundary": "engineering estimate, not a guaranteed allocator upper bound",
    }


# Historical name: v3/v4/v5 second-order call sites (and tests) patch this one.
_second_order_resource_preflight = _resource_preflight


@functools.lru_cache(maxsize=8)
def _cached_source_embedding(dtype_name: str, device_name: str):
    import torch

    dtype = getattr(torch, dtype_name.removeprefix("torch."))
    # The shared embedding must also be usable by future autograd calls.
    with torch.inference_mode(False):
        return torch.tensor(
            mace_polar_learned_source_embedding_matrix(),
            dtype=dtype,
            device=device_name,
        )


def _is_out_of_memory(error: BaseException) -> bool:
    """Device or host memory exhaustion.

    TorchScript-compiled MACE blocks re-raise a CUDA out-of-memory error as a
    plain ``RuntimeError``; it must take the same V5 fallback as
    ``torch.OutOfMemoryError`` instead of aborting the job.
    """
    import torch

    if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _component_hash(component: object) -> str:
    value = component.configuration_sha256()
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("Torch PES component configuration must be a SHA256 digest.")
    return value


def _pes_sources() -> tuple[tuple[str, str], ...]:
    """Bind the same implementations for single structures and collection members."""
    root = Path(__file__).resolve().parents[1]
    function = root.parent / "function"
    return source_files_sha256({
        "total_pes": Path(__file__),
        "cuda_execution": root / "experimental" / "cuda_execution.py",
        "analytic_result": root / "derivatives" / "analytic.py",
        "source_embedding": root / "coupling" / "exact_gto.py",
        "precision_policy": root / "numerical_precision.py",
        "smd_solvent_data": function / "smd_solvent_data.py",
        "scalar_registry": root / "api" / "scalar_registry.py",
        "smd_profiles": function / "route2_smd_profiles.py",
        "domain": function / "calculator" / "extra_correction" / "implicit" / "route2_domain.py",
    })


def mace_polar_torch_configuration_fingerprint(
    *, provider_id: str, scalar_contract_id: str, profile_id: str,
    symbols: tuple[str, ...], solvent: str, device: str, fp32: bool,
    component_hashes: tuple[str, str, str], testing: bool,
    hessian_safety_factor: float = 100.0,
    second_order_limit_bytes: int = _SECOND_ORDER_CONTINUUM_LIMIT_BYTES,
) -> str:
    """Return the sole canonical Torch PES configuration fingerprint."""
    return _sha({
        "provider": provider_id,
        "scalar": scalar_contract_id,
        "profile": profile_id,
        "symbols": symbols,
        "solvent": solvent,
        "device": device,
        "dtype": "float32" if fp32 else "float64",
        **({"energy_accumulation_policy_id": MACE_POLAR_REALSPACE_NODE_FP64_V2,
            "energy_accumulation_dtype": "float64"} if profile_id.endswith("-v6") else {}),
        "components": component_hashes,
        "embedding": mace_polar_learned_source_embedding_matrix().tolist(),
        "source_charge_policy": "fp32-roundoff-scaled" if fp32 else "fixed-1e-8",
        "source_charge_atol_e": _SOURCE_CHARGE_ATOL_E,
        "base_absolute_antisymmetry_budget_eV_per_A2": _HESSIAN_PARITY_BUDGET_EV_A2,
        "hessian_antisymmetry_policy": (
            f"max(1e-4,{hessian_safety_factor:g}eps*maxabsH)"
            if fp32
            else "fixed-1e-4"
        ),
        "second_order_continuum_limit_bytes": second_order_limit_bytes,
        "model_runtime_reserve_bytes": _MODEL_RUNTIME_RESERVE_BYTES,
        "cuda_model_runtime_reserve_bytes": _CUDA_MODEL_RUNTIME_RESERVE_BYTES,
        "source_files_sha256": _pes_sources(),
        "engineering_test_injection": testing,
    })


@dataclass(frozen=True, slots=True)
class MACEPolarTorchPES:
    """Explicit experimental total PES with a fixed component configuration."""

    model: object
    continuum: object
    solvent_term: object
    symbols: tuple[str, ...]
    device: str = "cpu"
    solvent: str = "water"
    _testing_token: InitVar[object | None] = None
    _builder_token: InitVar[object | None] = None
    requested_profile: InitVar[str | None] = None
    _fp32: bool = field(init=False, repr=False)
    _version: str = field(init=False, repr=False)
    scalar_contract_id: str = field(init=False)
    profile_id: str = field(init=False)
    provider_id: str = field(init=False, default=_PROVIDER_ID)
    _component_hashes: tuple[str, str, str] = field(init=False, repr=False)
    _configuration_hash: str = field(init=False, repr=False)
    _testing: bool = field(init=False, repr=False)

    def __post_init__(self, _testing_token, _builder_token, requested_profile) -> None:
        import torch

        _require_graph_inspection_api()
        device = "cuda:0" if self.device == "cuda" else str(self.device)
        if device != "cpu" and not (
            device.startswith("cuda:") and device[5:].isdigit()
        ):
            raise ValueError("Torch PES requires explicit cpu or cuda:N device.")
        if device.startswith("cuda:"):
            from .cuda_execution import prepare_cuda_execution

            prepare_cuda_execution()
            if (
                not torch.cuda.is_available()
                or int(device[5:]) >= torch.cuda.device_count()
            ):
                raise ValueError(f"Requested Torch PES device {device} is unavailable.")
        kind = "cpu" if device == "cpu" else "cuda"
        selected = (
            torch_profile_name(kind, "v3")
            if requested_profile is None
            else requested_profile
        )
        version = _torch_profile_version(selected, kind)
        fp32 = version in _FP32_PROFILE_VERSIONS
        object.__setattr__(self, "_fp32", fp32)
        object.__setattr__(self, "_version", version)
        symbols = tuple(self.symbols)
        if not symbols or any(not isinstance(symbol, str) for symbol in symbols):
            raise ValueError("Torch PES requires a nonempty ordered symbols tuple.")
        testing = _testing_token is _TEST_COMPONENTS_TOKEN
        if _testing_token is not None and not testing:
            raise ValueError("Invalid private Torch PES component injection token.")
        if not testing and _builder_token is not _REGISTERED_BUILDER_TOKEN:
            raise ValueError(
                "Registered Torch PES construction requires "
                "build_smd_mace_polar_torch_pes; arbitrary components cannot "
                "receive a registered scientific identity."
            )
        if not testing:
            from maple.solvation.continuum.torch_ddpcm import TorchDDPCM
            from maple.solvation.models.mace_polar_torch import (
                MACEPolarTorchGraphAdapter,
            )
            from maple.solvation.models.mace_polar_fp32 import MACEPolarFP32Adapter

            if not (
                isinstance(
                    self.model,
                    MACEPolarFP32Adapter if fp32 else MACEPolarTorchGraphAdapter,
                )
                and isinstance(self.continuum, TorchDDPCM)
                and isinstance(self.solvent_term, _registered_cds(version)[0])
            ):
                raise TypeError(
                    "Registered Torch PES requires the exact Torch components."
                )
            expected_sum = MACE_POLAR_REALSPACE_NODE_FP64_V2 if version == "v6" else None
            if getattr(self.model, "energy_accumulation_policy_id", None) != expected_sum:
                raise ValueError("Model energy accumulation policy does not match the profile.")
            expected_policies = registered_ddpcm_policies(version, device)
            if self.continuum.execution_policies != expected_policies:
                raise ValueError(
                    "Registered Torch PES continuum execution policies do not "
                    "match the profile."
                )
        if str(self.model.device) != device or str(self.model.dtype).removeprefix(
            "torch."
        ) != ("float32" if fp32 else "float64"):
            raise ValueError(
                "Torch PES model must match the requested device and profile dtype."
            )
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "_testing", testing)
        if not testing:
            expected_dtype = torch.float32 if fp32 else torch.float64
            if (
                self.continuum.dtype is not expected_dtype
                or self.solvent_term.dtype is not expected_dtype
            ):
                raise ValueError("Torch PES components must share the profile dtype.")
            object.__setattr__(self, "provider_id", _PROVIDER_IDS[version])
        else:
            object.__setattr__(
                self, "provider_id", "unregistered-engineering-test-torch-pes"
            )
        object.__setattr__(
            self,
            "profile_id",
            (f"unregistered-engineering-test-torch-{kind}" if testing else selected),
        )
        object.__setattr__(
            self,
            "scalar_contract_id",
            (
                f"unregistered-engineering-test-torch-{kind}"
                if testing
                else route2_smd_profile_spec(selected).scalar_contract_id
            ),
        )
        object.__setattr__(self, "_component_hashes", self._current_component_hashes())
        object.__setattr__(
            self, "_configuration_hash", self._configuration_for(self._component_hashes)
        )

    @classmethod
    def _for_testing(cls, **kwargs):
        """Private engineering injection; public construction binds real components."""
        return cls(**kwargs, _testing_token=_TEST_COMPONENTS_TOKEN)

    def _current_component_hashes(self) -> tuple[str, str, str]:
        return tuple(
            _component_hash(component)
            for component in (self.model, self.continuum, self.solvent_term)
        )

    def _configuration_for(self, component_hashes: tuple[str, str, str]) -> str:
        return mace_polar_torch_configuration_fingerprint(
            provider_id=self.provider_id,
            scalar_contract_id=self.scalar_contract_id,
            profile_id=self.profile_id,
            symbols=self.symbols,
            solvent=self.solvent,
            device=self.device,
            fp32=self._fp32,
            component_hashes=component_hashes,
            testing=self._testing,
            hessian_safety_factor=_HESSIAN_SAFETY_FACTORS[self._version],
            second_order_limit_bytes=_SECOND_ORDER_LIMIT_BYTES[self._version],
        )

    def configuration_sha256(self) -> str:
        if self._configuration_for(self._current_component_hashes()) != self._configuration_hash:
            raise RuntimeError(
                "Torch PES component or implementation configuration changed."
            )
        return self._configuration_hash

    def _execution_context(self):
        if self.device == "cpu":
            return nullcontext()
        from .cuda_execution import cuda_model_execution

        # The context intentionally spans both reverse passes, not only forward.
        return cuda_model_execution()

    def _validate_structure(self, atoms) -> None:
        if tuple(atoms.get_chemical_symbols()) != self.symbols:
            raise ValueError("Torch PES ordered symbols changed.")
        # Test doubles have an unregistered profile_id, but must obey the
        # same chemical domain (notably the neutral-only SM8 fit).
        kind = "cpu" if self.device == "cpu" else "cuda"
        route2_smd_profile_spec(torch_profile_name(kind, self._version)).validate_atoms(atoms)

    def _positions(self, atoms, *, requires_grad: bool):
        """Leaf coordinates ``(N,3)``; a list of B structures gives ``(B,N,3)``."""
        import torch

        self.configuration_sha256()
        members = atoms if isinstance(atoms, list) else [atoms]
        for member in members:
            self._validate_structure(member)
        if self._version in _V5_EXECUTION_VERSIONS and not self._testing:
            _resource_preflight(
                self.continuum,
                self.device,
                derivative_order=1,
                limit_bytes=_V5_MAX_DENSE_BYTES,
                members=len(members),
            )
        coordinates = (
            np.stack([member.get_positions() for member in members])
            if isinstance(atoms, list)
            else atoms.get_positions()
        )
        return torch.tensor(
            coordinates,
            dtype=torch.float32 if self._fp32 else torch.float64,
            device=self.device,
            requires_grad=requires_grad,
        )

    def _energy_components(self, atoms, positions):
        """Return ``(total, terms, source)``; batched for a list of structures.

        With ``atoms`` a list of B structures and ``positions`` ``(B,N,3)``
        (V5/V6), every term is ``[B]``: one MACE batch of disjoint graphs and the
        batched ddPCM/CDS functionals, each member exactly its own scalar.
        """
        import torch

        batched = isinstance(atoms, list)
        members = atoms if batched else [atoms]
        if batched:
            vacuum, learned = self.model.energy_source_torch_batch(atoms, positions)
        else:
            vacuum, learned = self.model.energy_source_torch(atoms, positions)
        if (
            not torch.is_tensor(learned)
            or learned.shape != (*positions.shape[:-1], 4)
            or learned.dtype != positions.dtype
            or learned.device != positions.device
            or not bool(torch.isfinite(learned).all())
        ):
            raise RuntimeError(
                "Torch source has invalid shape, dtype, device or values."
            )
        from maple.solvation.numerical_precision import source_charge_tolerance
        from maple.solvation.models.base import model_charge_and_multiplicity

        if batched:
            # One batched device->host transfer for all members' charge checks,
            # matching source_charge_tolerance() exactly.
            from maple.solvation.numerical_precision import (
                BASE_SOURCE_CHARGE_TOLERANCE_E,
                SOURCE_CHARGE_ACCUMULATION_SAFETY,
            )

            charges_all = learned[..., 0].detach()
            charge_sums = charges_all.sum(dim=-1).cpu().tolist()
            if self._fp32:
                sum_abs_all = charges_all.abs().sum(dim=-1).cpu().tolist()
                u = float(torch.finfo(torch.float32).eps) / 2.0
                k = int(charges_all.shape[-1]) - 1
                ku = k * u
                if ku >= 1.0:
                    raise ValueError(
                        "charge tensor is too large for the summation error model."
                    )
                gamma = ku / (1.0 - ku)
            for index, member in enumerate(members):
                charge_tolerance = (
                    max(
                        BASE_SOURCE_CHARGE_TOLERANCE_E,
                        SOURCE_CHARGE_ACCUMULATION_SAFETY
                        * gamma
                        * float(sum_abs_all[index]),
                    )
                    if self._fp32
                    else _SOURCE_CHARGE_ATOL_E
                )
                requested_charge, _ = model_charge_and_multiplicity(member)
                source_charge = float(charge_sums[index])
                if abs(source_charge - requested_charge) > charge_tolerance:
                    raise RuntimeError(
                        "Torch source violates the molecular charge contract "
                        f"(source={source_charge:.8g} e, requested={requested_charge} e, "
                        f"tolerance={charge_tolerance:.3e} e)."
                    )
        else:
            charges = learned[:, 0]
            charge_tolerance = (
                source_charge_tolerance(charges)
                if self._fp32
                else _SOURCE_CHARGE_ATOL_E
            )
            requested_charge, _ = model_charge_and_multiplicity(members[0])
            source_charge = float(charges.sum().detach())
            if abs(source_charge - requested_charge) > charge_tolerance:
                raise RuntimeError(
                    "Torch source violates the molecular charge contract "
                    f"(source={source_charge:.8g} e, requested={requested_charge} e, "
                    f"tolerance={charge_tolerance:.3e} e)."
                )
        if positions.requires_grad and not _graph_has_path(learned, positions):
            raise RuntimeError("MACE source is disconnected from the coordinate graph.")
        embedding = _cached_source_embedding(str(positions.dtype), str(positions.device))
        source = learned @ embedding.T

        ddpcm_energy = (
            self.continuum.energy_torch_batch(positions, source)
            if batched
            else self.continuum.energy_torch(positions, source)
        )
        cds_energy = (
            self.solvent_term.energy_torch_batch(positions)
            if batched
            else self.solvent_term.energy_torch(positions)
        )

        energies = {
            "vacuum": vacuum,
            "ddpcm": ddpcm_energy,
            "cds": cds_energy,
        }
        for name, energy in energies.items():
            expected_dtype = (
                torch.float64 if self._version == "v6" and name == "vacuum" else positions.dtype
            )
            if (
                not torch.is_tensor(energy)
                or energy.shape != positions.shape[:-2]
                or energy.device != positions.device
                or energy.dtype != expected_dtype
                or not bool(torch.isfinite(energy).all())
            ):
                raise RuntimeError(
                    f"{name} must return a finite scalar on the coordinate device."
                )
            if positions.requires_grad and not _graph_has_path(energy, positions):
                raise RuntimeError(
                    f"{name} energy is disconnected from the differentiable graph."
                )
        if positions.requires_grad:
            if not _graph_has_path(energies["ddpcm"], source):
                raise RuntimeError(
                    "ddPCM energy is disconnected from the source graph."
                )
            if not _graph_has_path(energies["ddpcm"], positions, stop_at=(source,)):
                raise RuntimeError("ddPCM lacks its explicit coordinate graph path.")
        # The derivatives come from this same graph, including the two casts.
        if self._version == "v6":
            total = vacuum + ddpcm_energy.double() + cds_energy.double()
        else:
            total = vacuum + ddpcm_energy + cds_energy
        return total, energies, source

    def get_potential_energy(self, atoms) -> float:
        with self._execution_context():
            positions = self._positions(atoms, requires_grad=False)
            total, _, _ = self._energy_components(atoms, positions)
            result = float(total.detach())
            self.configuration_sha256()
            return result

    def get_solvation_energy(self, atoms) -> float:
        with self._execution_context():
            positions = self._positions(atoms, requires_grad=False)
            _, terms, _ = self._energy_components(atoms, positions)
            if self._version == "v6":
                solvent = terms["ddpcm"].double() + terms["cds"].double()
            else:
                solvent = terms["ddpcm"] + terms["cds"]
            result = float(solvent.detach())
            self.configuration_sha256()
            return result

    def evaluate_forces(self, atoms) -> AnalyticForceEvaluation:
        """Return energy and analytic forces from one transient forward graph."""
        import torch

        with self._execution_context():
            input_sha256 = model_input_sha256(atoms)
            positions = self._positions(atoms, requires_grad=True)
            total, terms, _ = self._energy_components(atoms, positions)
            gradient = torch.autograd.grad(total, positions)[0]
            return self._force_evaluation_from_graph(
                atoms, total, terms, gradient, input_sha256
            )

    @property
    def native_batch(self) -> bool:
        """V5/V6 evaluate several geometries of the molecule in one graph."""
        return self._version in _V5_EXECUTION_VERSIONS

    def evaluate_forces_batch(self, atoms_list) -> list[AnalyticForceEvaluation]:
        """Energies and analytic forces of B geometries of this molecule (V5/V6).

        One forward graph holds every member (a MACE batch of disjoint graphs
        and the batched ddPCM/CDS functionals); one reverse pass of
        ``sum_b E_b`` gives each member's gradient, because no member depends
        on another member's coordinates.  The records equal ``evaluate_forces``
        to FP32 rounding of the batched kernels.
        """
        import torch

        if self._version not in _V5_EXECUTION_VERSIONS:
            raise NotImplementedError("Batched Torch PES evaluation requires V5 or V6.")
        members = list(atoms_list)
        if not members:
            raise ValueError("atoms_list must contain at least one structure.")
        with self._execution_context():
            input_sha256 = [model_input_sha256(atoms) for atoms in members]
            positions = self._positions(members, requires_grad=True)
            totals, terms, _ = self._energy_components(members, positions)
            gradient = torch.autograd.grad(totals.sum(), positions)[0]
            self.configuration_sha256()
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError("Torch total-PES coordinate gradient is not finite.")
            totals_host = totals.detach().cpu().tolist()
            terms_host = {
                name: value.detach().cpu().tolist() for name, value in terms.items()
            }
            forces_host = (-gradient.detach()).cpu().numpy()
            results = []
            for index, atoms in enumerate(members):
                if model_input_sha256(atoms) != input_sha256[index]:
                    raise RuntimeError(
                        "Torch PES model inputs changed during force evaluation."
                    )
                results.append(
                    AnalyticForceEvaluation(
                        energy_eV=float(totals_host[index]),
                        forces_eV_per_A=forces_host[index],
                        geometry_sha256=geometry_sha256(atoms),
                        model_input_sha256=input_sha256[index],
                        configuration_sha256=self._configuration_hash,
                        scalar_contract_id=self.scalar_contract_id,
                        device=self.device,
                        component_energies_eV={
                            name: float(values[index])
                            for name, values in terms_host.items()
                        },
                        provider_id=self.provider_id,
                        profile_id=self.profile_id,
                        verification_evidence_id=_VERIFICATION_EVIDENCE_IDS[
                            self._version
                        ],
                        computation_dtype="float32" if self._fp32 else "float64",
                    )
                )
            return results

    def _force_evaluation_from_graph(
        self,
        atoms,
        total,
        terms,
        gradient,
        input_sha256: str,
    ) -> AnalyticForceEvaluation:
        """Detach a first derivative already computed by a force or HVP request."""
        import torch

        if not bool(torch.isfinite(gradient).all()):
            raise RuntimeError("Torch total-PES coordinate gradient is not finite.")
        self.configuration_sha256()
        if model_input_sha256(atoms) != input_sha256:
            raise RuntimeError(
                "Torch PES model inputs changed during force evaluation."
            )
        return AnalyticForceEvaluation(
            energy_eV=float(total.detach()),
            forces_eV_per_A=-gradient.detach().cpu().numpy(),
            geometry_sha256=geometry_sha256(atoms),
            model_input_sha256=input_sha256,
            configuration_sha256=self._configuration_hash,
            scalar_contract_id=self.scalar_contract_id,
            device=self.device,
            component_energies_eV={
                name: float(value.detach()) for name, value in terms.items()
            },
            provider_id=self.provider_id,
            profile_id=self.profile_id,
            verification_evidence_id=_VERIFICATION_EVIDENCE_IDS[self._version],
            computation_dtype="float32" if self._fp32 else "float64",
        )

    def get_forces(self, atoms) -> np.ndarray:
        evaluation = self.evaluate_forces(atoms)
        # Result records normalize immutable storage to FP64. Preserve the
        # standalone compatibility API's original computation-dtype array.
        dtype = np.float32 if self._fp32 else np.float64
        return np.array(evaluation.forces_eV_per_A, dtype=dtype, copy=True)

    @staticmethod
    def _gradient_derivative(value, positions, *, retain_graph: bool):
        """Exact zero for an analytically constant gradient, never an FD fallback."""
        import torch

        if not value.requires_grad:
            return torch.zeros_like(positions)
        derivative = torch.autograd.grad(
            value, positions, retain_graph=retain_graph, allow_unused=True
        )[0]
        return torch.zeros_like(positions) if derivative is None else derivative

    def _hessian_rows(self, entries, positions) -> Any:
        """Return all Hessian rows ``d(dE/dx_i)/dx`` (V3/V4), one reverse pass each."""
        import torch

        count = entries.numel()
        rows = [
            self._gradient_derivative(
                value, positions, retain_graph=index + 1 < count
            ).reshape(-1)
            for index, value in enumerate(entries)
        ]
        return torch.stack(rows)

    def _copy_batched_hessian(self, atoms) -> tuple[Any, int, dict[str, object]]:
        """V5/V6 Hessian from K copies of the molecule in one disjoint batch.

        ``E_K = sum_b E(X_b)`` over K identical copies.  No term couples two
        members (disjoint MACE graphs; ddPCM and CDS are evaluated per member,
        a CDS neighbour beyond the cutoff contributing the exact factor 1), so
        ``d2E_K/dX_b dX_c = 0`` for ``b != c`` and the reverse pass of
        ``sum_b dE_K/dX_b[i_b]`` returns row ``i_b`` of the Hessian in copy
        ``b``: K exact rows per pass, without vmap (the native CUDA/Triton
        ddPCM and smooth-SASA kernels have no vmap rule; they batch over
        members).  Rows equal single-copy rows up to FP32 summation order of
        the batched kernels.

        On CUDA the first row is computed with one copy while its peak memory
        is measured; K is then the number of such copies that fits in
        ``_HESSIAN_MEMORY_FRACTION`` of the memory available (at most
        ``_HESSIAN_COPY_BATCH_MAX``).  Elsewhere K starts at the maximum and is
        halved until the second-order preflight admits it.  An out-of-memory
        batch is halved and the remaining rows are recomputed; failure with one
        copy propagates (``evaluate_hessian`` then uses force differences).
        Returns ``(hessian, largest K used, resources)``.
        """
        import torch

        count = 3 * len(atoms)
        limit = _SECOND_ORDER_LIMIT_BYTES[self._version]
        rows = []
        measured = self.device != "cpu" and not self._testing and count > 1
        if self._testing:
            resources = {"engineering_test_injection": True}
            copies = min(_HESSIAN_COPY_BATCH_MAX, count)
        elif measured:
            resources = _resource_preflight(self.continuum, self.device, limit)
            torch.cuda.synchronize(self.device)
            baseline = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            rows.append(self._rows_from_copies(atoms, 1, count, 0, 1))
            per_copy = max(1, torch.cuda.max_memory_allocated(self.device) - baseline)
            free, _ = torch.cuda.mem_get_info(self.device)
            reusable = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(
                self.device
            )
            copies = int(
                max(1, min(_HESSIAN_COPY_BATCH_MAX, count - 1,
                           _HESSIAN_MEMORY_FRACTION * (free + reusable) // per_copy))
            )
            resources = {
                **resources,
                "hessian_copy_policy": "measured-one-copy-peak-v1",
                "measured_peak_bytes_per_copy": int(per_copy),
                "memory_fraction": _HESSIAN_MEMORY_FRACTION,
            }
        else:
            copies = min(_HESSIAN_COPY_BATCH_MAX, count)
            while True:
                try:
                    resources = _resource_preflight(
                        self.continuum, self.device, limit, members=copies
                    )
                    break
                except MemoryError:
                    if copies == 1:
                        raise
                    copies //= 2
        largest = 1
        done = sum(int(block.shape[0]) for block in rows)
        while done < count:
            try:
                block = self._rows_from_copies(atoms, copies, count, done, count)
            except Exception as error:
                if copies == 1 or not _is_out_of_memory(error):
                    raise
                block = None
            if block is None:
                # Outside the handler, so the failed graph is released first.
                if self.device != "cpu":
                    torch.cuda.empty_cache()
                copies //= 2
                continue
            rows.append(block)
            largest = max(largest, copies)
            done = count
        return torch.cat(rows), largest, resources

    def _rows_from_copies(self, atoms, copies: int, count: int, start: int, stop: int) -> Any:
        """Hessian rows ``start..stop-1`` from ``copies`` disjoint copies, K rows per pass."""
        import torch

        members = [atoms] * copies
        positions = self._positions(members, requires_grad=True)
        total, _, _ = self._energy_components(members, positions)
        gradient = torch.autograd.grad(
            total.sum(), positions, create_graph=True
        )[0].reshape(copies, count)
        member = torch.arange(copies, device=positions.device)
        rows = []
        for first in range(start, stop, copies):
            size = min(copies, stop - first)
            selected = gradient[member[:size], first + member[:size]].sum()
            block = (
                torch.autograd.grad(
                    selected,
                    positions,
                    retain_graph=first + size < stop,
                    allow_unused=True,
                )[0]
                if selected.requires_grad
                else None
            )
            rows.append(
                torch.zeros((size, count), dtype=positions.dtype, device=positions.device)
                if block is None
                else block.reshape(copies, count)[:size]
            )
        return torch.cat(rows)

    def evaluate_hvp(self, atoms, direction) -> AnalyticHVPEvaluation:
        """Evaluate HVP and its central energy/forces from one transient graph.

        V5/V6 fall back to a force-difference HVP (``_force_difference_hvp``)
        when the second-order memory preflight fails or the device runs out of
        memory; the record states the method.
        """
        if self._version not in _V5_EXECUTION_VERSIONS:
            tensors = self._evaluate_hvp_tensors(
                atoms, direction, include_central_force=True
            )
        else:
            import torch

            try:
                tensors = self._evaluate_hvp_tensors(
                    atoms, direction, include_central_force=True
                )
            except Exception as error:
                if not _is_out_of_memory(error):
                    raise
                tensors = None
            if tensors is None:
                if self.device != "cpu":
                    torch.cuda.empty_cache()
                evaluation = self._force_difference_hvp(atoms, direction)
                warnings.warn(
                    f"{self._version.upper()} analytic HVP unavailable (memory); used central "
                    "differences of analytic forces.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return evaluation
        evaluation = AnalyticHVPEvaluation(
            force_evaluation=self._force_evaluation_from_graph(
                atoms,
                tensors.total,
                tensors.terms,
                tensors.central_gradient,
                tensors.input_sha256,
            ),
            direction=tensors.probe.detach().cpu().numpy(),
            hvp_eV_per_A2=tensors.product.detach().cpu().numpy(),
        )
        self._validate_hvp_request(atoms, direction, tensors)
        return evaluation

    def _force_difference_hvp(self, atoms, direction) -> AnalyticHVPEvaluation:
        """``Hv = -|v| (F(x + h u) - F(x - h u)) / 2h`` with ``u = v/|v|``.

        Three analytic force evaluations (central, +h, -h) at first-order
        memory.  ``h`` is bound by the record's derivative policy and equals
        the audited force-difference Hessian step.
        """
        from maple.solvation.derivatives.analytic import (
            FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY,
        )

        vector = np.array(direction, dtype=np.float64, copy=True, order="C")
        if vector.shape != (len(self.symbols), 3) or not np.all(np.isfinite(vector)):
            raise ValueError("HVP direction must be finite with shape (N,3).")
        # The probe actually used, rounded like the analytic path's probe.
        probe = vector.astype(np.float32 if self._fp32 else np.float64)
        central = self.evaluate_forces(atoms)
        norm = float(np.linalg.norm(probe.astype(np.float64)))
        hvp = np.zeros_like(vector)
        if norm > 0.0:
            step = float(FORCE_DIFFERENCE_HVP_DERIVATIVE_POLICY["step_angstrom"])
            unit = probe.astype(np.float64) / norm
            displaced = []
            for sign in (1.0, -1.0):
                member = atoms.copy()
                member.set_positions(
                    atoms.get_positions() + sign * step * unit, apply_constraint=False
                )
                displaced.append(member)
            if self._kink_columns(atoms, displaced):
                raise RuntimeError(
                    "Force-difference HVP unavailable: the displacement stencil "
                    "crosses a ddPCM normalizer branch."
                )
            forces = [
                self.evaluate_forces(member).forces_eV_per_A for member in displaced
            ]
            hvp = -norm * (forces[0] - forces[1]) / (2.0 * step)
        if not np.array_equal(np.asarray(direction, dtype=np.float64), vector):
            raise RuntimeError("HVP direction changed during evaluation.")
        return AnalyticHVPEvaluation(
            force_evaluation=central,
            direction=probe,
            hvp_eV_per_A2=hvp,
            derivative_method="central-difference-of-autograd-forces",
        )

    def _evaluate_hvp_tensors(self, atoms, direction, *, include_central_force: bool):
        """Share the forward, not two numerically distinct reverse-mode paths.

        Legacy forces use create_graph=False; the gradient for a direct HVP
        needs create_graph=True. Reusing the latter for forces changes FP32
        rounding. A composed request therefore retains the original force
        reverse pass on this same forward graph. A standalone HVP omits it.
        The returned tensors are transient and are never retained on the PES.
        """
        import torch

        vector = np.array(direction, dtype=np.float64, copy=True, order="C")
        if vector.shape != (len(self.symbols), 3) or not np.all(np.isfinite(vector)):
            raise ValueError("HVP direction must be finite with shape (N,3).")
        with self._execution_context():
            if not self._testing:
                _second_order_resource_preflight(
                    self.continuum, self.device, _SECOND_ORDER_LIMIT_BYTES[self._version]
                )
            input_sha256 = model_input_sha256(atoms)
            positions = self._positions(atoms, requires_grad=True)
            total, terms, _ = self._energy_components(atoms, positions)
            central_gradient = (
                torch.autograd.grad(
                    total, positions, create_graph=False, retain_graph=True
                )[0]
                if include_central_force
                else None
            )
            gradient = torch.autograd.grad(total, positions, create_graph=True)[0]
            probe = torch.tensor(vector, dtype=positions.dtype, device=positions.device)
            product = self._gradient_derivative(
                (gradient * probe).sum(), positions, retain_graph=False
            )
            if not bool(torch.isfinite(product).all()):
                raise RuntimeError(
                    "Torch total-PES Hessian-vector product is not finite."
                )
            if central_gradient is not None and not bool(
                torch.isfinite(central_gradient).all()
            ):
                raise RuntimeError("Torch total-PES coordinate gradient is not finite.")
            return _HVPTensors(
                total, terms, central_gradient, product, probe, input_sha256, vector
            )

    def _validate_hvp_request(self, atoms, direction, tensors: _HVPTensors) -> None:
        """Recheck the complete request after public result materialization."""
        self.configuration_sha256()
        if model_input_sha256(atoms) != tensors.input_sha256:
            raise RuntimeError("Torch PES model inputs changed during HVP evaluation.")
        if not np.array_equal(
            np.asarray(direction, dtype=np.float64), tensors.direction_snapshot
        ):
            raise RuntimeError("HVP direction changed during evaluation.")

    def hessian_vector_product(self, atoms, direction) -> np.ndarray:
        if self._version in _V5_EXECUTION_VERSIONS:
            import torch

            try:
                tensors = self._evaluate_hvp_tensors(
                    atoms, direction, include_central_force=False
                )
            except Exception as error:
                if not _is_out_of_memory(error):
                    raise
                tensors = None
            if tensors is None:
                if self.device != "cpu":
                    torch.cuda.empty_cache()
                result = self._force_difference_hvp(
                    atoms, direction
                ).hvp_eV_per_A2.copy()
                warnings.warn(
                    f"{self._version.upper()} analytic HVP unavailable (memory); used central "
                    "differences of analytic forces.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return result
        else:
            tensors = self._evaluate_hvp_tensors(
                atoms, direction, include_central_force=False
            )
        result = tensors.product.detach().cpu().numpy().copy()
        self._validate_hvp_request(atoms, direction, tensors)
        return result

    def evaluate_hessian(self, atoms) -> AnalyticHessianEvaluation:
        """Return the analytic Hessian; V5/V6 fall back to force differences.

        When the V5/V6 second-order memory preflight rejects the analytic Hessian
        or it runs out of device memory, the Hessian is formed from central
        differences of analytic forces (``_force_difference_hessian``), which
        needs only first-order memory.  The record states the method.
        """
        if self._version not in _V5_EXECUTION_VERSIONS:
            return self._analytic_hessian(atoms)
        import torch

        try:
            return self._analytic_hessian(atoms)
        except Exception as error:
            if not _is_out_of_memory(error):
                raise
            # Leaving the handler releases the failed graph before the retry.
            reason = f"{type(error).__name__}: {error}"
        if self.device != "cpu":
            torch.cuda.empty_cache()
        evaluation = self._force_difference_hessian(atoms, reason)
        diagnostics = evaluation.diagnostics
        warnings.warn(
            f"{self._version.upper()} analytic Hessian unavailable ({reason}); used central "
            "differences of analytic forces (h="
            f"{diagnostics['finite_difference_step_angstrom']:g} A); "
            f"{diagnostics['normalizer_kink_column_count']} of "
            f"{3 * len(atoms)} columns cross a ddPCM f=1 kink.",
            RuntimeWarning,
            stacklevel=2,
        )
        return evaluation

    def _observation_diagnostics(self, atoms, positions, source) -> dict:
        """A detached *second* observation; it never supplies a derivative.

        It avoids retaining graphs/mutable caches inside scalar providers.
        """
        return {
            "ddpcm": self.continuum.diagnostics(positions.detach(), source.detach()),
            "cds": asdict(
                self.solvent_term.evaluate_torch(positions.detach()).diagnostics
            ),
            "model_topology": self.model.topology_diagnostics(atoms),
            "model_provenance": self.model.metadata(),
        }

    def _force_difference_hessian(self, atoms, reason: str) -> AnalyticHessianEvaluation:
        """Hessian columns from central differences of analytic forces (V5/V6).

        ``H[:, j] = -(F(x + h e_j) - F(x - h e_j)) / 2h`` with
        ``h = _FD_HESSIAN_STEP_ANGSTROM`` for every Cartesian coordinate ``j``.
        The 6N displaced force evaluations run in batches
        (``evaluate_forces_batch``) whose width halves on a memory error, so
        only first-order memory is needed.  Energy and forces are the analytic
        values at ``x``.  The raw (unsymmetrized) matrix is recorded; its
        antisymmetry measures the difference error.  FP32 force noise bounds
        the accuracy: about 1 cm^-1 mean and 4-6 cm^-1 maximum frequency error
        against the FP64 analytic Hessian, against 0.04 cm^-1 for the analytic
        FP32 Hessian (2026-12-03 step audit, ethanol/paracetamol/ibuprofen).
        A column whose +h or -h geometry lies on the other side of the ddPCM
        ``chi/max(1,f)`` kink than ``x`` (the scalar's only non-C2 element) is
        listed in ``normalizer_kink_columns``; such a column mixes both sides
        of the kink and can be off by much more than the noise.
        """
        import torch

        step = _FD_HESSIAN_STEP_ANGSTROM
        central = self.evaluate_forces(atoms)
        count = 3 * len(atoms)
        displaced = []
        for coordinate in range(count):
            for sign in (1.0, -1.0):
                member = atoms.copy()
                coordinates = member.get_positions()
                coordinates.flat[coordinate] += sign * step
                # The analytic path ignores ASE constraints; so must the stencil.
                member.set_positions(coordinates, apply_constraint=False)
                displaced.append(member)
        forces: list[np.ndarray] = []
        width = min(_FD_HESSIAN_MAX_BATCH, len(displaced))
        largest = 0
        while len(forces) < len(displaced):
            chunk = displaced[len(forces) : len(forces) + width]
            try:
                records = self.evaluate_forces_batch(chunk)
            except Exception as error:
                if width == 1 or not _is_out_of_memory(error):
                    raise
                records = None
            if records is None:
                if self.device != "cpu":
                    torch.cuda.empty_cache()
                width //= 2
                continue
            forces.extend(record.forces_eV_per_A.reshape(-1) for record in records)
            largest = max(largest, len(chunk))
        hessian = np.empty((count, count))
        for coordinate in range(count):
            hessian[:, coordinate] = -(
                forces[2 * coordinate] - forces[2 * coordinate + 1]
            ) / (2.0 * step)
        kink_columns = self._kink_columns(atoms, displaced)
        diagnostics = {
            "coordinate_finite_differences": True,
            "hessian_method": "central-difference-of-autograd-forces",
            "analytic_hessian_unavailable": reason,
            "finite_difference_step_angstrom": step,
            "finite_difference_stencil": "two-point-central-per-cartesian-coordinate",
            "force_evaluation_count": len(displaced),
            "force_batch_width": largest,
            "normalizer_kink_columns": kink_columns,
            "normalizer_kink_column_count": len(kink_columns),
            "raw_hessian_antisymmetry_eV_per_A2": float(
                np.abs(hessian - hessian.T).max()
            ),
            "component_configuration_sha256": dict(
                zip(("model", "ddpcm", "cds"), self._component_hashes)
            ),
            "model_device": self.device,
            "continuum_device": self.device,
            "cds_device": self.device,
            "scientific_release_admitted": False,
        }
        if not self._testing:
            # Not under no_grad: MACE marks its live coordinates as requiring
            # grad internally (as for ``get_potential_energy``).
            with self._execution_context():
                positions = self._positions(atoms, requires_grad=False)
                _, _, source = self._energy_components(atoms, positions)
                diagnostics.update(
                    self._observation_diagnostics(atoms, positions, source)
                )
        self.configuration_sha256()
        if geometry_sha256(atoms) != central.geometry_sha256:
            raise RuntimeError("Torch PES geometry changed during the Hessian.")
        return AnalyticHessianEvaluation(
            computation_dtype=central.computation_dtype,
            hessian_eV_per_A2=hessian,
            forces_eV_per_A=central.forces_eV_per_A,
            energy_eV=central.energy_eV,
            geometry_sha256=central.geometry_sha256,
            configuration_sha256=self._configuration_hash,
            scalar_contract_id=self.scalar_contract_id,
            device=self.device,
            component_energies_eV=dict(central.component_energies_eV),
            diagnostics=diagnostics,
            provider_id=self.provider_id,
            profile_id=self.profile_id,
            verification_evidence_id=_VERIFICATION_EVIDENCE_IDS[self._version],
            derivative_method="central-difference-of-autograd-forces",
        )

    def _kink_columns(self, atoms, displaced) -> list[int]:
        """Columns whose +h/-h stencil changes the ddPCM normalizer branch."""
        import torch

        def positions(members):
            return torch.tensor(
                np.stack([member.get_positions() for member in members]),
                dtype=torch.float32 if self._fp32 else torch.float64,
                device=self.device,
            )

        reference = self.continuum.normalizer_branches(positions([atoms]))[0]
        # Bound the detached (B, N, n_leb, N, 3) geometry to about 256 MiB.
        width = max(
            1, (1 << 28) // (16 * len(atoms) ** 2 * self.continuum.n_lebedev)
        )
        changed: list[bool] = []
        for first in range(0, len(displaced), width):
            masks = self.continuum.normalizer_branches(
                positions(displaced[first : first + width])
            )
            changed.extend(
                (masks != reference).flatten(1).any(dim=1).cpu().tolist()
            )
        return [
            column
            for column in range(len(changed) // 2)
            if changed[2 * column] or changed[2 * column + 1]
        ]

    def _analytic_hessian(self, atoms) -> AnalyticHessianEvaluation:
        import torch

        with self._execution_context():
            v5 = self._version in _V5_EXECUTION_VERSIONS
            resources = (
                {"engineering_test_injection": True}
                if self._testing or v5
                else _second_order_resource_preflight(
                    self.continuum, self.device, _SECOND_ORDER_LIMIT_BYTES[self._version]
                )
            )
            positions = self._positions(atoms, requires_grad=True)
            total, terms, source = self._energy_components(atoms, positions)
            if v5:
                # Energy, forces and source of the record come from the
                # single-structure graph, as in evaluate_forces; the rows from
                # the copy batch (its own memory preflight).
                gradient = torch.autograd.grad(total, positions)[0]
                hessian, row_batch, resources = self._copy_batched_hessian(atoms)
            else:
                gradient = torch.autograd.grad(total, positions, create_graph=True)[0]
                hessian = self._hessian_rows(gradient.reshape(-1), positions)
            total, source, gradient = total.detach(), source.detach(), gradient.detach()
            terms = {name: value.detach() for name, value in terms.items()}
            if not bool(torch.isfinite(hessian).all()):
                raise RuntimeError("Torch total-PES Hessian is not finite.")
            raw_asymmetry = float((hessian - hessian.T).abs().max().detach())
            from maple.solvation.numerical_precision import (
                hessian_antisymmetry_tolerance,
            )

            safety_factor = _HESSIAN_SAFETY_FACTORS[self._version]
            symmetry_budget = hessian_antisymmetry_tolerance(
                hessian, safety_factor=safety_factor
            )
            if raw_asymmetry > symmetry_budget:
                raise RuntimeError(
                    f"Raw Torch Hessian antisymmetry {raw_asymmetry:.3e} exceeds "
                    f"the dtype-aware parity budget {symmetry_budget:.3e}."
                )
            diagnostics = {
                "coordinate_finite_differences": False,
                "raw_hessian_antisymmetry_eV_per_A2": raw_asymmetry,
                "hessian_antisymmetry_budget_eV_per_A2": symmetry_budget,
                "hessian_antisymmetry_policy": (
                    f"max(1e-4,{safety_factor:g}eps*maxabsH)"
                    if self._fp32
                    else "fixed-1e-4"
                ),
                "component_configuration_sha256": dict(
                    zip(("model", "ddpcm", "cds"), self._component_hashes)
                ),
                "model_device": self.device,
                "continuum_device": self.device,
                "cds_device": self.device,
                "scientific_release_admitted": False,
                "second_order_resources": resources,
            }
            if self._version in _V5_EXECUTION_VERSIONS:
                # V3/V4 diagnostics keep their historical key set.
                diagnostics["hessian_row_batch"] = row_batch
            if not self._testing:
                diagnostics.update(
                    self._observation_diagnostics(atoms, positions, source)
                )
            self.configuration_sha256()
            return AnalyticHessianEvaluation(
                computation_dtype="float32" if self._fp32 else "float64",
                hessian_eV_per_A2=hessian.detach().cpu().numpy(),
                forces_eV_per_A=-gradient.detach().cpu().numpy(),
                energy_eV=float(total.detach()),
                geometry_sha256=geometry_sha256(atoms),
                configuration_sha256=self._configuration_hash,
                scalar_contract_id=self.scalar_contract_id,
                device=self.device,
                component_energies_eV={
                    name: float(value.detach()) for name, value in terms.items()
                },
                diagnostics=diagnostics,
                provider_id=self.provider_id,
                profile_id=self.profile_id,
                verification_evidence_id=_VERIFICATION_EVIDENCE_IDS[self._version],
            )


@dataclass(frozen=True, slots=True)
class MACEPolarTorchPESSeedRecipe:
    """Invariant registered PES settings extracted from a production V4 seed."""

    device: str
    solvent: str
    profile_id: str
    scalar_contract_id: str
    provider_id: str
    model_provider_id: str
    model_profile_id: str
    model_configuration_sha256: str
    checkpoint_sha256: str
    computation_dtype: str
    continuum_lmax: int
    continuum_n_lebedev: int
    continuum_dielectric: float
    continuum_eta: float
    continuum_max_dense_bytes: int
    continuum_solve_residual_tolerance: float
    continuum_topology_margin: float
    continuum_settings_sha256: str
    cds_config: object
    cds_settings: tuple[tuple[str, str], ...]
    cds_settings_sha256: str
    source_configuration_epoch: str
    adapter_production: bool
    adapter_sealed: bool


@dataclass(frozen=True, slots=True)
class ExpectedPESConfiguration:
    ddpcm_configuration_sha256: str
    cds_configuration_sha256: str
    pes_configuration_sha256: str


def _build_registered_collection_components(
    symbols: tuple[str, ...], record: MACEPolarTorchPESSeedRecipe
) -> tuple[object, object]:
    import torch
    from maple.function.route2_solvents import route2_solvent_spec
    from maple.solvation.continuum.torch_ddpcm import TorchDDPCM

    specification = route2_solvent_spec(record.solvent)
    version = _torch_profile_version(
        record.profile_id, "cpu" if record.device == "cpu" else "cuda"
    )
    cds_type, config_type = _registered_cds(version)
    if not isinstance(record.cds_config, config_type):
        raise TypeError("Registered CDS configuration has an invalid type.")
    continuum = TorchDDPCM(
        symbols,
        _registered_coulomb_radii(symbols, specification.name, version),
        dielectric=specification.descriptors.dielectric,
        lmax=record.continuum_lmax,
        n_lebedev=record.continuum_n_lebedev,
        eta=record.continuum_eta,
        dtype=torch.float32,
        device=record.device,
        max_dense_bytes=record.continuum_max_dense_bytes,
        solve_residual_tolerance=record.continuum_solve_residual_tolerance,
        topology_margin=record.continuum_topology_margin,
        **registered_ddpcm_policies(version, record.device),
    )
    cds = cds_type(
        symbols,
        specification.name,
        device=record.device,
        dtype=torch.float32,
        config=record.cds_config,
    )
    return continuum, cds


class RegisteredMACEPolarTorchPESFactory:
    """Create independent child PES objects around one sealed model adapter."""

    __slots__ = ("_adapter", "record")

    def __init__(
        self,
        adapter: object,
        record: MACEPolarTorchPESSeedRecipe,
        *,
        _token: object | None = None,
    ) -> None:
        if _token is not _REGISTERED_COLLECTION_FACTORY_TOKEN:
            raise ValueError(
                "Registered Torch PES collection factories require a verified seed."
            )
        object.__setattr__(self, "_adapter", adapter)
        object.__setattr__(self, "record", record)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Registered Torch PES factories are immutable.")

    @property
    def adapter(self) -> object:
        return self._adapter

    def _validate_live_adapter(self) -> None:
        if self._adapter.configuration_sha256() != (
            self.record.model_configuration_sha256
        ):
            raise RuntimeError("SP collection model adapter configuration drifted.")

    @classmethod
    def from_seed_pes(
        cls, seed: MACEPolarTorchPES
    ) -> "RegisteredMACEPolarTorchPESFactory":
        import torch

        from maple.function.route2_solvents import route2_solvent_spec
        from maple.solvation.continuum.torch_ddpcm import (
            TorchDDPCM,
            default_solve_residual_tolerance,
            default_topology_margin,
        )
        from maple.solvation.models.mace_polar_fp32 import MACEPolarFP32Adapter

        if type(seed) is not MACEPolarTorchPES or seed._testing or not seed._fp32:
            raise ValueError(
                "SP collection requires a registered production FP32 (V4/V5/V6) seed PES."
            )
        adapter = seed.model
        if (
            type(adapter) is not MACEPolarFP32Adapter
            or not adapter.is_production_adapter
            or not bool(getattr(adapter, "_sealed", False))
        ):
            raise ValueError(
                "SP collection seed lacks the sealed official FP32 adapter."
            )
        continuum = seed.continuum
        cds = seed.solvent_term
        version = _torch_profile_version(
            seed.profile_id, "cpu" if seed.device == "cpu" else "cuda"
        )
        v5 = version in _V5_EXECUTION_VERSIONS
        cds_type, config_type = _registered_cds(version)
        if type(continuum) is not TorchDDPCM or type(cds) is not cds_type:
            raise TypeError(
                "SP collection seed components are not registered Torch components."
            )
        if continuum.execution_policies != registered_ddpcm_policies(
            version, seed.device
        ):
            raise ValueError("SP collection seed ddPCM execution policies drifted.")
        specification = route2_solvent_spec(seed.solvent)
        registered_settings = {
            "lmax": 5,
            "n_lebedev": 194,
            "dielectric": specification.descriptors.dielectric,
            "eta": 0.1,
            "max_dense_bytes": _V5_MAX_DENSE_BYTES if v5 else 1_000_000_000,
            "solve_residual_tolerance": default_solve_residual_tolerance(
                torch.float32
            ),
            "topology_margin": default_topology_margin(torch.float32),
        }
        actual_settings = {
            "lmax": continuum._lmax,
            "n_lebedev": continuum._n_lebedev,
            "dielectric": continuum._dielectric,
            "eta": continuum._eta,
            "max_dense_bytes": continuum._max_dense_bytes,
            "solve_residual_tolerance": continuum._solve_residual_tolerance,
            "topology_margin": continuum._topology_margin,
        }
        expected_radii = np.asarray(
            _registered_coulomb_radii(seed.symbols, specification.name, version),
            dtype=np.float64,
        )
        if actual_settings != registered_settings or not np.array_equal(
            continuum.radii_angstrom, expected_radii
        ):
            raise ValueError("SP collection seed ddPCM settings drifted from V4.")
        if cds.config != config_type():
            raise ValueError("SP collection seed CDS settings drifted from its profile.")
        model_configuration = adapter.configuration_sha256()
        checkpoint = adapter.metadata().get("checkpoint_sha256")
        if not isinstance(checkpoint, str) or len(checkpoint) != 64 or any(
            character not in "0123456789abcdef" for character in checkpoint
        ):
            raise ValueError("SP collection seed checkpoint identity is incomplete.")
        cds_settings = asdict(cds.config)
        record = MACEPolarTorchPESSeedRecipe(
            device=seed.device,
            solvent=seed.solvent,
            profile_id=seed.profile_id,
            scalar_contract_id=seed.scalar_contract_id,
            provider_id=seed.provider_id,
            model_provider_id=str(adapter.provider_id),
            model_profile_id=str(adapter.model_profile_id),
            model_configuration_sha256=model_configuration,
            checkpoint_sha256=checkpoint,
            computation_dtype="float32",
            continuum_lmax=continuum._lmax,
            continuum_n_lebedev=continuum._n_lebedev,
            continuum_dielectric=continuum._dielectric,
            continuum_eta=continuum._eta,
            continuum_max_dense_bytes=continuum._max_dense_bytes,
            continuum_solve_residual_tolerance=(
                continuum._solve_residual_tolerance
            ),
            continuum_topology_margin=continuum._topology_margin,
            continuum_settings_sha256=_sha(actual_settings),
            cds_config=cds.config,
            cds_settings=tuple(sorted((str(k), repr(v)) for k, v in cds_settings.items())),
            cds_settings_sha256=_sha(cds_settings),
            source_configuration_epoch=_sha(_pes_sources()),
            adapter_production=True,
            adapter_sealed=True,
        )
        return cls(
            adapter, record, _token=_REGISTERED_COLLECTION_FACTORY_TOKEN
        )

    def build(self, symbols) -> MACEPolarTorchPES:
        from maple.function.route2_solvents import route2_solvent_spec

        self._validate_live_adapter()
        symbols = tuple(symbols)
        specification = route2_solvent_spec(self.record.solvent)
        continuum, cds = _build_registered_collection_components(
            symbols, self.record
        )
        child = MACEPolarTorchPES(
            model=self._adapter,
            continuum=continuum,
            solvent_term=cds,
            symbols=symbols,
            device=self.record.device,
            solvent=specification.name,
            _builder_token=_REGISTERED_BUILDER_TOKEN,
            requested_profile=self.record.profile_id,
        )
        if (
            child.scalar_contract_id != self.record.scalar_contract_id
            or child.provider_id != self.record.provider_id
            or child.model is not self._adapter
        ):
            raise RuntimeError("SP collection child construction identity drifted.")
        return child

    def expected_configuration(self, symbols) -> ExpectedPESConfiguration:
        from maple.solvation.continuum.torch_ddpcm import TorchDDPCM
        from maple.solvation.nonpolar.legacy_smd_cds import TorchLegacySMDCDS
        from maple.solvation.nonpolar.smooth_sm8_cds import TorchSmoothSM8CDS
        from maple.solvation.nonpolar.smooth_smd_cds import TorchSmoothSMDCDS

        self._validate_live_adapter()
        symbols = tuple(symbols)
        continuum, cds = _build_registered_collection_components(
            symbols, self.record
        )
        if not isinstance(continuum, TorchDDPCM) or not isinstance(
            cds, (TorchLegacySMDCDS, TorchSmoothSMDCDS, TorchSmoothSM8CDS)
        ):
            raise TypeError("Registered collection components have invalid types.")
        ddpcm_hash = continuum.configuration_sha256()
        cds_hash = cds.configuration_sha256()
        version = _torch_profile_version(
            self.record.profile_id, "cpu" if self.record.device == "cpu" else "cuda"
        )
        pes_hash = mace_polar_torch_configuration_fingerprint(
            provider_id=self.record.provider_id,
            scalar_contract_id=self.record.scalar_contract_id,
            profile_id=self.record.profile_id,
            symbols=symbols,
            solvent=self.record.solvent,
            device=self.record.device,
            fp32=True,
            component_hashes=(
                self.record.model_configuration_sha256,
                ddpcm_hash,
                cds_hash,
            ),
            testing=False,
            hessian_safety_factor=_HESSIAN_SAFETY_FACTORS[version],
            second_order_limit_bytes=_SECOND_ORDER_LIMIT_BYTES[version],
        )
        return ExpectedPESConfiguration(ddpcm_hash, cds_hash, pes_hash)


def build_registered_torch_components(
    symbols, *, solvent: str, device: str, version: str
) -> tuple[object, object]:
    """Build the registered ddPCM and CDS components of one profile version.

    This is the single construction rule for registered profiles; the SP
    collection factory reuses it for each child.  Constructing the continuum
    first rejects the dense resource/domain limit before any checkpoint load.
    """
    import torch

    from maple.function.route2_solvents import route2_solvent_spec
    from maple.solvation.continuum.torch_ddpcm import TorchDDPCM

    if version not in TORCH_PROFILE_VERSIONS:
        raise ValueError(f"Unknown pure-Torch profile version {version!r}.")
    specification = route2_solvent_spec(solvent)
    fp32 = version in _FP32_PROFILE_VERSIONS
    if not fp32 and specification.name not in {"water", "hexane"}:
        raise ValueError("Historical Torch v3 supports water and hexane only.")
    dtype = torch.float32 if fp32 else torch.float64
    symbols = tuple(symbols)
    v5 = version in _V5_EXECUTION_VERSIONS
    policies = registered_ddpcm_policies(version, device)
    continuum = TorchDDPCM(
        symbols,
        _registered_coulomb_radii(symbols, specification.name, version),
        dielectric=specification.descriptors.dielectric,
        lmax=5 if fp32 else 15,
        n_lebedev=194 if fp32 else 1202,
        dtype=dtype,
        device=device,
        **policies,
        **({"max_dense_bytes": _V5_MAX_DENSE_BYTES} if v5 else {}),
    )
    cds_type, _ = _registered_cds(version)
    cds = cds_type(symbols, specification.name, device=device, dtype=dtype)
    return continuum, cds


def build_smd_mace_polar_torch_pes(
    symbols,
    *,
    solvent: str,
    device: str = "cpu",
    checkpoint_path=None,
    profile: str | None = None,
) -> MACEPolarTorchPES:
    """Use the V6 default or an explicit device-specific pure-Torch profile."""

    _require_graph_inspection_api()
    from maple.function.route2_solvents import route2_solvent_spec
    from maple.solvation.models.mace_polar import build_official_mace_polar_1_m_adapter
    from maple.solvation.models.mace_polar_torch import MACEPolarTorchGraphAdapter

    specification = route2_solvent_spec(solvent)
    normalized_device = "cuda:0" if device == "cuda" else str(device)
    if normalized_device.startswith("cuda:"):
        from .cuda_execution import prepare_cuda_execution

        prepare_cuda_execution()
    kind = "cpu" if normalized_device == "cpu" else "cuda"
    selected = resolve_route2_smd_profile(
        "torch", profile, device=normalized_device
    )
    version = _torch_profile_version(selected, kind)
    symbols = tuple(symbols)
    # Reject the dense resource/domain limit before loading the large checkpoint.
    continuum, cds = build_registered_torch_components(
        symbols, solvent=specification.name, device=normalized_device, version=version
    )
    if version in _FP32_PROFILE_VERSIONS:
        from maple.solvation.models.mace_polar_fp32 import (
            build_official_mace_polar_fp32_adapter,
        )

        model = build_official_mace_polar_fp32_adapter(
            device=normalized_device,
            checkpoint_path=checkpoint_path,
            cutoff_guard="warn" if version in _V5_EXECUTION_VERSIONS else "reject",
            **({"energy_accumulation_policy_id": MACE_POLAR_REALSPACE_NODE_FP64_V2}
               if version == "v6" else {}),
        )
    else:
        base = build_official_mace_polar_1_m_adapter(
            device=normalized_device, checkpoint_path=checkpoint_path, torch_graph=True
        )
        model = MACEPolarTorchGraphAdapter(base)
    return MACEPolarTorchPES(
        model=model,
        continuum=continuum,
        solvent_term=cds,
        symbols=symbols,
        device=normalized_device,
        solvent=specification.name,
        _builder_token=_REGISTERED_BUILDER_TOKEN,
        requested_profile=selected,
    )


__all__ = [
    "ExpectedPESConfiguration",
    "MACEPolarTorchPES",
    "MACEPolarTorchPESSeedRecipe",
    "RegisteredMACEPolarTorchPESFactory",
    "build_registered_torch_components",
    "build_smd_mace_polar_torch_pes",
    "mace_polar_torch_configuration_fingerprint",
    "torch_profile_name",
]
