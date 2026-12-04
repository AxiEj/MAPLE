"""Exact dense Torch implementation of the ddX 0.8.0 ddPCM scalar.

This is a bounded correctness backend, not a scalable PCM solver.  It follows
the operator definitions in ddX 0.8.0 (commit
``4d79e3d9caeae5e602683572a71cb550414f9b09``): the regularized union-of-
spheres characteristic function, full single-layer operator, double-layer
self jump, two dense solves, and the general-source half coupling.  pyddx is
an optional test oracle only and is never called by this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import functools
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Sequence
import warnings

import numpy as np
from ase.data import atomic_numbers
from ase.units import Bohr

from maple.solvation.api.units import HARTREE_TO_EV
from maple.solvation.coupling.metrics import MACE_POLAR_RADIAL_GTO_PAIRING
from maple.solvation.coupling.operator import source_files_sha256
from maple.solvation.coupling.spaces import (
    MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
    MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
)
from maple.solvation.numerical_precision import (
    default_solve_residual_tolerance,
    default_topology_margin,
)
from maple.solvation.surfaces.lebedev import ordered_lebedev_grid

from .functional import ContinuumEnergyFunctional
from .fp32_partition import (
    FP32_PARTITION_POLICY,
    FP32PartitionDiagnostics,
    assess_fp32_partition,
    fp32_partition_normalizer,
    stable_fp32_partition,
)
from .harmonic_torch_primitives import _torch_real_harmonic_design

TORCH_DDPCM_PROVIDER_ID = "maple.route2.continuum.torch-ddpcm-dense.impl.v1"
TORCH_DDPCM_PROVENANCE = (
    "ddx-0.8.0-4d79e3d9caeae5e602683572a71cb550414f9b09-equations-v1"
)
_UNUSED_SOURCE_INDICES = (1, 5, 6, 7)
_LEARNED_SOURCE_INDICES = (0, 2, 3, 4)
_CUDA_PAIR_CHUNK_SIZE = 128

# Operator assembly policies.  ``device-default`` is the historical dispatch
# (CUDA-FP32 bounded pair batches, every other device/dtype the reference pair
# loop).  ``batched-fp32`` applies the same bounded pair batches on every device
# for float32; the operator algebra is unchanged and differences are float32
# summation-order rounding only.
_OPERATOR_ASSEMBLY_POLICIES = frozenset({"device-default", "batched-fp32"})

# Matrix stability policies.  ``full-spectrum-svd`` is the historical exact
# singular spectrum.  ``guarded-lu-power-estimate`` estimates the two extreme
# singular values in O(n^2) work per iteration and defers to the exact spectrum
# inside a guard band (see ``_assess_matrix_stability_estimated``).
_STABILITY_CHECK_POLICIES = frozenset(
    {"full-spectrum-svd", "guarded-lu-power-estimate"}
)
_STABILITY_ESTIMATE_ITERATIONS = 12
# Elements per (pairs x Lebedev x basis) intermediate in one recomputed chunk.
_RECOMPUTE_PAIR_CHUNK_ELEMENTS = 4_194_304
# Guard factor between the estimate and the unchanged thresholds.  2 (was 10
# until 2026-12-02): on V5 L and R_epsilon of (Ala)n peptides, 83-203 atoms
# (dimension 2988-7308), the 12-iteration estimates matched FP64 SVD to within
# 3.2% (sigma_max) and 0.4% (sigma_min).  The factor 10 sent R_epsilon
# (cond ~110) to the exact SVD from about 230 atoms on, which took ~60 s.
_STABILITY_ESTIMATE_GUARD = 2.0
_STABILITY_ESTIMATE_SEED = 20261126

# Reverse-mode memory policies.  ``retain`` keeps every assembly intermediate
# for autograd (historical).  ``recompute-pair-chunks`` checkpoints each bounded
# pair chunk of the batched assembly, so its harmonic intermediates are rebuilt
# during the reverse pass instead of being stored.  Values and derivatives are
# the same computation; only the retained-graph memory changes.
_MEMORY_POLICIES = frozenset({"retain", "recompute-pair-chunks"})

# FP32 multi-interior f=1 branch ambiguity (``topology_branch_margin``: a node
# with several interior switch contributions, none on the one-plateau, and
# |f-1| <= topology_margin).  ``reject`` (historical) fails the evaluation.
# ``warn`` evaluates the branch that the FP32 sum selects, keeps the code in
# ``fp32_partition.hard_failures`` and emits a RuntimeWarning.  Evidence for
# ``warn`` (2026-12-02): the gate rejected 1-20% of evaluations of 9-163 atom
# molecules (0.02 A random displacements), so multi-step tasks rarely finished.
# FP64 replays of 16 gated nodes (paracetamol, ibuprofen, (Ala)8) bracketing f=1
# found only near-plateau tails (one chi within 1e-3 of 1, the other <= 1e-3):
# force jump median 4e-6, max 1.5e-4 eV/A and HVP jump 5e-6 to 6e-4 eV/A^2,
# the maxima including the smooth change across the 1e-3 A bracket.  Both are
# below the FP32 noise of this model (about 1e-3 eV/A and 2e-3 eV/A^2).
_TOPOLOGY_AMBIGUITY_POLICIES = frozenset({"reject", "warn"})


def _sha(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _immutable_float64(values: object, shape: tuple[int, ...]) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=np.float64)
    if contiguous.shape != shape or not np.all(np.isfinite(contiguous)):
        raise ValueError(f"immutable array must be finite with shape {shape}.")
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=np.float64).reshape(shape)


@functools.lru_cache(maxsize=1)
def _runtime_versions() -> tuple[tuple[str, str], ...]:
    result = []
    for distribution in ("ase", "numpy", "pyscf", "torch"):
        try:
            result.append((distribution, version(distribution)))
        except PackageNotFoundError as exc:  # pragma: no cover - required runtime
            raise RuntimeError(
                f"TorchDDPCM runtime dependency {distribution!r} is unavailable."
            ) from exc
    return tuple(result)


def _implementation_files_sha256() -> tuple[tuple[str, str], ...]:
    solvation = Path(__file__).resolve().parents[1]
    return source_files_sha256(
        {
            "solvation.api.units": solvation / "api" / "units.py",
            "solvation.continuum.functional": solvation / "continuum" / "functional.py",
            "solvation.continuum.fp32_partition": solvation
            / "continuum"
            / "fp32_partition.py",
            "solvation.continuum.harmonic_coefficients": solvation
            / "continuum"
            / "harmonic_coefficients.py",
            "solvation.continuum.harmonic_torch_primitives": solvation
            / "continuum"
            / "harmonic_torch_primitives.py",
            "solvation.continuum.torch_ddpcm": Path(__file__),
            "solvation.coupling.metrics": solvation / "coupling" / "metrics.py",
            "solvation.coupling.operator": solvation / "coupling" / "operator.py",
            "solvation.coupling.spaces": solvation / "coupling" / "spaces.py",
            "solvation.numerical_precision": solvation / "numerical_precision.py",
            "solvation.surfaces.lebedev": solvation / "surfaces" / "lebedev.py",
        }
    )


def _dense_resource_estimate(
    atom_count: int,
    lmax: int,
    n_lebedev: int,
    limit_bytes: int,
    derivative_order: int,
    scalar_bytes: int = 8,
    *,
    memory_policy: str = "retain",
) -> DenseResourceEstimate:
    basis = atom_count * (lmax + 1) ** 2
    matrix_bytes = scalar_bytes * basis * basis
    # Retained harmonic recurrences dominate the first reverse pass.  The
    # factor 12 is calibrated conservatively against measured float64 CPU and
    # CUDA energy+gradient peaks; it is deliberately separate from process
    # baseline memory and from a caller's full-Hessian row retention.
    retained_first_order_peak = (
        16 * matrix_bytes + 12 * scalar_bytes * atom_count * n_lebedev * (basis + 32)
    )
    if memory_policy == "retain":
        first_order_peak = retained_first_order_peak
        second_order_peak = 4 * first_order_peak
    elif memory_policy == "recompute-pair-chunks":
        # Checkpointed pair chunks keep only per-pair geometry scalars between
        # the passes; one bounded chunk of harmonic intermediates is live while
        # it is (re)computed.  A second reverse pass under create_graph retains
        # the recomputed graph, so its envelope follows the retained first-order
        # estimate.  Measured CUDA-FP32 lmax5/n194 peaks for 20-68 atoms
        # (2026-11-26): first order 129-346 MiB against these 264-770 MiB
        # envelopes; second order 0.26-2.76 GiB against 0.32-3.64 GiB.
        per_atom_basis = (lmax + 1) ** 2
        chunk_pairs = max(
            1,
            min(
                _RECOMPUTE_PAIR_CHUNK_ELEMENTS // (n_lebedev * per_atom_basis),
                atom_count * (atom_count - 1),
            ),
        )
        first_order_peak = (
            16 * matrix_bytes
            + 12 * scalar_bytes * atom_count * atom_count * n_lebedev
            + 12 * scalar_bytes * chunk_pairs * n_lebedev * (per_atom_basis + 32)
        )
        second_order_peak = 2 * retained_first_order_peak
    else:
        raise ValueError(f"Unsupported TorchDDPCM memory policy {memory_policy!r}.")
    forward_peak = max(matrix_bytes * 8, (first_order_peak + 1) // 2)
    selected = (forward_peak, first_order_peak, second_order_peak)[derivative_order]
    return DenseResourceEstimate(
        atom_count=atom_count,
        basis_dimension=basis,
        bytes_per_matrix=matrix_bytes,
        forward_peak_bytes=forward_peak,
        first_order_peak_bytes=first_order_peak,
        second_order_peak_bytes=second_order_peak,
        derivative_order=derivative_order,
        conservative_peak_bytes=selected,
        limit_bytes=limit_bytes,
    )


@dataclass(frozen=True, slots=True)
class DenseResourceEstimate:
    atom_count: int
    basis_dimension: int
    bytes_per_matrix: int
    forward_peak_bytes: int
    first_order_peak_bytes: int
    second_order_peak_bytes: int
    derivative_order: int
    conservative_peak_bytes: int
    limit_bytes: int

    @property
    def within_limit(self) -> bool:
        return self.conservative_peak_bytes <= self.limit_bytes


@dataclass(frozen=True, slots=True)
class DDPCMTopologyCertificate:
    contract: str
    topology_sha256: str
    active_node_count: int
    buried_plateau_count: int
    transition_node_count: int
    minimum_switch_margin: float | None
    minimum_active_f_margin: float | None


@dataclass(frozen=True, slots=True)
class MatrixStabilityDiagnostics:
    matrix_name: str
    dimension: int
    numerical_rank: int
    condition_number: float
    reciprocal_condition: float
    minimum_reciprocal_condition: float
    rank_tolerance: float
    maximum_singular_value: float
    minimum_singular_value: float
    # ``full-spectrum-svd``: exact singular values.  ``guarded-lu-power-
    # estimate-v2``: power/inverse-iteration (LU-solve) estimates that cleared both
    # thresholds by the guard factor; the extreme singular values reported are
    # then estimates, and ``numerical_rank`` is the guarded full-rank decision.
    assessment: str = "full-spectrum-svd"


@dataclass(frozen=True, slots=True)
class TorchDDPCMState:
    """Graph-bearing internal state plus detached observability metadata."""

    energy: Any
    L: Any
    D: Any
    rhs: Any
    dielectric_rhs: Any
    solution: Any
    topology: DDPCMTopologyCertificate
    resource: DenseResourceEstimate
    l_stability: MatrixStabilityDiagnostics
    reps_stability: MatrixStabilityDiagnostics
    reps_relative_residual: float
    l_relative_residual: float
    solve_residual_limit: float
    assessment_gate_failures: tuple[str, ...]
    fp32_partition: FP32PartitionDiagnostics | None = None


class TorchDDPCM(ContinuumEnergyFunctional):
    """Dense differentiable ddPCM for the frozen MACE-POLAR point source.

    Defaults: FP32, lmax=5, Lebedev 194. Explicit FP64 callers retain their
    original numerical contract. Residual and topology checks use resolved,
    dtype-aware engineering tolerances and remain fail-closed.
    """

    __slots__ = (
        "_configuration_sha256",
        "_dielectric",
        "_eta",
        "_grid_directions",
        "_grid_sha256",
        "_grid_tensors",
        "_grid_weights",
        "_lmax",
        "_max_dense_bytes",
        "_memory_policy",
        "_n_lebedev",
        "_numerical_policy",
        "_operator_assembly",
        "_provenance_sha256",
        "_radii_angstrom",
        "_solve_residual_tolerance",
        "_stability_check",
        "_symbols",
        "_topology_ambiguity",
        "_topology_margin",
    )

    provider_id = TORCH_DDPCM_PROVIDER_ID
    capability_admitted = False

    def __init__(
        self,
        symbols: Sequence[str],
        radii_angstrom: object,
        *,
        dielectric: float,
        lmax: int = 5,
        n_lebedev: int = 194,
        eta: float = 0.1,
        device: object = "cpu",
        dtype: object = None,
        max_dense_bytes: int = 1_000_000_000,
        solve_residual_tolerance: float | None = None,
        topology_margin: float | None = None,
        operator_assembly: str = "device-default",
        stability_check: str = "full-spectrum-svd",
        memory_policy: str = "retain",
        topology_ambiguity: str = "reject",
    ) -> None:
        torch = __import__("torch")
        dtype = torch.float32 if dtype is None else dtype
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("TorchDDPCM supports only torch.float32 and torch.float64.")
        if operator_assembly not in _OPERATOR_ASSEMBLY_POLICIES:
            raise ValueError(
                "operator_assembly must be one of "
                f"{sorted(_OPERATOR_ASSEMBLY_POLICIES)}."
            )
        if stability_check not in _STABILITY_CHECK_POLICIES:
            raise ValueError(
                f"stability_check must be one of {sorted(_STABILITY_CHECK_POLICIES)}."
            )
        if memory_policy not in _MEMORY_POLICIES:
            raise ValueError(
                f"memory_policy must be one of {sorted(_MEMORY_POLICIES)}."
            )
        if topology_ambiguity not in _TOPOLOGY_AMBIGUITY_POLICIES:
            raise ValueError(
                "topology_ambiguity must be one of "
                f"{sorted(_TOPOLOGY_AMBIGUITY_POLICIES)}."
            )
        if dtype is not torch.float32 and (
            operator_assembly != "device-default"
            or stability_check != "full-spectrum-svd"
            or memory_policy != "retain"
            or topology_ambiguity != "reject"
        ):
            # The batched kernel carries the float32 partition normalizer, and
            # the historical float64 paths keep their exact reference contract.
            raise ValueError(
                "Non-default TorchDDPCM execution policies require torch.float32."
            )
        if memory_policy != "retain" and operator_assembly != "batched-fp32":
            raise ValueError(
                "memory_policy='recompute-pair-chunks' requires "
                "operator_assembly='batched-fp32'."
            )
        requested_device = torch.device(device)
        if requested_device.type not in {"cpu", "cuda"}:
            raise ValueError("TorchDDPCM device must be CPU or CUDA.")
        if requested_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested for TorchDDPCM but is unavailable."
                )
            index = (
                torch.cuda.current_device()
                if requested_device.index is None
                else requested_device.index
            )
            if index < 0 or index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"requested CUDA device cuda:{index} is unavailable."
                )
            requested_device = torch.device("cuda", index)

        symbol_tuple = tuple(str(symbol) for symbol in symbols)
        if not symbol_tuple or any(
            symbol not in atomic_numbers for symbol in symbol_tuple
        ):
            raise ValueError("symbols must contain recognized element symbols.")
        radii = np.asarray(radii_angstrom, dtype=np.float64)
        if (
            radii.shape != (len(symbol_tuple),)
            or not np.all(np.isfinite(radii))
            or np.any(radii <= 0.0)
        ):
            raise ValueError("radii_angstrom must be finite and positive per atom.")
        if isinstance(lmax, bool) or not isinstance(lmax, int) or lmax < 1:
            raise ValueError("lmax must be a positive integer.")
        dielectric_value = float(dielectric)
        if not math.isfinite(dielectric_value) or dielectric_value <= 1.0:
            raise ValueError("dielectric must be finite and greater than one.")
        eta_value = float(eta)
        if not math.isfinite(eta_value) or not 0.0 < eta_value <= 1.0:
            raise ValueError("eta must lie in (0, 1].")
        if (
            isinstance(max_dense_bytes, bool)
            or not isinstance(max_dense_bytes, int)
            or max_dense_bytes <= 0
        ):
            raise ValueError("max_dense_bytes must be a positive integer.")
        residual_tolerance = (
            default_solve_residual_tolerance(dtype)
            if solve_residual_tolerance is None
            else float(solve_residual_tolerance)
        )
        if not math.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
            raise ValueError("solve_residual_tolerance must be positive.")
        margin = (
            default_topology_margin(dtype)
            if topology_margin is None
            else float(topology_margin)
        )
        if not math.isfinite(margin) or margin <= 0.0:
            raise ValueError("topology_margin must be positive.")

        preflight = _dense_resource_estimate(
            len(symbol_tuple),
            lmax,
            n_lebedev,
            max_dense_bytes,
            1,
            torch.finfo(dtype).bits // 8,
            memory_policy=memory_policy,
        )
        if not preflight.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{preflight.conservative_peak_bytes} bytes exceeds limit "
                f"{preflight.limit_bytes} bytes (B={preflight.basis_dimension})."
            )
        grid = ordered_lebedev_grid(n_lebedev)
        radii = _immutable_float64(radii, (len(symbol_tuple),))
        directions = _immutable_float64(grid.directions, (n_lebedev, 3))
        weights = _immutable_float64(grid.weights, (n_lebedev,))
        dtype_name = str(dtype)
        dtype_epsilon = torch.finfo(dtype).eps
        policy = {
            "policy_id": "torch-ddpcm-dense-numerical-policy-v2",
            "backend": "dense-direct-two-solve",
            "dtype": dtype_name,
            "device": str(requested_device),
            "max_dense_bytes": max_dense_bytes,
            "solve_residual_tolerance": residual_tolerance,
            "solve_residual_metric": "l2(Ax-b)/max(l2(b),1)",
            "topology_margin": margin,
            "matrix_peak_factor": 16,
            "condition_estimator": "torch.linalg.svdvals-on-requested-device-detached",
            "minimum_reciprocal_condition": math.sqrt(dtype_epsilon),
            "rank_tolerance": (
                "dimension*float64-epsilon*maximum-singular-value"
                if dtype is torch.float64
                else "dimension*float32-epsilon*maximum-singular-value"
            ),
            "conditioning_claim": "numerical-stability-guard-not-Hessian-error-bound",
            "fallback": "forbidden",
        }
        if dtype is torch.float32:
            policy.update(
                {
                    "autocast": "forbidden",
                    "tf32": "forbidden",
                    "partition_policy": FP32_PARTITION_POLICY,
                }
            )
        # Non-default execution policies enter the numerical identity.  The
        # historical defaults add no keys, so their policy payload is unchanged.
        if operator_assembly != "device-default":
            policy["operator_assembly"] = operator_assembly
        if stability_check != "full-spectrum-svd":
            policy["condition_estimator"] = (
                "guarded-lu-power-estimate-v2:detached-lu-solves+"
                f"{_STABILITY_ESTIMATE_ITERATIONS}-power-iterations-on-ATA-and-BBT;"
                "exact-svdvals-decides-inside-guard"
            )
            policy["condition_estimate_guard_factor"] = _STABILITY_ESTIMATE_GUARD
            policy["condition_estimate_iterations"] = _STABILITY_ESTIMATE_ITERATIONS
        if memory_policy != "retain":
            policy["reverse_memory_policy"] = memory_policy
        if topology_ambiguity != "reject":
            policy["fp32_branch_ambiguity"] = (
                "warn-v1:multi-interior-near-f1-evaluated-on-fp32-branch-and-recorded"
            )
        object.__setattr__(self, "_symbols", symbol_tuple)
        object.__setattr__(self, "_radii_angstrom", radii)
        object.__setattr__(self, "_dielectric", dielectric_value)
        object.__setattr__(self, "_lmax", lmax)
        object.__setattr__(self, "_n_lebedev", n_lebedev)
        object.__setattr__(self, "_eta", eta_value)
        object.__setattr__(self, "_max_dense_bytes", max_dense_bytes)
        object.__setattr__(self, "_solve_residual_tolerance", residual_tolerance)
        object.__setattr__(self, "_topology_margin", margin)
        object.__setattr__(self, "_operator_assembly", operator_assembly)
        object.__setattr__(self, "_stability_check", stability_check)
        object.__setattr__(self, "_memory_policy", memory_policy)
        object.__setattr__(self, "_topology_ambiguity", topology_ambiguity)
        object.__setattr__(self, "_grid_directions", directions)
        object.__setattr__(self, "_grid_weights", weights)
        object.__setattr__(self, "_grid_sha256", grid.sha256)
        grid_tensors = None
        if operator_assembly == "batched-fp32":
            # Geometry-independent constants of the batched path, built once on
            # the configured device: Lebedev directions, weights and the real
            # harmonic design Y of the target grid (no graph, never mutated).
            grid_directions = torch.tensor(
                np.array(directions, dtype=np.float32),
                dtype=dtype,
                device=requested_device,
            )
            grid_tensors = (
                grid_directions,
                torch.tensor(
                    np.array(weights, dtype=np.float32),
                    dtype=dtype,
                    device=requested_device,
                ),
                _torch_real_harmonic_design(grid_directions, lmax=lmax),
            )
        object.__setattr__(self, "_grid_tensors", grid_tensors)
        object.__setattr__(self, "_numerical_policy", MappingProxyType(policy))
        configuration_sha256 = _sha(self._current_configuration_payload())
        object.__setattr__(self, "_configuration_sha256", configuration_sha256)
        object.__setattr__(
            self,
            "_provenance_sha256",
            _sha(
                {
                    "configuration_sha256": configuration_sha256,
                    "source": TORCH_DDPCM_PROVENANCE,
                }
            ),
        )
        super().__init__(
            source_space=MACE_POLAR_RADIAL_GTO_SOURCE_SPACE,
            field_space=MACE_POLAR_RADIAL_GTO_FIELD_DUAL_SPACE,
            pairing=MACE_POLAR_RADIAL_GTO_PAIRING,
            dtype=dtype,
            device=requested_device,
            expected_atomic_numbers=tuple(atomic_numbers[s] for s in symbol_tuple),
        )

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def radii_angstrom(self) -> np.ndarray:
        return self._radii_angstrom

    def _current_configuration_payload(self) -> dict[str, object]:
        return {
            "provider_id": self.provider_id,
            "provenance": TORCH_DDPCM_PROVENANCE,
            "symbols": self._symbols,
            "radii_angstrom": self._radii_angstrom.tolist(),
            "dielectric": self._dielectric,
            "lmax": self._lmax,
            "n_lebedev": self._n_lebedev,
            "eta": self._eta,
            "grid_sha256": self._grid_sha256,
            "source_layout": {
                "learned": _LEARNED_SOURCE_INDICES,
                "zero": _UNUSED_SOURCE_INDICES,
            },
            "numerical_policy": dict(self._numerical_policy),
            "runtime_versions": dict(_runtime_versions()),
            "source_files_sha256": dict(_implementation_files_sha256()),
        }

    def configuration_sha256(self) -> str:
        if _sha(self._current_configuration_payload()) != self._configuration_sha256:
            raise RuntimeError("TorchDDPCM implementation configuration changed.")
        return self._configuration_sha256

    @property
    def provenance_sha256(self) -> str:
        self.configuration_sha256()
        return self._provenance_sha256

    @property
    def numerical_policy(self):
        return self._numerical_policy

    @property
    def device(self):
        return self._torch_device

    @property
    def dtype(self):
        return self._torch_dtype

    @property
    def lmax(self) -> int:
        return self._lmax

    @property
    def n_lebedev(self) -> int:
        return self._n_lebedev

    @property
    def dielectric(self) -> float:
        return self._dielectric

    def estimate_resources(
        self,
        atom_count: int | None = None,
        *,
        derivative_order: int = 1,
        limit_bytes: int | None = None,
    ) -> DenseResourceEstimate:
        count = len(self._symbols) if atom_count is None else atom_count
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("atom_count must be a positive integer.")
        if (
            isinstance(derivative_order, bool)
            or not isinstance(derivative_order, int)
            or derivative_order not in (0, 1, 2)
        ):
            raise ValueError("derivative_order must be exactly 0, 1, or 2.")
        limit = self._max_dense_bytes if limit_bytes is None else limit_bytes
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit_bytes must be a positive integer.")
        return _dense_resource_estimate(
            count,
            self._lmax,
            self._n_lebedev,
            limit,
            derivative_order,
            __import__("torch").finfo(self._torch_dtype).bits // 8,
            memory_policy=self._memory_policy,
        )

    @property
    def execution_policies(self) -> dict[str, str]:
        """Return the assembly, stability, reverse-memory and topology policies."""

        return {
            "operator_assembly": self._operator_assembly,
            "stability_check": self._stability_check,
            "memory_policy": self._memory_policy,
            "topology_ambiguity": self._topology_ambiguity,
        }

    def preflight_resources(
        self,
        *,
        derivative_order: int,
        atom_count: int | None = None,
        limit_bytes: int | None = None,
    ) -> DenseResourceEstimate:
        estimate = self.estimate_resources(
            atom_count,
            derivative_order=derivative_order,
            limit_bytes=limit_bytes,
        )
        if not estimate.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected derivative order "
                f"{derivative_order}: estimated {estimate.conservative_peak_bytes} "
                f"bytes exceeds limit {estimate.limit_bytes} bytes "
                f"(B={estimate.basis_dimension})."
            )
        return estimate

    def _constant(self, reference: Any, values: object):
        torch = __import__("torch")
        numpy_dtype = np.float32 if reference.dtype is torch.float32 else np.float64
        return torch.tensor(
            np.array(values, dtype=numpy_dtype, copy=True),
            dtype=reference.dtype,
            device=reference.device,
        )

    def _switch(self, distance_ratio: Any):
        """Evaluate the historical switch used by the unchanged FP64 path."""

        torch = __import__("torch")
        shifted = distance_ratio - 0.5 * self._eta
        a = 1.0 - shifted
        z = a / self._eta
        polynomial = z**3 * (z * (6.0 * z - 15.0) + 10.0)
        return torch.where(
            a <= 0.0,
            torch.zeros_like(a),
            torch.where(a >= self._eta, torch.ones_like(a), polynomial),
        )

    def _geometry(self, positions: Any):
        torch = __import__("torch")
        if self._grid_tensors is not None:
            directions, weights, _ = self._grid_tensors
        else:
            directions = self._constant(positions, self._grid_directions)
            weights = self._constant(positions, self._grid_weights)
        radii_bohr = self._constant(positions, self._radii_angstrom / Bohr)
        centres_bohr = positions / Bohr
        # Optional leading batch axis: (B, N, 3) geometries of this molecule.
        nodes = centres_bohr[..., :, None, :] + radii_bohr[:, None, None] * directions
        pair_delta = nodes[..., :, :, None, :] - centres_bohr[..., None, None, :, :]
        pair_distance = torch.linalg.vector_norm(pair_delta, dim=-1)
        atom_count = len(self._symbols)
        owner_mask = torch.eye(atom_count, dtype=torch.bool, device=positions.device)[
            :, None, :
        ]
        safe_distance = torch.where(
            owner_mask, torch.ones_like(pair_distance), pair_distance
        )
        if bool(
            (safe_distance[~owner_mask.expand_as(safe_distance)] <= 1.0e-13)
            .any()
            .detach()
            .cpu()
        ):
            raise RuntimeError(
                "a ddPCM grid node coincides with a distinct sphere centre."
            )
        ratios = safe_distance / radii_bohr[None, None, :]
        if positions.dtype is torch.float32:
            chi, fi, ui = stable_fp32_partition(ratios, owner_mask, eta=self._eta)
        else:
            chi = torch.where(
                owner_mask, torch.zeros_like(ratios), self._switch(ratios)
            )
            fi = torch.sum(chi, dim=-1)
            ui = torch.clamp(1.0 - fi, min=0.0)
        return (
            directions,
            weights,
            radii_bohr,
            centres_bohr,
            nodes,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        )

    def _assess_topology(
        self, ratios: Any, chi: Any, fi: Any, ui: Any
    ) -> tuple[DDPCMTopologyCertificate, tuple[str, ...]]:
        torch = __import__("torch")
        count = len(self._symbols)
        nonself = ~torch.eye(count, dtype=torch.bool, device=fi.device)[:, None, :]
        relevant_ratios = ratios[nonself.expand_as(ratios)]
        lower = 1.0 - 0.5 * self._eta
        upper = 1.0 + 0.5 * self._eta
        switch_margin = torch.minimum(
            torch.abs(relevant_ratios - lower), torch.abs(relevant_ratios - upper)
        )
        transition = (chi > 0.0) & (chi < 1.0) & nonself
        transition_per_node = torch.any(transition, dim=-1)
        plateau_buried = (fi == 1.0) & ~transition_per_node
        active_f_margin_values = torch.abs(fi[transition_per_node] - 1.0)
        minimum_active = (
            float(active_f_margin_values.min().detach().cpu())
            if active_f_margin_values.numel()
            else None
        )
        minimum_switch = (
            float(switch_margin.min().detach().cpu()) if switch_margin.numel() else None
        )
        ambiguous_f = transition_per_node & (
            torch.abs(fi - 1.0) <= self._topology_margin
        )
        branch_margin_failed = (
            minimum_switch is not None and minimum_switch <= self._topology_margin
        ) or bool(ambiguous_f.any().detach().cpu())
        support = torch.where(
            chi == 0.0,
            torch.zeros_like(chi, dtype=torch.int8),
            torch.where(
                chi == 1.0,
                torch.full_like(chi, 2, dtype=torch.int8),
                torch.ones_like(chi, dtype=torch.int8),
            ),
        )
        topology_digest = hashlib.sha256(b"ddx-v0.8.0-discrete-topology-v1")
        for metadata in (support, ui > 0.0, fi > 1.0):
            array = np.ascontiguousarray(metadata.detach().cpu().numpy())
            topology_digest.update(str(array.shape).encode())
            topology_digest.update(b"\0")
            topology_digest.update(array.tobytes(order="C"))
        certificate = DDPCMTopologyCertificate(
            contract="ddx-v0.8.0-fixed-branch-margin-v1",
            topology_sha256=topology_digest.hexdigest(),
            active_node_count=int((ui > 0.0).sum().detach().cpu()),
            buried_plateau_count=int(plateau_buried.sum().detach().cpu()),
            transition_node_count=int(transition_per_node.sum().detach().cpu()),
            minimum_switch_margin=minimum_switch,
            minimum_active_f_margin=minimum_active,
        )
        failures = ("topology_branch_margin",) if branch_margin_failed else ()
        return certificate, failures

    def _certify_topology(
        self, ratios: Any, chi: Any, fi: Any, ui: Any
    ) -> DDPCMTopologyCertificate:
        torch = __import__("torch")
        if fi.dtype is torch.float32:
            owner = torch.eye(len(self._symbols), dtype=torch.bool, device=fi.device)[
                :, None, :
            ]
            partition = assess_fp32_partition(
                ratios,
                owner,
                chi,
                fi,
                ui,
                eta=self._eta,
                margin=self._topology_margin,
            )
            certificate = DDPCMTopologyCertificate(
                contract=partition.contract,
                topology_sha256=partition.support_sha256,
                active_node_count=partition.active_node_count,
                buried_plateau_count=partition.buried_plateau_node_count,
                transition_node_count=partition.transition_node_count,
                minimum_switch_margin=partition.minimum_switch_margin,
                minimum_active_f_margin=partition.minimum_active_f_margin,
            )
            failures = partition.hard_failures
        else:
            certificate, failures = TorchDDPCM._assess_topology(
                self, ratios, chi, fi, ui
            )
        if failures:
            raise RuntimeError(
                "ddPCM topology is within the certified branch-change margin."
            )
        return certificate

    def _point_source(
        self, nodes: Any, centres_bohr: Any, radii_bohr: Any, source: Any
    ):
        torch = __import__("torch")
        # Optional leading batch axis on nodes/centres/source (same ops unbatched).
        delta = nodes[..., :, :, None, :] - centres_bohr[..., None, None, :, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        if bool((distance <= 1.0e-13).any().detach().cpu()):
            raise RuntimeError("a point source coincides with a ddPCM surface node.")
        charges = source[..., 0]
        dipoles_bohr = (
            torch.stack((source[..., 4], source[..., 2], source[..., 3]), dim=-1) / Bohr
        )
        phi = torch.sum(
            charges[..., None, None, :] / distance
            + torch.sum(delta * dipoles_bohr[..., None, None, :, :], dim=-1)
            / distance**3,
            dim=-1,
        )

        basis = (self._lmax + 1) ** 2
        batch_shape = tuple(source.shape[:-2])
        psi = source.new_zeros((*batch_shape, len(self._symbols), basis))
        psi[..., 0] = math.sqrt(4.0 * math.pi) * source[..., 0]
        dipole_normalizer = Bohr * math.sqrt(4.0 * math.pi / 3.0)
        multipoles_l1 = source[..., (2, 3, 4)] / dipole_normalizer
        psi[..., 1:4] = (4.0 * math.pi / 3.0) * multipoles_l1 / radii_bohr[:, None]
        return phi, psi.reshape(*batch_shape, -1)

    def _operators(self, positions: Any, geometry: tuple[Any, ...]):
        torch = __import__("torch")
        if self._operator_assembly == "batched-fp32" or (
            positions.device.type == "cuda" and positions.dtype is torch.float32
        ):
            return self._operators_batched(positions, geometry)
        return self._operators_reference(positions, geometry)

    def _pair_chunk_blocks(
        self,
        design: Any,
        weights: Any,
        ell: Any,
        single_scale: Any,
        distance: Any,
        delta: Any,
        source_radius: Any,
        overlap: Any,
        target_weight: Any,
    ):
        """Return the ``L`` and ``D`` blocks of one bounded chunk of atom pairs.

        ``L_ij = Y^T W (-chi_ij/f_i (r/R_j)^l 4pi/(2l+1) Y_j)`` and
        ``D_ij = Y^T (W U_i) (4pi l/(2l+1) (r/R_j)^-(l+1) Y_j)`` in the ddX 0.8.0
        normalization, where ``Y`` is the real harmonic design of the target
        grid and ``Y_j`` that of the unit vectors from centre ``j``.  This is
        the unchanged per-pair algebra of the batched assembly; it is a method
        only so that the reverse pass may recompute it (memory policy).
        """
        unit = delta / distance[:, :, None]
        pair_count = distance.shape[0]
        source_design = _torch_real_harmonic_design(
            unit.reshape(-1, 3), lmax=self._lmax
        ).reshape(pair_count, self._n_lebedev, design.shape[1])
        ratio = distance / source_radius
        l_potential = -source_design * (
            overlap[:, :, None]
            * ratio[:, :, None] ** ell[None, None, :]
            * single_scale[None, None, :]
        )
        l_block = design.T @ (weights[None, :, None] * l_potential)
        d_scale = (
            4.0
            * math.pi
            * ell[None, None, :]
            / (2.0 * ell[None, None, :] + 1.0)
            * ratio[:, :, None] ** (-(ell[None, None, :] + 1.0))
        )
        d_block = design.T @ (target_weight[:, :, None] * source_design * d_scale)
        return l_block, d_block

    def _operators_batched(self, positions: Any, geometry: tuple[Any, ...]):
        """Assemble the same dense operators in bounded batches of atom pairs.

        The CUDA-FP32 path avoids a Python/kernel-launch round trip for every
        pair. It retains the full matrices and coordinate graph; topology,
        stability diagnostics and both direct solves remain in ``_state_torch``.
        """
        torch = __import__("torch")
        (
            directions,
            weights,
            radii,
            _,
            _,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        ) = geometry
        atom_count = len(self._symbols)
        basis = (self._lmax + 1) ** 2
        design = (
            self._grid_tensors[2]
            if self._grid_tensors is not None
            else _torch_real_harmonic_design(directions, lmax=self._lmax)
        )
        ell = self._constant(
            positions,
            np.concatenate(
                [np.full(2 * l + 1, l, dtype=np.float64) for l in range(self._lmax + 1)]
            ),
        )
        single_scale = 4.0 * math.pi / (2.0 * ell + 1.0)
        owner = torch.eye(atom_count, dtype=torch.bool, device=positions.device)
        ratios = torch.where(
            owner[:, None, :],
            torch.ones_like(pair_distance),
            pair_distance / radii[None, None, :],
        )
        normalizer = fp32_partition_normalizer(
            ratios, owner[:, None, :], fi, eta=self._eta
        )
        # An optional leading batch axis (B geometries of this molecule) is
        # folded into the target axis: row b*N+i is target atom i of member b,
        # whose sources are the N atoms of member b.  Unbatched, every reshape
        # below is a view and the pair schedule is unchanged.
        batch_shape = tuple(positions.shape[:-2])
        rows = math.prod(batch_shape) * atom_count
        pair_distance = pair_distance.reshape(rows, *pair_distance.shape[-2:])
        pair_delta = pair_delta.reshape(rows, *pair_delta.shape[-3:])
        chi = chi.reshape(rows, *chi.shape[-2:])
        normalizer = normalizer.reshape(rows, -1)
        L = positions.new_zeros((rows, atom_count, basis, basis))
        D = positions.new_zeros((rows, atom_count, basis, basis))
        ids = torch.arange(rows, device=positions.device)
        L[ids, ids % atom_count] = torch.diag(single_scale)
        target_weight = weights[None, :] * ui.reshape(rows, -1)
        self_potential = -0.5 * design * single_scale[None, :]
        D[ids, ids % atom_count] = design.T @ (
            target_weight[:, :, None] * self_potential
        )

        # Construct the invariant pair schedule on the host, once per assembly.
        # Bound temporary harmonic arrays even for explicit larger grid/order
        # requests; no atom pair is dropped or approximated.
        host_target, host_source = np.where(
            np.tile(~np.eye(atom_count, dtype=bool), (rows // atom_count, 1))
        )
        targets = torch.as_tensor(host_target, device=positions.device)
        sources = torch.as_tensor(host_source, device=positions.device)
        if self._memory_policy == "recompute-pair-chunks":
            # Checkpointed chunks are transient in both passes, so fewer,
            # larger launches are bounded by one chunk rather than by N^2.
            chunk_size = max(
                1, _RECOMPUTE_PAIR_CHUNK_ELEMENTS // (self._n_lebedev * basis)
            )
        else:
            chunk_size = min(
                _CUDA_PAIR_CHUNK_SIZE,
                max(1, 1_048_576 // (self._n_lebedev * basis)),
            )
        recompute = self._memory_policy == "recompute-pair-chunks"
        if recompute:
            from torch.utils.checkpoint import checkpoint
        for first in range(0, len(host_target), chunk_size):
            target = targets[first : first + chunk_size]
            source_index = sources[first : first + chunk_size]
            chunk_inputs = (
                design,
                weights,
                ell,
                single_scale,
                pair_distance[target, :, source_index],
                pair_delta[target, :, source_index, :],
                radii[source_index, None],
                chi[target, :, source_index] / normalizer[target],
                target_weight[target],
            )
            if recompute:
                # Non-reentrant checkpointing replays this chunk in the reverse
                # pass (also under create_graph=True for HVP/Hessian rows).
                l_block, d_block = checkpoint(
                    self._pair_chunk_blocks,
                    *chunk_inputs,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                l_block, d_block = self._pair_chunk_blocks(*chunk_inputs)
            L[target, source_index] = l_block
            D[target, source_index] = d_block
        dimension = atom_count * basis
        blocks = (*batch_shape, atom_count, atom_count, basis, basis)
        return (
            L.reshape(blocks).transpose(-3, -2).reshape(*batch_shape, dimension, -1),
            D.reshape(blocks).transpose(-3, -2).reshape(*batch_shape, dimension, -1),
            design,
            ui,
        )

    def _operators_reference(self, positions: Any, geometry: tuple[Any, ...]):
        """Historical CPU/FP64 pair-loop implementation, unchanged."""
        torch = __import__("torch")
        (
            directions,
            weights,
            radii,
            centres,
            nodes,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        ) = geometry
        atom_count = len(self._symbols)
        design = _torch_real_harmonic_design(directions, lmax=self._lmax)
        ell = self._constant(
            positions,
            np.concatenate(
                [np.full(2 * l + 1, l, dtype=np.float64) for l in range(self._lmax + 1)]
            ),
        )
        single_scale = 4.0 * math.pi / (2.0 * ell + 1.0)
        diagonal_l = torch.diag(single_scale)
        fp32_normalizer = None
        if positions.dtype is torch.float32:
            owner_mask = torch.eye(
                atom_count, dtype=torch.bool, device=positions.device
            )[:, None, :]
            ratios = torch.where(
                owner_mask,
                torch.ones_like(pair_distance),
                pair_distance / radii[None, None, :],
            )
            fp32_normalizer = fp32_partition_normalizer(
                ratios, owner_mask, fi, eta=self._eta
            )
        l_rows = []
        d_rows = []
        for target in range(atom_count):
            l_blocks = []
            d_blocks = []
            target_weight = weights * ui[target]
            for source_index in range(atom_count):
                if target == source_index:
                    l_blocks.append(diagonal_l)
                    self_potential = -0.5 * design * single_scale[None, :]
                    d_blocks.append(
                        design.T @ (target_weight[:, None] * self_potential)
                    )
                    continue
                distance = pair_distance[target, :, source_index]
                unit = pair_delta[target, :, source_index, :] / distance[:, None]
                source_design = _torch_real_harmonic_design(unit, lmax=self._lmax)
                ratio = distance / radii[source_index]
                if positions.dtype is torch.float32:
                    # For the proven lower branch, the ddX normalizer is the
                    # exact constant one even if rounded f itself equals one.
                    # On the buried branch it remains f, as in ddX.
                    normalizer = fp32_normalizer[target]
                else:
                    normalizer = torch.clamp(fi[target], min=1.0)
                overlap = chi[target, :, source_index] / normalizer
                l_potential = -source_design * (
                    overlap[:, None]
                    * ratio[:, None] ** ell[None, :]
                    * single_scale[None, :]
                )
                l_blocks.append(design.T @ (weights[:, None] * l_potential))
                d_scale = (
                    4.0
                    * math.pi
                    * ell
                    / (2.0 * ell + 1.0)
                    * ratio[:, None] ** (-(ell[None, :] + 1.0))
                )
                d_blocks.append(
                    design.T @ (target_weight[:, None] * source_design * d_scale)
                )
            l_rows.append(torch.cat(l_blocks, dim=1))
            d_rows.append(torch.cat(d_blocks, dim=1))
        return torch.cat(l_rows, dim=0), torch.cat(d_rows, dim=0), design, ui

    @staticmethod
    def _relative_residual(matrix: Any, solution: Any, rhs: Any) -> float:
        torch = __import__("torch")
        residual = torch.linalg.vector_norm(matrix @ solution - rhs)
        scale = torch.maximum(torch.linalg.vector_norm(rhs), rhs.new_tensor(1.0))
        return float((residual / scale).detach().cpu())

    @staticmethod
    def _assess_matrix_stability(
        matrix_name: str, matrix: Any
    ) -> tuple[MatrixStabilityDiagnostics, tuple[str, ...]]:
        """Assess numerical rank/conditioning outside the energy graph."""

        torch = __import__("torch")
        if (
            not torch.is_tensor(matrix)
            or matrix.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
            or matrix.shape[0] < 1
        ):
            raise ValueError(f"{matrix_name} must be a nonempty square tensor.")
        with torch.no_grad():
            # QR computes the full singular spectrum without the costly default
            # CUDA Jacobi iteration. This is not the approximate gesvda driver;
            # all rank/condition thresholds below remain unchanged.
            if matrix.device.type == "cuda" and matrix.dtype is torch.float32:
                singular_values = torch.linalg.svdvals(matrix.detach(), driver="gesvd")
            else:
                singular_values = torch.linalg.svdvals(matrix.detach())
            if not bool(torch.isfinite(singular_values).all().detach().cpu()):
                raise RuntimeError(
                    f"TorchDDPCM {matrix_name} singular values are non-finite."
                )
            maximum = float(singular_values[0].detach().cpu())
            minimum = float(singular_values[-1].detach().cpu())
            dimension = int(matrix.shape[0])
            epsilon = torch.finfo(matrix.dtype).eps
            rank_tolerance = dimension * epsilon * maximum
            numerical_rank = int(
                torch.count_nonzero(singular_values > rank_tolerance).detach().cpu()
            )
            reciprocal_condition = minimum / maximum if maximum > 0.0 else 0.0
            minimum_reciprocal = math.sqrt(epsilon)
            condition_number = maximum / minimum if minimum > 0.0 else math.inf
        diagnostics = MatrixStabilityDiagnostics(
            matrix_name=matrix_name,
            dimension=dimension,
            numerical_rank=numerical_rank,
            condition_number=condition_number,
            reciprocal_condition=reciprocal_condition,
            minimum_reciprocal_condition=minimum_reciprocal,
            rank_tolerance=rank_tolerance,
            maximum_singular_value=maximum,
            minimum_singular_value=minimum,
        )
        failures = (
            (f"{matrix_name}_rank_or_condition",)
            if numerical_rank != dimension or reciprocal_condition <= minimum_reciprocal
            else ()
        )
        return diagnostics, failures

    @staticmethod
    def _assess_matrix_stability_estimated(
        matrix_name: str, matrix: Any
    ) -> tuple[MatrixStabilityDiagnostics, tuple[str, ...]]:
        """Certify rank/conditioning with O(n^2) iterations, else use the SVD.

        For the detached matrix ``A`` (dimension ``n``), ``k`` power iterations
        on ``A^T A`` give ``s2 = ||A^T A x||`` with unit ``x``, a lower bound of
        ``sigma_max**2``.  With one LU factorization of ``A`` and ``B = A^-1``,
        ``k`` power iterations on ``B B^T`` (two triangular-solve pairs each,
        ``A^T y = z`` then ``A w = y``) give ``r2 = ||B B^T z||`` with unit
        ``z``, a lower bound of ``||B||_2**2 = sigma_min**-2``.  (The solves are
        accurate to about ``cond(A) eps``; matrices near the threshold are
        decided by the exact path below.)  Hence ``sigma_max_est <= sigma_max`` and
        ``sigma_min_est >= sigma_min``: the estimated reciprocal condition can
        only be optimistic.  It is accepted only when it clears the unchanged
        thresholds (``rcond > sqrt(eps)`` and ``sigma_min > n eps sigma_max``)
        by ``_STABILITY_ESTIMATE_GUARD``.  A singular factorization, a
        non-finite estimate, or anything inside the guard band is decided by
        the exact full-spectrum ``_assess_matrix_stability``.  The estimates
        never enter the energy graph; the direct solves and their residual
        checks are unchanged.
        """

        torch = __import__("torch")
        # A stack ``(B, n, n)`` is estimated by the same batched iterations and
        # returns one result per member; a single matrix returns one result.
        if (
            not torch.is_tensor(matrix)
            or matrix.ndim not in (2, 3)
            or matrix.shape[-2] != matrix.shape[-1]
            or matrix.shape[-1] < 1
            or (matrix.ndim == 3 and matrix.shape[0] < 1)
        ):
            raise ValueError(f"{matrix_name} must be a nonempty square tensor.")
        with torch.no_grad():
            A = matrix.detach()
            dimension = int(A.shape[-1])
            factors, pivots, info = torch.linalg.lu_factor_ex(A)
            generator = torch.Generator(device=A.device)
            generator.manual_seed(_STABILITY_ESTIMATE_SEED)
            start = torch.randn(
                (dimension, 2), generator=generator, dtype=A.dtype, device=A.device
            )
            x = start[:, :1] / torch.linalg.vector_norm(start[:, :1])
            z = start[:, 1:] / torch.linalg.vector_norm(start[:, 1:])
            x = x.expand(*A.shape[:-2], dimension, 1)
            z = z.expand(*A.shape[:-2], dimension, 1)
            s2 = r2 = None
            for _ in range(_STABILITY_ESTIMATE_ITERATIONS):
                y = A.mT @ (A @ x)
                s2 = torch.linalg.vector_norm(y, dim=(-2, -1), keepdim=True)
                x = y / s2
                w = torch.linalg.lu_solve(
                    factors,
                    pivots,
                    torch.linalg.lu_solve(factors, pivots, z, adjoint=True),
                )
                r2 = torch.linalg.vector_norm(w, dim=(-2, -1), keepdim=True)
                z = w / r2
            # One host transfer for the decision metadata of every member.
            host = torch.stack(
                [
                    value.to(torch.float64).reshape(-1)
                    for value in (s2, r2, info)
                ]
            ).cpu()
        epsilon = torch.finfo(matrix.dtype).eps
        minimum_reciprocal = math.sqrt(epsilon)
        results = []
        for index, (s2_host, r2_host, info_host) in enumerate(host.T.tolist()):
            member = matrix if matrix.ndim == 2 else matrix[index]
            if (
                info_host != 0.0
                or not math.isfinite(s2_host)
                or not math.isfinite(r2_host)
                or s2_host <= 0.0
                or r2_host <= 0.0
            ):
                results.append(TorchDDPCM._assess_matrix_stability(matrix_name, member))
                continue
            maximum = math.sqrt(s2_host)
            minimum = 1.0 / math.sqrt(r2_host)
            rank_tolerance = dimension * epsilon * maximum
            reciprocal_condition = minimum / maximum
            if not (
                reciprocal_condition >= _STABILITY_ESTIMATE_GUARD * minimum_reciprocal
                and minimum >= _STABILITY_ESTIMATE_GUARD * rank_tolerance
            ):
                results.append(TorchDDPCM._assess_matrix_stability(matrix_name, member))
                continue
            diagnostics = MatrixStabilityDiagnostics(
                matrix_name=matrix_name,
                dimension=dimension,
                numerical_rank=dimension,
                condition_number=maximum / minimum,
                reciprocal_condition=reciprocal_condition,
                minimum_reciprocal_condition=minimum_reciprocal,
                rank_tolerance=rank_tolerance,
                maximum_singular_value=maximum,
                minimum_singular_value=minimum,
                assessment="guarded-lu-power-estimate-v2",
            )
            results.append((diagnostics, ()))
        return results[0] if matrix.ndim == 2 else results

    @staticmethod
    def _validate_matrix_stability(
        matrix_name: str, matrix: Any
    ) -> MatrixStabilityDiagnostics:
        """Certify numerical rank/conditioning without entering the energy graph."""

        diagnostics, failures = TorchDDPCM._assess_matrix_stability(matrix_name, matrix)
        if failures:
            raise RuntimeError(
                f"TorchDDPCM {matrix_name} is rank deficient or ill-conditioned: "
                f"rank={diagnostics.numerical_rank}/{diagnostics.dimension}, "
                f"rcond={diagnostics.reciprocal_condition:.3e}, "
                f"required>{diagnostics.minimum_reciprocal_condition:.3e}."
            )
        return diagnostics

    def _validate_tensor_inputs(
        self, positions: Any, source: Any, *, batched: bool = False
    ) -> None:
        torch = __import__("torch")
        if not torch.is_tensor(positions) or not torch.is_tensor(source):
            raise TypeError("positions and source must be Torch tensors.")
        # ``batched``: one leading axis of B >= 1 geometries of this molecule.
        members = tuple(positions.shape[:1]) if batched else ()
        if (
            positions.ndim != 2 + len(members)
            or (batched and positions.shape[0] < 1)
            or positions.shape != (*members, len(self._symbols), 3)
            or source.shape
            != (*members, len(self._symbols), self.source_space.component_count)
            or not torch.is_floating_point(positions)
            or not torch.is_floating_point(source)
            or positions.dtype != source.dtype
            or positions.dtype != self._torch_dtype
            or positions.device != source.device
            or positions.device != self._torch_device
            or not bool(torch.isfinite(positions).all())
            or not bool(torch.isfinite(source).all())
        ):
            raise ValueError(
                "positions/source do not satisfy the continuum scalar contract."
            )
        if self._torch_dtype is torch.float32:
            if torch.is_autocast_enabled(positions.device.type):
                raise RuntimeError("TorchDDPCM float32 forbids autocast.")
            if (
                positions.device.type == "cuda"
                and torch.backends.cuda.matmul.allow_tf32
            ):
                raise RuntimeError("TorchDDPCM float32 forbids CUDA TF32 matmul.")

    def _topology_gate(self, ratios: Any, owner: Any, chi: Any, fi: Any, ui: Any):
        """Return ``(certificate, failures, fp32_partition)`` of one geometry."""

        torch = __import__("torch")
        fp32_partition = None
        if fi.dtype is torch.float32:
            fp32_partition = assess_fp32_partition(
                ratios,
                owner,
                chi,
                fi,
                ui,
                eta=self._eta,
                margin=self._topology_margin,
            )
            topology = DDPCMTopologyCertificate(
                contract=fp32_partition.contract,
                topology_sha256=fp32_partition.support_sha256,
                active_node_count=fp32_partition.active_node_count,
                buried_plateau_count=fp32_partition.buried_plateau_node_count,
                transition_node_count=fp32_partition.transition_node_count,
                minimum_switch_margin=fp32_partition.minimum_switch_margin,
                minimum_active_f_margin=fp32_partition.minimum_active_f_margin,
            )
            topology_failures = fp32_partition.hard_failures
            if fp32_partition.warnings:
                warnings.warn(
                    "ddPCM FP32 topology used a mathematically certified "
                    "one-sided/C2 branch: " + ", ".join(fp32_partition.warnings),
                    RuntimeWarning,
                    stacklevel=4,
                )
            if self._topology_ambiguity == "warn" and topology_failures:
                # Recorded in fp32_partition.hard_failures; see the policy note.
                warnings.warn(
                    "ddPCM FP32 multi-interior f=1 branch ambiguity was evaluated "
                    "on the FP32 branch and recorded, not rejected: "
                    + ", ".join(topology_failures),
                    RuntimeWarning,
                    stacklevel=4,
                )
                topology_failures = ()
        else:
            topology, topology_failures = self._assess_topology(ratios, chi, fi, ui)
        return topology, topology_failures, fp32_partition

    def _state_torch(
        self, positions: Any, source: Any, *, enforce_checks: bool = True
    ) -> TorchDDPCMState:
        torch = __import__("torch")
        self.configuration_sha256()
        self._validate_tensor_inputs(positions, source)
        if bool(torch.count_nonzero(source[:, _UNUSED_SOURCE_INDICES]).detach().cpu()):
            raise ValueError(
                "TorchDDPCM requires exact zeros in source columns (1,5,6,7)."
            )
        resource = self.estimate_resources(len(self._symbols))
        if not resource.within_limit:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{resource.conservative_peak_bytes} bytes exceeds limit "
                f"{resource.limit_bytes} bytes (B={resource.basis_dimension})."
            )
        geometry = self._geometry(positions)
        (
            directions,
            weights,
            radii,
            centres,
            nodes,
            pair_delta,
            pair_distance,
            chi,
            fi,
            ui,
        ) = geometry
        owner = torch.eye(
            len(self._symbols), dtype=torch.bool, device=positions.device
        )[:, None, :]
        ratios = torch.where(
            owner, torch.ones_like(pair_distance), pair_distance / radii[None, None, :]
        )
        topology, topology_failures, fp32_partition = self._topology_gate(
            ratios, owner, chi, fi, ui
        )
        if enforce_checks and topology_failures:
            raise RuntimeError(
                "ddPCM topology is within the certified branch-change margin."
            )
        phi, psi = self._point_source(nodes, centres, radii, source)
        L, D, design, ui = self._operators(positions, geometry)
        if self._operator_assembly == "batched-fp32":
            # rhs_i = -Y^T (w * U_i * Phi_i) for every sphere in one product.
            rhs = -((weights[None, :] * ui * phi) @ design).reshape(-1)
        else:
            rhs_blocks = [
                -(design.T @ (weights * ui[i] * phi[i]))
                for i in range(len(self._symbols))
            ]
            rhs = torch.cat(rhs_blocks)
        identity = torch.eye(
            resource.basis_dimension, dtype=positions.dtype, device=positions.device
        )
        r_inf = 2.0 * math.pi * identity - D
        r_eps = (
            2.0
            * math.pi
            * (self._dielectric + 1.0)
            / (self._dielectric - 1.0)
            * identity
            - D
        )
        assess_stability = (
            self._assess_matrix_stability_estimated
            if self._stability_check == "guarded-lu-power-estimate"
            else self._assess_matrix_stability
        )
        l_stability, l_failures = assess_stability("L", L)
        if enforce_checks and l_failures:
            raise RuntimeError(
                "TorchDDPCM L is rank deficient or ill-conditioned: "
                f"rank={l_stability.numerical_rank}/{l_stability.dimension}, "
                f"rcond={l_stability.reciprocal_condition:.3e}, "
                f"required>{l_stability.minimum_reciprocal_condition:.3e}."
            )
        reps_stability, reps_failures = assess_stability("R_epsilon", r_eps)
        if enforce_checks and reps_failures:
            raise RuntimeError(
                "TorchDDPCM R_epsilon is rank deficient or ill-conditioned: "
                f"rank={reps_stability.numerical_rank}/{reps_stability.dimension}, "
                f"rcond={reps_stability.reciprocal_condition:.3e}, "
                f"required>{reps_stability.minimum_reciprocal_condition:.3e}."
            )
        try:
            dielectric_rhs = torch.linalg.solve(r_eps, r_inf @ rhs)
            solution = torch.linalg.solve(L, dielectric_rhs)
        except torch.OutOfMemoryError:
            raise  # a memory error stays one, so callers can shrink the work
        except RuntimeError as exc:
            raise RuntimeError("TorchDDPCM dense linear solve failed.") from exc
        reps_residual = self._relative_residual(r_eps, dielectric_rhs, r_inf @ rhs)
        l_residual = self._relative_residual(L, solution, dielectric_rhs)
        if not math.isfinite(reps_residual) or not math.isfinite(l_residual):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite residual.")
        # Keep the historical FP64 machine floor for explicit ultra-tight
        # overrides.  Dtype-aware defaults are resolved in the constructor.
        limit = max(100.0 * np.finfo(np.float64).eps, self._solve_residual_tolerance)
        residual_failures = tuple(
            name
            for name, value in (
                ("R_epsilon_residual", reps_residual),
                ("L_residual", l_residual),
            )
            if value > limit
        )
        if enforce_checks and residual_failures:
            raise RuntimeError(
                "TorchDDPCM dense solve residual exceeded its declared tolerance."
            )
        energy = 0.5 * torch.dot(psi, solution) * HARTREE_TO_EV
        if not bool(torch.isfinite(energy).detach().cpu()):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite energy.")
        return TorchDDPCMState(
            energy=energy,
            L=L,
            D=D,
            rhs=rhs,
            dielectric_rhs=dielectric_rhs,
            solution=solution,
            topology=topology,
            resource=resource,
            l_stability=l_stability,
            reps_stability=reps_stability,
            reps_relative_residual=reps_residual,
            l_relative_residual=l_residual,
            solve_residual_limit=limit,
            assessment_gate_failures=(
                topology_failures + l_failures + reps_failures + residual_failures
            ),
            fp32_partition=fp32_partition,
        )

    def _energy_torch(self, positions: Any, source: Any):
        return self._state_torch(positions, source).energy

    def normalizer_branches(self, positions: Any):
        """Detached ``f > 1`` side of ``chi/max(1, f)`` for every grid node.

        The overlap normalizer is the only non-C2 element of the ddPCM scalar
        (the partition switches are quintic, C2).  Comparing these masks of two
        geometries tells whether a finite difference between them crosses the
        kink.  Accepts ``(N,3)`` or ``(B,N,3)`` coordinates.
        """

        torch = __import__("torch")
        with torch.no_grad():
            geometry = self._geometry(positions.detach())
            radii, pair_distance, fi = geometry[2], geometry[6], geometry[8]
            if fi.dtype is torch.float32:
                owner = torch.eye(
                    len(self._symbols), dtype=torch.bool, device=fi.device
                )[:, None, :]
                ratios = torch.where(
                    owner,
                    torch.ones_like(pair_distance),
                    pair_distance / radii[None, None, :],
                )
                normalizer = fp32_partition_normalizer(
                    ratios, owner, fi, eta=self._eta
                )
            else:
                normalizer = torch.clamp(fi, min=1.0)
            return normalizer > 1.0

    def energy_torch_batch(self, positions: Any, source: Any):
        """Return the energies ``[B]`` (eV) of ``B`` geometries of this molecule.

        ``positions`` is ``(B, N, 3)`` and ``source`` ``(B, N, 8)``.  Every
        member solves the unchanged equations of ``_state_torch``: the same
        bounded pair chunks assemble all ``L``/``D`` blocks, two batched direct
        solves give ``X = L^-1 R_eps^-1 R_inf rhs`` and ``E = psi.X/2``.  Each
        member passes the same topology, stability and residual gates as an
        unbatched evaluation; one failing member fails the call.  Only the
        ``batched-fp32`` assembly policy (V5) is supported.  Batched kernels
        round differently, so members agree with unbatched evaluations to
        float32 rounding, not bitwise.
        """

        torch = __import__("torch")
        if self._operator_assembly != "batched-fp32":
            raise NotImplementedError(
                "Batched ddPCM energies require the batched-fp32 assembly policy."
            )
        self.configuration_sha256()
        self._validate_tensor_inputs(positions, source, batched=True)
        if bool(
            torch.count_nonzero(source[..., _UNUSED_SOURCE_INDICES]).detach().cpu()
        ):
            raise ValueError(
                "TorchDDPCM requires exact zeros in source columns (1,5,6,7)."
            )
        members = int(positions.shape[0])
        resource = self.estimate_resources(len(self._symbols))
        if members * resource.conservative_peak_bytes > resource.limit_bytes:
            raise MemoryError(
                "TorchDDPCM dense preflight rejected allocation: estimated "
                f"{members} x {resource.conservative_peak_bytes} bytes exceeds "
                f"limit {resource.limit_bytes} bytes (B={resource.basis_dimension})."
            )
        geometry = self._geometry(positions)
        _, weights, radii, centres, nodes, _, pair_distance, chi, fi, ui = geometry
        owner = torch.eye(
            len(self._symbols), dtype=torch.bool, device=positions.device
        )[:, None, :]
        ratios = torch.where(
            owner, torch.ones_like(pair_distance), pair_distance / radii[None, None, :]
        )
        for member in range(members):
            _, failures, _ = self._topology_gate(
                ratios[member], owner, chi[member], fi[member], ui[member]
            )
            if failures:
                raise RuntimeError(
                    "ddPCM topology is within the certified branch-change margin."
                )
        phi, psi = self._point_source(nodes, centres, radii, source)
        L, D, design, ui = self._operators_batched(positions, geometry)
        # rhs_i = -Y^T (w * U_i * Phi_i) for every sphere of every member.
        rhs = -((weights[None, :] * ui * phi) @ design).reshape(members, -1)
        identity = torch.eye(
            resource.basis_dimension, dtype=positions.dtype, device=positions.device
        )
        r_inf = 2.0 * math.pi * identity - D
        r_eps = (
            2.0
            * math.pi
            * (self._dielectric + 1.0)
            / (self._dielectric - 1.0)
            * identity
            - D
        )
        for name, matrices in (("L", L), ("R_epsilon", r_eps)):
            # The guarded estimate iterates on the whole stack at once.
            assessed = (
                self._assess_matrix_stability_estimated(name, matrices)
                if self._stability_check == "guarded-lu-power-estimate"
                else [self._assess_matrix_stability(name, matrix) for matrix in matrices]
            )
            for stability, failures in assessed:
                if failures:
                    raise RuntimeError(
                        f"TorchDDPCM {name} is rank deficient or ill-conditioned: "
                        f"rank={stability.numerical_rank}/{stability.dimension}, "
                        f"rcond={stability.reciprocal_condition:.3e}, "
                        f"required>{stability.minimum_reciprocal_condition:.3e}."
                    )
        reps_rhs = (r_inf @ rhs[..., None])[..., 0]
        try:
            dielectric_rhs = torch.linalg.solve(r_eps, reps_rhs)
            solution = torch.linalg.solve(L, dielectric_rhs)
        except torch.OutOfMemoryError:
            raise  # a memory error stays one, so callers can shrink the work
        except RuntimeError as exc:
            raise RuntimeError("TorchDDPCM dense linear solve failed.") from exc
        limit = max(100.0 * np.finfo(np.float64).eps, self._solve_residual_tolerance)
        for member in range(members):
            residuals = (
                self._relative_residual(
                    r_eps[member], dielectric_rhs[member], reps_rhs[member]
                ),
                self._relative_residual(
                    L[member], solution[member], dielectric_rhs[member]
                ),
            )
            if not all(math.isfinite(value) for value in residuals):
                raise RuntimeError(
                    "TorchDDPCM dense solve produced a non-finite residual."
                )
            if max(residuals) > limit:
                raise RuntimeError(
                    "TorchDDPCM dense solve residual exceeded its declared tolerance."
                )
        energy = 0.5 * torch.sum(psi * solution, dim=-1) * HARTREE_TO_EV
        if not bool(torch.isfinite(energy).all().detach().cpu()):
            raise RuntimeError("TorchDDPCM dense solve produced a non-finite energy.")
        return energy

    def diagnostics(
        self, positions: Any, source: Any, *, allow_unqualified: bool = False
    ) -> dict[str, object]:
        """Evaluate once and return detached diagnostics; never used for derivatives."""

        if type(allow_unqualified) is not bool:
            raise TypeError("allow_unqualified must be bool.")
        torch = __import__("torch")
        with torch.no_grad():
            state = self._state_torch(
                positions.detach(),
                source.detach(),
                enforce_checks=not allow_unqualified,
            )
        failed_gates = []
        if any(
            name == "topology_branch_margin" for name in state.assessment_gate_failures
        ):
            failed_gates.append("topology")
        if any(
            name.endswith("_rank_or_condition")
            for name in state.assessment_gate_failures
        ):
            failed_gates.append("matrix_stability")
        if any(name.endswith("_residual") for name in state.assessment_gate_failures):
            failed_gates.append("solve_residual")
        execution_receipt = {
            "contract": "torch-ddpcm-dense-execution-receipt-v1",
            "observation_mode": ("unqualified-raw" if allow_unqualified else "strict"),
            "allow_unqualified": allow_unqualified,
            "dtype": str(self._torch_dtype),
            "device": str(self._torch_device),
            "lmax": self._lmax,
            "n_lebedev": self._n_lebedev,
            "grid_sha256": self._grid_sha256,
            "eta": self._eta,
            "dielectric": self._dielectric,
            "backend": self._numerical_policy["backend"],
            "storage": "full-dense",
            "operator_assembly": (
                "bounded-pair-batched-cuda-fp32-v1"
                if self._torch_device.type == "cuda"
                and self._torch_dtype is torch.float32
                else (
                    "bounded-pair-batched-fp32-v1"
                    if self._operator_assembly == "batched-fp32"
                    else "reference-pair-loop-v1"
                )
            ),
            "svd_driver": (
                "gesvd"
                if self._torch_device.type == "cuda"
                and self._torch_dtype is torch.float32
                else "runtime-default"
            ),
            "source_tile": "not-applicable-full-dense",
            "linear_solver": "torch.linalg.solve",
            "linear_solve_count": 2,
            "solve_residual_tolerance": self._solve_residual_tolerance,
            "effective_solve_residual_limit": state.solve_residual_limit,
            "topology_margin": self._topology_margin,
            "L_shape": list(state.L.shape),
            "D_shape": list(state.D.shape),
            "positions_shape": list(positions.shape),
            "source_shape": list(source.shape),
            "positions_dtype": str(positions.dtype),
            "source_dtype": str(source.dtype),
            "positions_device": str(positions.device),
            "source_device": str(source.device),
            "state_tensors": {
                name: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                }
                for name, value in (
                    ("energy", state.energy),
                    ("L", state.L),
                    ("D", state.D),
                    ("rhs", state.rhs),
                    ("dielectric_rhs", state.dielectric_rhs),
                    ("solution", state.solution),
                )
            },
            "autocast_policy": self._numerical_policy.get(
                "autocast", "not-applicable-float64"
            ),
            "autocast_active": torch.is_autocast_enabled(positions.device.type),
            "tf32_policy": self._numerical_policy.get("tf32", "not-applicable-float64"),
            "tf32_active": bool(
                positions.device.type == "cuda"
                and torch.backends.cuda.matmul.allow_tf32
            ),
        }
        if (
            self._operator_assembly != "device-default"
            or self._stability_check != "full-spectrum-svd"
            or self._memory_policy != "retain"
            or self._topology_ambiguity != "reject"
        ):
            # Historical receipts keep their exact key set; non-default
            # execution policies report what actually decided each gate.
            execution_receipt.update(
                {
                    "operator_assembly_policy": self._operator_assembly,
                    "stability_check": self._stability_check,
                    "stability_assessments": {
                        "L": state.l_stability.assessment,
                        "R_epsilon": state.reps_stability.assessment,
                    },
                    "reverse_memory_policy": self._memory_policy,
                    "topology_ambiguity": self._topology_ambiguity,
                }
            )
        result = {
            "provider_id": self.provider_id,
            "configuration_sha256": self.configuration_sha256(),
            "provenance_sha256": self.provenance_sha256,
            "energy_eV": float(state.energy.detach().cpu()),
            "topology": asdict(state.topology),
            "resource": asdict(state.resource),
            "L_stability": asdict(state.l_stability),
            "R_epsilon_stability": asdict(state.reps_stability),
            "reps_relative_residual": state.reps_relative_residual,
            "l_relative_residual": state.l_relative_residual,
            "assessment_gate_pass": not state.assessment_gate_failures,
            "assessment_gate_failures": list(state.assessment_gate_failures),
            "failed_gates": failed_gates,
            "scientific_admitted": False,
            "execution_receipt": execution_receipt,
        }
        if state.fp32_partition is not None:
            result["fp32_partition"] = asdict(state.fp32_partition)
            result["topology_warnings"] = list(state.fp32_partition.warnings)
        else:
            result["topology_warnings"] = []
        return result


__all__ = [
    "DDPCMTopologyCertificate",
    "DenseResourceEstimate",
    "MatrixStabilityDiagnostics",
    "TORCH_DDPCM_PROVIDER_ID",
    "TorchDDPCM",
    "TorchDDPCMState",
]
