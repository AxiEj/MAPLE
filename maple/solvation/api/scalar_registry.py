"""Machine-readable registry of versioned Route-2 scalar definitions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Mapping

from .capabilities import (
    CapabilityStatus,
    ExecutionCapability,
    ExecutionStatus,
    _validated_operation_policies,
)
from .state_registry import PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID

EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-v1"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CPU_V2 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-nonmd-cpu-v2"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CUDA_V2 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-nonmd-cuda-v2"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v3"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cuda-v3"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v4"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cuda-v4"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v5"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cuda-v5"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v6"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cuda-v6"
)
# Opt-in exploratory scalar with v5 execution: Branch-A ddPCM radii and the
# fitted SM8-form CDS (docs/route2/CDS_FIRST_OLS_STATUS.md); never a default.
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CPU_V5 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-sm8ols-a-torch-cpu-v5"
)
EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CUDA_V5 = (
    "route2-experimental-pure-macepolar-frozen-point-l1-ddpcm-sm8ols-a-torch-cuda-v5"
)
PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID = (
    "route2-pure-macepolar-torch-analytic-v3-contract-tests"
)
PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID = (
    "route2-pure-macepolar-torch-fp32-v4-engineering-tests"
)
PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID = (
    "route2-pure-macepolar-torch-fp32-v5-engineering-tests"
)
# Retain the strict historical combined identifier. Current V6 verifies the
# numerical implementation only, independently of default-migration timing.
PURE_MACEPOLAR_TORCH_FP32_V6_ENGINEERING_EVIDENCE_ID = (
    "route2-pure-macepolar-torch-fp32-v6-engineering-tests"
)
PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID = (
    "route2-pure-macepolar-torch-fp32-v6-explicit-numerics-v1"
)
MACE_POLAR_REALSPACE_NODE_FP64_V2 = "mace-polar-realspace-node-fp64-v2"
PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID = (
    "route2-pure-macepolar-torch-fp32-v5-sm8ols-a-engineering-tests"
)
PURE_MACEPOLAR_POINT_L1_MNSOL505_DEVELOPMENT_EVIDENCE_ID = (
    "route2-pure-macepolar-point-l1-mnsol505-development-evidence-v1"
)

@dataclass(frozen=True, slots=True)
class ScalarDefinition:
    scalar_id: str
    exact_formula: str
    implementation_entry_point: str
    included_components: tuple[str, ...]
    excluded_components: tuple[str, ...]
    source_representation: str
    field_convention: str
    continuum_profile: str
    cavity_profile: str
    nonpolar_profile: str
    state_equation_id: str
    derivative_route: str
    experimental_execution: ExecutionStatus = ExecutionStatus()
    experimental_operation_policies: tuple[tuple[ExecutionCapability, str], ...] = ()
    experimental_evidence_artifact_ids: tuple[str, ...] = ()
    admitted_capabilities: CapabilityStatus = CapabilityStatus()
    evidence_artifact_ids: tuple[str, ...] = ()
    enabled: bool = False

    def __post_init__(self) -> None:
        for name in (
            "scalar_id",
            "exact_formula",
            "implementation_entry_point",
            "source_representation",
            "field_convention",
            "continuum_profile",
            "cavity_profile",
            "nonpolar_profile",
            "state_equation_id",
            "derivative_route",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        for name in (
            "included_components",
            "excluded_components",
            "experimental_evidence_artifact_ids",
            "evidence_artifact_ids",
        ):
            values = tuple(getattr(self, name))
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"{name} must contain only non-empty strings.")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} entries must be unique.")
            object.__setattr__(self, name, values)
        overlap = set(self.included_components) & set(self.excluded_components)
        if overlap:
            raise ValueError(
                f"Components cannot be both included and excluded: {sorted(overlap)}"
            )
        if not isinstance(self.admitted_capabilities, CapabilityStatus):
            raise TypeError("admitted_capabilities must be a CapabilityStatus.")
        if not isinstance(self.experimental_execution, ExecutionStatus):
            raise TypeError("experimental_execution must be an ExecutionStatus.")
        policies = _validated_operation_policies(
            self.experimental_operation_policies,
            self.experimental_execution,
        )
        object.__setattr__(self, "experimental_operation_policies", policies)
        experimental = bool(self.experimental_execution.available_operations)
        experimental_evidence = bool(self.experimental_evidence_artifact_ids)
        if experimental and not experimental_evidence:
            raise ValueError(
                "An experimental execution surface requires evidence artifact IDs."
            )
        if experimental_evidence and not experimental:
            raise ValueError(
                "Experimental evidence cannot be attached without an execution surface."
            )
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a bool.")
        admitted = bool(self.admitted_capabilities.enabled_tiers)
        if admitted and not self.enabled:
            raise ValueError("An admitted scalar must be enabled.")
        if admitted and not self.evidence_artifact_ids:
            raise ValueError("An admitted scalar requires evidence artifact IDs.")
        if self.enabled and not self.admitted_capabilities.energy:
            raise ValueError("An enabled scalar must admit energy capability.")
        if self.evidence_artifact_ids and not admitted:
            raise ValueError(
                "Admission evidence cannot be attached without an admitted capability."
            )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable registry record."""

        return {
            "scalar_id": self.scalar_id,
            "exact_formula": self.exact_formula,
            "implementation_entry_point": self.implementation_entry_point,
            "included_components": list(self.included_components),
            "excluded_components": list(self.excluded_components),
            "source_representation": self.source_representation,
            "field_convention": self.field_convention,
            "continuum_profile": self.continuum_profile,
            "cavity_profile": self.cavity_profile,
            "nonpolar_profile": self.nonpolar_profile,
            "state_equation_id": self.state_equation_id,
            "derivative_route": self.derivative_route,
            "experimental_execution": self.experimental_execution.as_dict(),
            "experimental_operation_policies": {
                operation.value: policy_id
                for operation, policy_id in self.experimental_operation_policies
            },
            "experimental_evidence_artifact_ids": list(
                self.experimental_evidence_artifact_ids
            ),
            "experimental_enabled": bool(
                self.experimental_execution.available_operations
            ),
            "admitted_capabilities": {
                "E": self.admitted_capabilities.energy,
                "F": self.admitted_capabilities.conservative_force,
                "H": self.admitted_capabilities.hessian,
                "V": self.admitted_capabilities.variational_functional,
                "M": self.admitted_capabilities.molecular_dynamics,
            },
            "evidence_artifact_ids": list(self.evidence_artifact_ids),
            "enabled": self.enabled,
        }


_torch_frozen_scalar = partial(
    ScalarDefinition,
    implementation_entry_point=(
        "maple.solvation.experimental.mace_polar_torch:"
        "build_smd_mace_polar_torch_pes"
    ),
    source_representation=(
        "coordinate-connected zero-field MACE-POLAR l<=1 learned block in "
        "[q,y,z,x] order with the unused second radial block fixed to zero"
    ),
    field_convention=(
        "ddPCM point-multipole energy cotangent embedded in the registered "
        "MACE-POLAR radial-GTO field-dual space under its Q pairing"
    ),
    state_equation_id=PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID,
    experimental_execution=ExecutionStatus(
        energy=True,
        force=True,
        hessian_vector_product=True,
        hessian=True,
    ),
)

_TORCH_EXCLUDED_COMPONENTS = (
    "mace_mdp_permanent_source",
    "field_conditioned_macepolar_energy_difference",
    "mutual_ml_continuum_fixed_point",
    "periodic_stress",
    "coordinate_finite_difference",
    "pyddx_live_evaluation",
    "pyscf_live_cds_evaluation",
)

_TORCH_FP32_DERIVATIVE_ROUTE = (
    "torch.float32 autograd of the single connected total-energy graph; "
    "analytic force, HVP, and Cartesian Hessian; no coordinate finite "
    "difference or legacy-kernel fallback"
)


def _pure_nonmd_scalar(scalar_id: str) -> ScalarDefinition:
    """Return a device-specific v2 identity without claiming new evidence."""

    return ScalarDefinition(
        scalar_id=scalar_id,
        exact_formula=(
            "E(R)=E_vac^MACE-POLAR(R)+G_ddPCM[R,c0(R)]+G_SMD-CDS(R); "
            "c0(R)=M_MACE-POLAR(R,u=0)"
        ),
        implementation_entry_point=(
            "maple.solvation.experimental:build_smd_mace_polar_frozen_point_ddx_pes"
        ),
        included_components=(
            "macepolar_zero_field_vacuum_energy",
            "ddx_ddpcm_point_l1_half_coupling_electrostatic",
            "pyscf_smd_cds",
        ),
        excluded_components=(
            "mace_mdp_permanent_source",
            "field_conditioned_macepolar_energy_difference",
            "mutual_ml_continuum_fixed_point",
            "periodic_stress",
            "common_variational_functional",
        ),
        source_representation=(
            "unmodified zero-field MACE-POLAR l<=1 learned block mapped without "
            "fitting to ddX point multipoles; the unused second radial block is zero"
        ),
        field_convention=(
            "ddX point-multipole energy cotangent embedded back into the registered "
            "MACE-POLAR radial-GTO field-dual space under its Q pairing"
        ),
        continuum_profile="ddx-ddpcm-macepolar-point-l1-embedding-v1",
        cavity_profile="ddx-union-of-spheres-exposed-lebedev-v0p8p0",
        nonpolar_profile="pyscf-2.13.1-smd-cds-legacy-v1",
        state_equation_id=PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID,
        derivative_route=(
            "analytic complete chain-rule force of the declared scalar; molecular "
            "virial from that force; Richardson HVP/H from the same force with "
            "explicit partial-topology policy for PySCF SMD-CDS"
        ),
    )


def _pure_torch_analytic_scalar(scalar_id: str) -> ScalarDefinition:
    """Return one device-specific v3 callable identity without admission."""

    return _torch_frozen_scalar(
        scalar_id=scalar_id,
        exact_formula=(
            "E(R)=E_vac^MACE-POLAR(R)+G_ddPCM[R,c0(R)]+G_SMD-CDS^legacy(R); "
            "c0(R)=M_MACE-POLAR(R,u=0)"
        ),
        included_components=(
            "macepolar_zero_field_vacuum_energy_torch",
            "ddpcm_point_l1_half_coupling_electrostatic_torch",
            "legacy_smd_cds_torch",
        ),
        excluded_components=(
            *_TORCH_EXCLUDED_COMPONENTS,
            "common_variational_functional",
        ),
        continuum_profile="torch-dense-ddpcm-l15-n1202-eta0p1-tol1e-12-v3",
        cavity_profile="torch-ddpcm-union-of-spheres-exposed-lebedev-v3",
        nonpolar_profile="torch-legacy-smd-cds",
        derivative_route=(
            "torch.float64 autograd of the single connected total-energy graph; "
            "analytic force, HVP, and Cartesian Hessian; no coordinate finite "
            "difference or legacy-kernel fallback"
        ),
        experimental_operation_policies=(
            (
                ExecutionCapability.HESSIAN_VECTOR_PRODUCT,
                "torch-autograd-certified-topology-v3",
            ),
            (
                ExecutionCapability.HESSIAN,
                "torch-autograd-certified-topology-v3",
            ),
        ),
        experimental_evidence_artifact_ids=(
            PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID,
        ),
    )


def _pure_torch_fp32_analytic_scalar(scalar_id: str) -> ScalarDefinition:
    """Return one device-specific v4 FP32 callable identity without admission."""

    return _torch_frozen_scalar(
        scalar_id=scalar_id,
        exact_formula=(
            "E(R)=E_vac^MACE-POLAR(R)+G_ddPCM[R,c0(R)]+G_SMD-CDS^legacy(R); "
            "c0(R)=M_MACE-POLAR(R,u=0)"
        ),
        included_components=(
            "macepolar_zero_field_vacuum_energy_torch_float32",
            "ddpcm_point_l1_half_coupling_electrostatic_torch_float32_l5_n194",
            "legacy_smd_cds_torch_float32",
        ),
        excluded_components=(
            *_TORCH_EXCLUDED_COMPONENTS,
            "common_variational_functional",
        ),
        continuum_profile=(
            "torch-dense-ddpcm-float32-l5-n194-eta0p1-precision-scaled-residual-v4"
        ),
        cavity_profile="torch-ddpcm-union-of-spheres-exposed-lebedev194-v4",
        nonpolar_profile="torch-legacy-smd-cds-float32-v4",
        derivative_route=_TORCH_FP32_DERIVATIVE_ROUTE,
        experimental_evidence_artifact_ids=(
            PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID,
        ),
    )


def _pure_torch_fp32_smooth_cds_scalar(scalar_id: str) -> ScalarDefinition:
    """Return one device-specific v5 FP32 callable identity without admission.

    v5 keeps the v4 ddPCM equations and parameters (FP32, lmax 5, Lebedev 194)
    with execution-only policies, and replaces the analytic DAREAL area in
    SMD-CDS by the smooth Lebedev accessible surface; it is a distinct scalar.
    """

    return _torch_frozen_scalar(
        scalar_id=scalar_id,
        exact_formula=(
            "E(R)=E_vac^MACE-POLAR(R)+G_ddPCM[R,c0(R)]+G_SMD-CDS^smooth(R); "
            "c0(R)=M_MACE-POLAR(R,u=0); G_SMD-CDS^smooth=0.001*sum_k "
            "A_k^smooth(R)(sigma_k(R)+sigma^M) kcal/mol with "
            "A_k^smooth=R_k^2 sum_p w_p prod_j h((|r_k+R_k u_p-r_j|-R_j)/w+1/2), "
            "Lebedev 2702, w=0.3 A, h the C2 quintic step"
        ),
        included_components=(
            "macepolar_zero_field_vacuum_energy_torch_float32",
            "ddpcm_point_l1_half_coupling_electrostatic_torch_float32_l5_n194",
            "smooth_lebedev_smd_cds_torch_float32",
        ),
        excluded_components=(
            *_TORCH_EXCLUDED_COMPONENTS,
            "legacy_dareal_analytic_area",
            "common_variational_functional",
        ),
        continuum_profile=(
            "torch-ddpcm-float32-l5-n194-eta0p1-precision-scaled-residual-"
            "cuda-matrix-free-gmres-adjoint-cpu-dense-batched-guarded-lu-estimate-"
            "recompute-pair-chunks-v5"
        ),
        cavity_profile="torch-ddpcm-union-of-spheres-exposed-lebedev194-v4",
        nonpolar_profile="torch-smooth-lebedev2702-w0p3-smd-cds-float32-v5",
        derivative_route=_TORCH_FP32_DERIVATIVE_ROUTE,
        experimental_evidence_artifact_ids=(
            PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
        ),
    )


def _pure_torch_fp32_precise_sum_scalar(scalar_id: str) -> ScalarDefinition:
    """Version V5 physics with an opt-in connected FP64 energy ledger."""

    base = _pure_torch_fp32_smooth_cds_scalar(scalar_id)
    return replace(
        base,
        exact_formula=(
            "E64(R)=E_vac,component64^MACE-POLAR(R)+"
            "float64(G_ddPCM32[R,c0(R)])+float64(G_SMD-CDS32^smooth(R)); "
            "c0(R)=M_MACE-POLAR,FP32(R,u=0); energy accumulation policy="
            f"{MACE_POLAR_REALSPACE_NODE_FP64_V2}"
        ),
        included_components=(
            "macepolar_zero_field_vacuum_energy_fp32_graph_fp64_ledger",
            *base.included_components[1:],
        ),
        source_representation=(
            "coordinate-connected zero-field FP32 MACE-POLAR l<=1 learned block "
            "in [q,y,z,x] order; complete vacuum components accumulated by "
            f"{MACE_POLAR_REALSPACE_NODE_FP64_V2}"
        ),
        derivative_route=(
            "FP64 total-energy autograd through FP32 coordinate/model/source/"
            "ddPCM/CDS kernels using energy accumulation policy "
            f"{MACE_POLAR_REALSPACE_NODE_FP64_V2}; analytic force, HVP and Cartesian "
            "Hessian; explicit force-difference HVP/Hessian on memory exhaustion only"
        ),
        experimental_evidence_artifact_ids=(
            PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID,
        ),
    )


def _pure_torch_fp32_sm8ols_a_scalar(scalar_id: str) -> ScalarDefinition:
    """Return one device-specific v5-sm8ols-a FP32 callable identity.

    Exploratory, opt-in and without admission: the v5 ddPCM execution with the
    Branch-A Coulomb radii and the fitted SM8-form CDS of the neutral OLS
    candidate (docs/route2/CDS_FIRST_OLS_STATUS.md) on the v5 smooth surface.
    """

    return _torch_frozen_scalar(
        scalar_id=scalar_id,
        exact_formula=(
            "E(R)=E_vac^MACE-POLAR(R)+G_ddPCM[R,c0(R);R_A]+G_SM8-CDS^smooth(R); "
            "c0(R)=M_MACE-POLAR(R,u=0); R_A=1.1*R_SMD(original solvent)+0.10 A; "
            "G_SM8-CDS^smooth=0.001*sum_k A_k^smooth(R)(sigma_k(R)+sigma^M) "
            "kcal/mol with SM8 Table 6 forms and the 2026-10-22 neutral OLS "
            "coefficients (alpha_eff=0.8 alpha, beta_eff=1.1 beta), "
            "A_k^smooth on Lebedev 2702, w=0.3 A, sphere radius 0.95*Bondi+0.4 A"
        ),
        included_components=(
            "macepolar_zero_field_vacuum_energy_torch_float32",
            "ddpcm_point_l1_half_coupling_electrostatic_torch_float32_l5_n194",
            "smooth_lebedev_sm8_ols_a_cds_torch_float32",
        ),
        excluded_components=(
            *_TORCH_EXCLUDED_COMPONENTS,
            "legacy_dareal_analytic_area",
            "common_variational_functional",
            "published_smd_cds_parameters",
        ),
        continuum_profile=(
            "torch-ddpcm-float32-l5-n194-eta0p1-precision-scaled-residual-"
            "cuda-matrix-free-gmres-adjoint-cpu-dense-batched-guarded-lu-estimate-"
            "recompute-pair-chunks-v5"
        ),
        cavity_profile=(
            "torch-ddpcm-union-of-spheres-exposed-lebedev194-"
            "branch-a-1p1-smd-plus-0p10-v1"
        ),
        nonpolar_profile="torch-smooth-lebedev2702-w0p3-sm8-ols-a-cds-float32-v1",
        derivative_route=_TORCH_FP32_DERIVATIVE_ROUTE,
        experimental_evidence_artifact_ids=(
            PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID,
        ),
    )


_SCALAR_ENTRIES = (
    replace(
        _pure_nonmd_scalar(EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1),
        experimental_execution=ExecutionStatus(
            energy=True,
            force=True,
            molecular_virial=True,
            hessian_vector_product=True,
            hessian=True,
        ),
        experimental_operation_policies=(
            (
                ExecutionCapability.HESSIAN_VECTOR_PRODUCT,
                "observed-components-only-experimental-v1",
            ),
            (
                ExecutionCapability.HESSIAN,
                "observed-components-only-experimental-v1",
            ),
        ),
        experimental_evidence_artifact_ids=(
            PURE_MACEPOLAR_POINT_L1_MNSOL505_DEVELOPMENT_EVIDENCE_ID,
        ),
    ),
    _pure_nonmd_scalar(EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CPU_V2),
    _pure_nonmd_scalar(EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CUDA_V2),
    _pure_torch_analytic_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3
    ),
    _pure_torch_analytic_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3
    ),
    _pure_torch_fp32_analytic_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4
    ),
    _pure_torch_fp32_analytic_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4
    ),
    _pure_torch_fp32_smooth_cds_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5
    ),
    _pure_torch_fp32_smooth_cds_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5
    ),
    _pure_torch_fp32_precise_sum_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6
    ),
    _pure_torch_fp32_precise_sum_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6
    ),
    _pure_torch_fp32_sm8ols_a_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CPU_V5
    ),
    _pure_torch_fp32_sm8ols_a_scalar(
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CUDA_V5
    ),
)

SCALAR_REGISTRY: Mapping[str, ScalarDefinition] = MappingProxyType(
    {entry.scalar_id: entry for entry in _SCALAR_ENTRIES}
)
if len(SCALAR_REGISTRY) != len(
    _SCALAR_ENTRIES
):  # pragma: no cover - import-time invariant
    raise RuntimeError("Duplicate Route-2 scalar IDs.")


def get_scalar_definition(scalar_id: str) -> ScalarDefinition:
    try:
        return SCALAR_REGISTRY[scalar_id]
    except KeyError as exc:
        raise KeyError(f"Unregistered Route-2 scalar: {scalar_id!r}.") from exc


def scalar_registry_manifest() -> dict[str, dict[str, object]]:
    """Return a detached JSON-serializable snapshot keyed by scalar ID."""

    return {scalar_id: entry.as_dict() for scalar_id, entry in SCALAR_REGISTRY.items()}


__all__ = [
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CPU_V2",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CUDA_V2",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CPU_V5",
    "EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CUDA_V5",
    "PURE_MACEPOLAR_TORCH_ANALYTIC_V3_CONTRACT_EVIDENCE_ID",
    "PURE_MACEPOLAR_TORCH_FP32_V4_ENGINEERING_EVIDENCE_ID",
    "PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID",
    "PURE_MACEPOLAR_TORCH_FP32_V6_ENGINEERING_EVIDENCE_ID",
    "PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID",
    "MACE_POLAR_REALSPACE_NODE_FP64_V2",
    "PURE_MACEPOLAR_TORCH_FP32_V5_SM8OLS_A_ENGINEERING_EVIDENCE_ID",
    "PURE_MACEPOLAR_POINT_L1_MNSOL505_DEVELOPMENT_EVIDENCE_ID",
    "SCALAR_REGISTRY",
    "ScalarDefinition",
    "get_scalar_definition",
    "scalar_registry_manifest",
]
