from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest

from maple.solvation.api import (
    ASE_PUBLIC_UNITS,
    PROFILE_REGISTRY,
    SCALAR_REGISTRY,
    STATE_REGISTRY,
    CapabilityStatus,
    EnergyComponent,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CPU_V2,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CUDA_V2,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CPU_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CUDA_V5,
    ExecutionCapability,
    ExecutionStatus,
    ForceComponent,
    PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID,
    PURE_MACEPOLAR_POINT_L1_MNSOL505_DEVELOPMENT_EVIDENCE_ID,
    ProvenanceBundle,
    ProvenanceRecord,
    Route2Result,
    RuntimeProvenance,
    profile_registry_manifest,
    scalar_registry_manifest,
)

INITIAL_SCALAR_IDS = {
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CPU_V2,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_NONMD_CUDA_V2,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CPU_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CUDA_V5,
}


def _provenance() -> ProvenanceBundle:
    return ProvenanceBundle(
        model=ProvenanceRecord("model-v1", "model", "1", "1" * 64),
        continuum=ProvenanceRecord("cpcm-v1", "continuum", "1", "2" * 64),
        cavity=ProvenanceRecord("fixed-v1", "cavity", "1", "3" * 64),
        runtime=RuntimeProvenance("3.11", "test", (("maple", "0.1.4"),)),
    )


def _result(**changes) -> Route2Result:
    values: dict[str, Any] = dict(
        atom_count=2,
        profile_id=EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1,
        energy_components=(
            EnergyComponent("macepolar_zero_field_vacuum_energy", 1.0),
            EnergyComponent("ddx_ddpcm_point_l1_half_coupling_electrostatic", 0.25),
            EnergyComponent("pyscf_smd_cds", 0.25),
        ),
        provenance=_provenance(),
        primal_residual=1.0e-12,
        adjoint_residual=2.0e-12,
        root_identity="cold-root-1",
        root_sha256="a" * 64,
        fail_closed=True,
    )
    values.update(changes)
    return Route2Result(**values)


def test_capabilities_default_false_and_variational_disabled():
    status = CapabilityStatus()
    assert status.enabled_tiers == ()
    assert status.variational_functional is False
    with pytest.raises(ValueError, match="requires energy"):
        CapabilityStatus(variational_functional=True)


def test_experimental_execution_is_distinct_and_prerequisite_checked():
    status = ExecutionStatus(
        energy=True,
        force=True,
        molecular_virial=True,
        hessian_vector_product=True,
        hessian=True,
    )
    assert status.available_operations == (
        ExecutionCapability.ENERGY,
        ExecutionCapability.FORCE,
        ExecutionCapability.MOLECULAR_VIRIAL,
        ExecutionCapability.HESSIAN_VECTOR_PRODUCT,
        ExecutionCapability.HESSIAN,
    )
    assert status.supports(ExecutionCapability.PERIODIC_STRESS) is False
    with pytest.raises(ValueError, match="Force execution requires energy"):
        ExecutionStatus(force=True)
    with pytest.raises(ValueError, match="Molecular-virial.*requires force"):
        ExecutionStatus(energy=True, molecular_virial=True)
    with pytest.raises(ValueError, match="HVP execution requires force"):
        ExecutionStatus(energy=True, hessian_vector_product=True)
    with pytest.raises(ValueError, match="Hessian execution requires HVP"):
        ExecutionStatus(energy=True, force=True, hessian=True)


def test_authoritative_profile_registry_is_immutable_and_narrowly_admitted():
    assert set(PROFILE_REGISTRY) == {EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1}
    with pytest.raises(TypeError):
        PROFILE_REGISTRY["new"] = next(iter(PROFILE_REGISTRY.values()))
    pure_point = PROFILE_REGISTRY[EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1]
    assert pure_point.profile_id == EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1
    assert pure_point.scalar_id in SCALAR_REGISTRY
    assert pure_point.state_equation_id == SCALAR_REGISTRY[pure_point.scalar_id].state_equation_id
    assert pure_point.evidence_artifact_ids == ()
    assert pure_point.experimental_execution == ExecutionStatus(
        energy=True,
        force=True,
        molecular_virial=True,
        hessian_vector_product=True,
        hessian=True,
    )
    assert pure_point.experimental_evidence_artifact_ids == (
        PURE_MACEPOLAR_POINT_L1_MNSOL505_DEVELOPMENT_EVIDENCE_ID,
    )
    assert pure_point.experimental_operation_policies == (
        (
            ExecutionCapability.HESSIAN_VECTOR_PRODUCT,
            "observed-components-only-experimental-v1",
        ),
        (
            ExecutionCapability.HESSIAN,
            "observed-components-only-experimental-v1",
        ),
    )
    assert pure_point.scalar_id == EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1
    assert (
        pure_point.state_equation_id == PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID
    )
    assert pure_point.continuum_profile == "ddx-ddpcm-macepolar-point-l1-embedding-v1"
    assert pure_point.nonpolar_profile == "pyscf-2.13.1-smd-cds-legacy-v1"
    assert pure_point.continuum_configuration_contract_id.endswith(
        "smd-solvent-radii-ddpcm-l15-lebedev1202-tol1e-12-nproc1-" "pyscf-smd-cds.v1"
    )
    assert pure_point.enabled is False
    assert pure_point.capabilities.enabled_tiers == ()
    assert pure_point.experimental_execution.periodic_stress is False
    assert pure_point.experimental_execution.hessian is True
    pure_profile_manifest = profile_registry_manifest()[pure_point.profile_id]
    assert pure_profile_manifest["experimental_enabled"] is True
    assert pure_profile_manifest["experimental_operation_policies"] == {
        "hessian_vector_product": "observed-components-only-experimental-v1",
        "hessian": "observed-components-only-experimental-v1",
    }
    assert pure_profile_manifest["capabilities"] == {
        "E": False,
        "F": False,
        "H": False,
        "V": False,
        "M": False,
    }
    pure_profile_manifest["enabled"] = True
    assert not pure_point.enabled


def test_runtime_scalar_bindings_resolve_to_live_factories():
    from importlib import import_module
    from maple.function.route2_smd_profiles import (
        SUPPORTED_ROUTE2_SMD_PROFILES,
        route2_smd_profile_spec,
    )

    bound = {
        profile.scalar_contract_id
        for name in SUPPORTED_ROUTE2_SMD_PROFILES
        if (profile := route2_smd_profile_spec(name)).execution_route != "legacy-additive-correction"
    }
    assert bound == set(SCALAR_REGISTRY)
    for scalar in SCALAR_REGISTRY.values():
        module, name = scalar.implementation_entry_point.split(":")
        assert callable(getattr(import_module(module), name))


def test_admission_records_cannot_bypass_enablement_or_evidence():
    base = PROFILE_REGISTRY[EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1]
    with pytest.raises(ValueError, match="must be enabled"):
        replace(base, capabilities=CapabilityStatus(energy=True))
    with pytest.raises(ValueError, match="requires evidence"):
        replace(base, enabled=True, capabilities=CapabilityStatus(energy=True))
    with pytest.raises(ValueError, match="must admit scalar energy"):
        replace(base, enabled=True)
    with pytest.raises(ValueError, match="without an admitted capability"):
        replace(base, evidence_artifact_ids=("fake-evidence",))
    scalar = SCALAR_REGISTRY[base.scalar_id]
    with pytest.raises(ValueError, match="requires evidence"):
        replace(
            scalar, enabled=True, admitted_capabilities=CapabilityStatus(energy=True)
        )
    # Start with no experimental operations when testing incomplete declarations.
    empty = dict(
        experimental_execution=ExecutionStatus(),
        experimental_operation_policies=(),
        experimental_evidence_artifact_ids=(),
    )
    base = replace(base, **empty)
    scalar = replace(scalar, **empty)
    with pytest.raises(ValueError, match="execution surface requires evidence"):
        replace(base, experimental_execution=ExecutionStatus(energy=True))
    with pytest.raises(ValueError, match="without an execution surface"):
        replace(base, experimental_evidence_artifact_ids=("fake-evidence",))
    with pytest.raises(ValueError, match="execution surface requires evidence"):
        replace(scalar, experimental_execution=ExecutionStatus(energy=True))
    with pytest.raises(ValueError, match="unavailable operation"):
        replace(
            base,
            experimental_operation_policies=(
                (ExecutionCapability.HESSIAN, "test-policy"),
            ),
        )


def test_contracts_and_nested_values_are_immutable():
    result = _result()
    with pytest.raises(FrozenInstanceError):
        result.energy_components = ()
    mutable_metadata = {"dtype": "float64"}
    record = ProvenanceRecord("m", "model", "1", "a" * 64, mutable_metadata)
    mutable_metadata["dtype"] = "float32"
    assert record.metadata == (("dtype", "float64"),)


def test_result_derives_identity_capabilities_and_totals_from_registry_leaves():
    result = _result()
    profile = PROFILE_REGISTRY[EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_PROFILE_V1]
    assert result.scalar_id == profile.scalar_id
    assert result.state_equation_id == profile.state_equation_id
    assert result.capabilities is profile.capabilities
    assert result.total_energy_eV == 1.5
    assert result.total_forces_eV_per_A is None


@pytest.mark.parametrize(
    "forbidden",
    (
        {"scalar_id": "forged"},
        {"state_equation_id": "forged"},
        {"capabilities": CapabilityStatus(energy=True)},
        {"total_energy_eV": 999.0},
        {"total_forces_eV_per_A": ((0.0, 0.0, 0.0),) * 2},
        {"closure_tolerance": 1.0},
    ),
)
def test_result_rejects_caller_supplied_identity_capability_total_or_tolerance(
    forbidden,
):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _result(**forbidden)


def test_disabled_profile_allows_only_fail_closed_energy_evidence_and_no_force():
    with pytest.raises(ValueError, match="fail-closed internal evidence"):
        _result(fail_closed=False)
    with pytest.raises(ValueError, match="conservative-force admission"):
        _result(
            force_components=(
                ForceComponent("vacuum", ((1.0, 0.0, -1.0), (0.0, 2.0, 0.0))),
            )
        )
    with pytest.raises(ValueError, match="admitted public domain"):
        _result(admitted_domain=(("dtype", "float64"),))


def test_result_rejects_unknown_profile_and_evidence_mismatch():
    with pytest.raises(KeyError, match="Unregistered Route-2 profile"):
        _result(profile_id="forged-profile")
    # Old E/F evidence must not authorize a result for a removed implementation.
    with pytest.raises(KeyError, match="Unregistered Route-2 profile"):
        _result(
            profile_id="route2-profile-experimental-macemdppoint-macepolarinduced-"
            "smoothharmonicgalerkin-electrostatic-v1",
            fail_closed=False,
        )
    with pytest.raises(ValueError, match="exactly match"):
        _result(evidence_artifact_ids=("forged-admission",))


def test_result_validates_shape_finiteness_and_provenance():
    with pytest.raises(ValueError, match="finite"):
        _result(energy_components=(EnergyComponent("bad", float("nan")),))
    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        ProvenanceRecord("m", "model", "1", "not-a-digest")
    with pytest.raises(ValueError, match="kind='model'"):
        ProvenanceBundle(
            model=ProvenanceRecord("m", "other", "1", "1" * 64),
            continuum=ProvenanceRecord("c", "continuum", "1", "2" * 64),
            cavity=ProvenanceRecord("s", "cavity", "1", "3" * 64),
            runtime=RuntimeProvenance("3.11", "test"),
        )


def test_scalar_registry_has_unique_complete_state_bound_entries():
    assert set(SCALAR_REGISTRY) == INITIAL_SCALAR_IDS
    assert len(SCALAR_REGISTRY) == len(
        {entry.scalar_id for entry in SCALAR_REGISTRY.values()}
    )
    for scalar_id, entry in SCALAR_REGISTRY.items():
        assert scalar_id == entry.scalar_id
        assert entry.exact_formula
        assert entry.state_equation_id in STATE_REGISTRY
        if scalar_id == EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1:
            assert entry.enabled is False
            assert entry.admitted_capabilities.enabled_tiers == ()
            assert entry.evidence_artifact_ids == ()
            assert entry.experimental_execution.hessian is True
            assert entry.experimental_execution.periodic_stress is False
            assert entry.experimental_evidence_artifact_ids == (
                PURE_MACEPOLAR_POINT_L1_MNSOL505_DEVELOPMENT_EVIDENCE_ID,
            )
            assert dict(entry.experimental_operation_policies) == {
                ExecutionCapability.HESSIAN_VECTOR_PRODUCT: (
                    "observed-components-only-experimental-v1"
                ),
                ExecutionCapability.HESSIAN: (
                    "observed-components-only-experimental-v1"
                ),
            }
        elif scalar_id in {
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V3,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V3,
        }:
            assert entry.enabled is False
            assert entry.admitted_capabilities.enabled_tiers == ()
            assert entry.evidence_artifact_ids == ()
            assert entry.experimental_evidence_artifact_ids == (
                "route2-pure-macepolar-torch-analytic-v3-contract-tests",
            )
            assert entry.experimental_execution.energy is True
            assert entry.experimental_execution.force is True
            assert entry.experimental_execution.hessian is True
            assert entry.experimental_execution.hessian_vector_product is True
            assert entry.experimental_execution.periodic_stress is False
            assert "torch" in entry.implementation_entry_point
        elif scalar_id in {
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V4,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V4,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6,
        }:
            version = scalar_id.rsplit("-", 1)[1]
            assert entry.enabled is False
            assert entry.admitted_capabilities.enabled_tiers == ()
            assert entry.evidence_artifact_ids == ()
            expected_evidence = {
                "v4": "route2-pure-macepolar-torch-fp32-v4-engineering-tests",
                "v5": "route2-pure-macepolar-torch-fp32-v5-engineering-tests",
                "v6": "route2-pure-macepolar-torch-fp32-v6-explicit-numerics-v1",
            }
            assert entry.experimental_evidence_artifact_ids == (expected_evidence[version],)
            if version in {"v5", "v6"}:
                assert "smooth" in entry.nonpolar_profile
                assert "legacy_dareal_analytic_area" in entry.excluded_components
            assert entry.experimental_execution.energy is True
            assert entry.experimental_execution.force is True
            assert entry.experimental_execution.hessian is True
            assert entry.experimental_execution.hessian_vector_product is True
            assert entry.experimental_execution.periodic_stress is False
            if version == "v6":
                assert entry.derivative_route.startswith("FP64 total-energy autograd through FP32")
                assert "mace-polar-realspace-node-fp64-v2" in entry.derivative_route
            else:
                assert entry.derivative_route.startswith("torch.float32 autograd")
        elif scalar_id in {
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CPU_V5,
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SM8OLS_A_TORCH_CUDA_V5,
        }:
            # Opt-in exploratory Branch-A SM8-CDS candidate: no admission.
            assert entry.enabled is False
            assert entry.admitted_capabilities.enabled_tiers == ()
            assert entry.evidence_artifact_ids == ()
            assert entry.experimental_evidence_artifact_ids == (
                "route2-pure-macepolar-torch-fp32-v5-sm8ols-a-engineering-tests",
            )
            assert "sm8-ols-a" in entry.nonpolar_profile
            assert "published_smd_cds_parameters" in entry.excluded_components
            assert entry.derivative_route.startswith("torch.float32 autograd")
        else:
            assert entry.enabled is False
            assert entry.admitted_capabilities.enabled_tiers == ()
            assert entry.evidence_artifact_ids == ()
            assert entry.experimental_execution.available_operations == ()
            assert entry.experimental_evidence_artifact_ids == ()
        assert not (set(entry.included_components) & set(entry.excluded_components))
    assert set(STATE_REGISTRY) == {PURE_MACEPOLAR_FROZEN_SOURCE_STATE_EQUATION_ID}
    assert not any(state.enabled for state in STATE_REGISTRY.values())
    manifest = scalar_registry_manifest()
    assert set(manifest) == INITIAL_SCALAR_IDS
    assert not any(entry["admitted_capabilities"]["V"] for entry in manifest.values())
    pure_manifest = manifest[EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_V1]
    assert pure_manifest["experimental_enabled"] is True
    assert pure_manifest["experimental_execution"] == {
        "energy": True,
        "force": True,
        "molecular_virial": True,
        "hessian_vector_product": True,
        "hessian": True,
        "periodic_stress": False,
    }
    assert pure_manifest["experimental_operation_policies"] == {
        "hessian_vector_product": "observed-components-only-experimental-v1",
        "hessian": "observed-components-only-experimental-v1",
    }
    assert pure_manifest["admitted_capabilities"] == {
        "E": False,
        "F": False,
        "H": False,
        "V": False,
        "M": False,
    }


def test_public_ase_units_are_declared_without_touching_legacy_calculators():
    assert ASE_PUBLIC_UNITS.energy == "eV"
    assert ASE_PUBLIC_UNITS.forces == "eV/A"
    assert ASE_PUBLIC_UNITS.hessian == "eV/A^2"
