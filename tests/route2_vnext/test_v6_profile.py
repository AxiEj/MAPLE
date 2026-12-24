"""Named V6 verifies its numerical identity independently of default migration."""

from __future__ import annotations

import pytest

from maple.function.route2_smd_profiles import (
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V5_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V6_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5_PROFILE,
    PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6_PROFILE,
    PURE_TORCH_FP32_V4_WORKFLOW_POLICY,
    SUPPORTED_TORCH_SMD_PROFILES,
    pure_macepolar_allows_charged,
    pure_macepolar_expected_device,
    resolve_route2_smd_profile,
    route2_member_batch_allowed,
    route2_smd_profile_spec,
)
from maple.solvation.api.scalar_registry import (
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6,
    PURE_MACEPOLAR_TORCH_FP32_V6_ENGINEERING_EVIDENCE_ID,
    get_scalar_definition,
)
from maple.function.calculator.route2._mace_polar_torch_calculator import (
    _SP_COLLECTION_PROFILE_NAMES,
    _TORCH_PROFILE_NAMES,
)


_V6 = (
    (
        "cpu",
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V6_PROFILE,
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6,
    ),
    (
        "cuda",
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6_PROFILE,
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6,
    ),
)


def test_v6_profiles_are_explicit_registered_precise_sum_identities():
    for kind, profile, scalar_id in _V6:
        assert profile == f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v6"
        assert profile in SUPPORTED_TORCH_SMD_PROFILES
        assert profile in _TORCH_PROFILE_NAMES
        assert profile in _SP_COLLECTION_PROFILE_NAMES

        spec = route2_smd_profile_spec(profile)
        assert spec.scalar_contract_id == scalar_id
        assert spec.default_eligible is True
        assert spec.execution_route == "pure-torch-analytic-total-pes"
        assert spec.nonpolar_model == "torch-smooth-smd-cds"
        assert spec.workflow_policy_id == PURE_TORCH_FP32_V4_WORKFLOW_POLICY
        assert spec.electronic_energy_semantics == (
            "single-graph-macepolar-float32-kernels-float64-energy-ledger-"
            "mace-polar-realspace-node-fp64-v2-plus-frozen-source-ddpcm-l5-n194-"
            "plus-smooth-lebedev2702-w0p3-smd-cds-v6"
        )
        assert pure_macepolar_expected_device(spec) == kind
        assert pure_macepolar_allows_charged(spec)
        assert route2_member_batch_allowed(spec, "freq")

        scalar = get_scalar_definition(scalar_id)
        assert scalar.enabled is False
        assert scalar.admitted_capabilities.enabled_tiers == ()
        from maple.solvation import api

        explicit_id = api.PURE_MACEPOLAR_TORCH_FP32_V6_EXPLICIT_EVIDENCE_ID
        assert explicit_id == "route2-pure-macepolar-torch-fp32-v6-explicit-numerics-v1"
        assert PURE_MACEPOLAR_TORCH_FP32_V6_ENGINEERING_EVIDENCE_ID != explicit_id
        assert scalar.experimental_evidence_artifact_ids == (explicit_id,)
        assert "macepolar_zero_field_vacuum_energy_fp32_graph_fp64_ledger" in (
            scalar.included_components
        )
        assert "mace-polar-realspace-node-fp64-v2" in scalar.derivative_route
        assert "legacy_dareal_analytic_area" in scalar.excluded_components


def test_omitted_profile_selects_device_specific_v6_and_preserves_explicit_v5():
    for (kind, profile, _scalar), legacy in zip(
        _V6,
        (PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V5_PROFILE,
         PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5_PROFILE),
        strict=True,
    ):
        assert resolve_route2_smd_profile("torch", None, device=kind) == profile
        assert resolve_route2_smd_profile("torch", profile, device=kind) == profile
        assert resolve_route2_smd_profile("torch", legacy, device=kind) == legacy
        assert route2_smd_profile_spec(legacy).default_eligible is False
        assert route2_smd_profile_spec(legacy).scalar_contract_id != _scalar
    assert resolve_route2_smd_profile("torch", None, device="cuda:1") == (
        PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6_PROFILE
    )


@pytest.mark.parametrize("device", ["", "mps", "cuda:x", "cuda:-1"])
def test_omitted_torch_profile_rejects_invalid_device(device):
    with pytest.raises(ValueError, match="device=cpu, cuda, or cuda:N"):
        resolve_route2_smd_profile("torch", None, device=device)


@pytest.mark.parametrize("provider", ["pcmsolver", "pyddx", "unknown"])
def test_omitted_non_torch_profile_requires_explicit_identity(provider):
    with pytest.raises(ValueError, match="requires an explicit versioned profile"):
        resolve_route2_smd_profile(provider, None, device="cpu")


def test_set_calculator_reports_explicit_v6_precision_identity(monkeypatch, tmp_path):
    from maple.function.calculator.set_calculator import SetCalculator
    from ase import Atoms

    class FakePES:
        provider_id = "test-v6-pes"
        device = "cpu"
        scalar_contract_id = (
            EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6
        )

        @staticmethod
        def configuration_sha256():
            return "f" * 64

    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        info={"charge": 0, "mult": 1},
    )
    profile = PURE_MACEPOLAR_FROZEN_POINT_L1_DDPCM_SMD_TORCH_CPU_V6_PROFILE
    scalar_id = EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6
    assert scalar_id == FakePES.scalar_contract_id
    fake = FakePES()
    seen = {}

    def build(symbols, **kwargs):
        seen.update(kwargs)
        return fake

    monkeypatch.setattr(
        "maple.solvation.experimental.mace_polar_torch."
        "build_smd_mace_polar_torch_pes",
        build,
    )
    output = tmp_path / "v6.out"
    calculator = SetCalculator(
        device="cpu",
        model="macepolm",
        output=str(output),
        atoms=atoms,
        d4=False,
        implicit="smd",
        solvent="water",
        solvation_options={
            "method": "smd",
            "implicit": "water",
            "experimental": True,
            "provider": "torch",
            "profile": profile,
            "response": "frozen",
            "standard_state": "1m",
        },
    ).set_calculator()

    assert calculator.pes is fake
    assert seen["profile"] == profile
    text = output.read_text()
    assert "profile=" + profile in text
    assert "energy_accumulation=mace-polar-realspace-node-fp64-v2" in text
    assert "dtype=float64; real-space electrostatics=float64" in text
    assert "network/source/derivatives=float32" in text
    assert "labelled force differences on memory exhaustion" in text
    assert "CDS=torch-smooth-lebedev2702-w0.3-smd-cds-float32" in text
    assert "not physical or release certification" in text


def test_v6_precision_contract_is_exported_by_dependency_light_api():
    import maple.solvation.api as api

    assert api.MACE_POLAR_REALSPACE_NODE_FP64_V2 == "mace-polar-realspace-node-fp64-v2"
    assert (
        api.EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6
        == EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V6
    )
    assert (
        api.EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6
        == EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V6
    )
    assert api.PURE_MACEPOLAR_TORCH_FP32_V6_ENGINEERING_EVIDENCE_ID == (
        PURE_MACEPOLAR_TORCH_FP32_V6_ENGINEERING_EVIDENCE_ID
    )
