"""V5 execution policies, guarded stability estimate and profile registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from maple.function.calculator.extra_correction.implicit.smd_cds import (
    smd_coulomb_radii,
)
from maple.function.route2_smd_profiles import (
    PURE_TORCH_FP32_V4_WORKFLOW_POLICY,
    pure_macepolar_allows_charged,
    resolve_route2_smd_profile,
    route2_smd_profile_spec,
)
from maple.function.route2_solvents import route2_solvent_spec
from maple.solvation.api.scalar_registry import (
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
    EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5,
    PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
    get_scalar_definition,
)
from maple.solvation.continuum.torch_ddpcm import (
    TorchDDPCM,
    _dense_resource_estimate,
)
from maple.solvation.coupling.exact_gto import (
    mace_polar_learned_source_embedding_matrix,
)
from maple.solvation.coupling.operator import file_sha256_stat_cached
from maple.solvation.derivatives.analytic import AnalyticForceEvaluation

V5_POLICIES = {
    "operator_assembly": "batched-fp32",
    "stability_check": "guarded-lu-power-estimate",
    "memory_policy": "recompute-pair-chunks",
    "topology_ambiguity": "warn",
}
# Acetamide-like heavy-atom frame with hydrogens (Angstrom).
SYMBOLS = ("C", "C", "O", "N", "H", "H", "H", "H", "H")
POSITIONS = np.array(
    [
        [-1.335, -0.191, 0.000], [0.165, 0.035, 0.000], [0.668, 1.155, 0.000],
        [0.907, -1.089, 0.000], [-1.582, -1.256, 0.000], [-1.766, 0.278, 0.884],
        [-1.766, 0.278, -0.884], [1.910, -1.012, 0.000], [0.470, -1.996, 0.000],
    ]
)


def _continuum(**policies) -> TorchDDPCM:
    water = route2_solvent_spec("water")
    return TorchDDPCM(
        SYMBOLS,
        smd_coulomb_radii(SYMBOLS, solvent="water"),
        dielectric=water.descriptors.dielectric,
        dtype=torch.float32,
        device="cpu",
        **policies,
    )


def _energy_gradient_hvp(continuum: TorchDDPCM):
    embedding = torch.tensor(
        mace_polar_learned_source_embedding_matrix(), dtype=torch.float32
    )
    charges = torch.tensor(
        [-0.3, 0.6, -0.5, -0.7, 0.1, 0.1, 0.1, 0.3, 0.3], dtype=torch.float32
    )
    positions = torch.tensor(POSITIONS, dtype=torch.float32, requires_grad=True)
    dipoles = 0.02 * torch.tanh(positions - positions.mean(dim=0))
    source = torch.cat((charges[:, None], dipoles), dim=1) @ embedding.T
    energy = continuum._state_torch(positions, source).energy
    gradient = torch.autograd.grad(energy, positions, create_graph=True)[0]
    direction = torch.linspace(-1.0, 1.0, gradient.numel()).reshape(gradient.shape)
    hvp = torch.autograd.grad((gradient * direction).sum(), positions)[0]
    return energy.detach(), gradient.detach(), hvp


def test_default_policies_leave_the_historical_numerical_policy_unchanged() -> None:
    default = _continuum()
    assert default.execution_policies == {
        "operator_assembly": "device-default",
        "stability_check": "full-spectrum-svd",
        "memory_policy": "retain",
        "topology_ambiguity": "reject",
    }
    policy = dict(default.numerical_policy)
    assert "operator_assembly" not in policy
    assert "reverse_memory_policy" not in policy
    assert "fp32_branch_ambiguity" not in policy
    assert policy["condition_estimator"] == (
        "torch.linalg.svdvals-on-requested-device-detached"
    )
    fast = _continuum(**V5_POLICIES)
    assert fast.execution_policies == V5_POLICIES
    assert fast.configuration_sha256() != default.configuration_sha256()
    assert dict(fast.numerical_policy)["operator_assembly"] == "batched-fp32"


def test_invalid_policy_combinations_fail_closed() -> None:
    with pytest.raises(ValueError, match="operator_assembly"):
        _continuum(operator_assembly="unknown")
    with pytest.raises(ValueError, match="requires operator_assembly"):
        _continuum(memory_policy="recompute-pair-chunks")
    water = route2_solvent_spec("water")
    with pytest.raises(ValueError, match="require torch.float32"):
        TorchDDPCM(
            SYMBOLS,
            smd_coulomb_radii(SYMBOLS, solvent="water"),
            dielectric=water.descriptors.dielectric,
            dtype=torch.float64,
            stability_check="guarded-lu-power-estimate",
        )


def test_batched_assembly_matches_reference_and_recompute_is_bitwise() -> None:
    reference = _energy_gradient_hvp(_continuum())
    batched = _energy_gradient_hvp(
        _continuum(operator_assembly="batched-fp32", stability_check="guarded-lu-power-estimate")
    )
    recomputed = _energy_gradient_hvp(_continuum(**V5_POLICIES))
    for ref, new in zip(reference, batched):
        scale = max(1.0, float(ref.abs().max()))
        assert float((new - ref).abs().max()) <= 1e-5 * scale
    for retained, replayed in zip(batched, recomputed):
        assert torch.equal(retained, replayed)


def test_guarded_estimate_is_used_only_far_from_the_thresholds() -> None:
    torch.manual_seed(3)
    well = torch.eye(64) * 4.0 + 0.05 * torch.randn(64, 64)
    estimated, failures = TorchDDPCM._assess_matrix_stability_estimated("well", well)
    exact, _ = TorchDDPCM._assess_matrix_stability("well", well)
    assert failures == ()
    assert estimated.assessment == "guarded-lu-power-estimate-v2"
    assert estimated.numerical_rank == 64
    # One-sided: the estimate can only be optimistic, and stays close here.
    assert exact.reciprocal_condition <= estimated.reciprocal_condition
    assert estimated.reciprocal_condition <= 1.3 * exact.reciprocal_condition

    u, _, vt = torch.linalg.svd(torch.randn(64, 64))
    near = u @ torch.diag(torch.logspace(0, -3.3, 64)) @ vt  # rcond 5e-4
    decided, near_failures = TorchDDPCM._assess_matrix_stability_estimated("near", near)
    assert decided.assessment == "full-spectrum-svd"
    assert near_failures == TorchDDPCM._assess_matrix_stability("near", near)[1]

    singular = well.clone()
    singular[:, 0] = singular[:, 1]
    decided, singular_failures = TorchDDPCM._assess_matrix_stability_estimated(
        "singular", singular
    )
    assert decided.assessment == "full-spectrum-svd"
    assert singular_failures == ("singular_rank_or_condition",)


def test_estimated_diagnostics_are_reported_for_the_fast_policy() -> None:
    continuum = _continuum(**V5_POLICIES)
    embedding = torch.tensor(
        mace_polar_learned_source_embedding_matrix(), dtype=torch.float32
    )
    charges = torch.tensor([-0.3, 0.6, -0.5, -0.7, 0.1, 0.1, 0.1, 0.3, 0.3])
    source = torch.cat((charges[:, None], torch.zeros(9, 3)), dim=1) @ embedding.T
    diagnostics = continuum.diagnostics(
        torch.tensor(POSITIONS, dtype=torch.float32), source
    )
    receipt = diagnostics["execution_receipt"]
    assert receipt["operator_assembly"] == "bounded-pair-batched-fp32-v1"
    assert receipt["stability_assessments"] == {
        "L": "guarded-lu-power-estimate-v2",
        "R_epsilon": "guarded-lu-power-estimate-v2",
    }
    assert receipt["reverse_memory_policy"] == "recompute-pair-chunks"
    assert diagnostics["assessment_gate_pass"] is True


def test_recompute_policy_raises_the_dense_atom_cap() -> None:
    def cap(memory_policy: str) -> int:
        return max(
            n
            for n in range(1, 300)
            if _dense_resource_estimate(
                n, 5, 194, 1_000_000_000, 1, 4, memory_policy=memory_policy
            ).within_limit
        )

    assert cap("retain") == 48
    assert cap("recompute-pair-chunks") >= 80
    # Second order keeps the retained-graph envelope (create_graph replays).
    retain = _dense_resource_estimate(60, 5, 194, 1, 1, 4)
    recompute = _dense_resource_estimate(
        60, 5, 194, 1, 2, 4, memory_policy="recompute-pair-chunks"
    )
    assert recompute.second_order_peak_bytes == 2 * retain.first_order_peak_bytes


@pytest.mark.parametrize("device, kind", [("cpu", "cpu"), ("cuda:0", "cuda")])
def test_explicit_v5_keeps_its_smooth_pure_torch_profile(device, kind) -> None:
    legacy = f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v5"
    name = resolve_route2_smd_profile("torch", legacy, device=device)
    assert name == f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v5"
    spec = route2_smd_profile_spec(name)
    assert spec.nonpolar_model == "torch-smooth-smd-cds"
    assert spec.workflow_policy_id == PURE_TORCH_FP32_V4_WORKFLOW_POLICY
    assert pure_macepolar_allows_charged(spec)
    v4 = route2_smd_profile_spec(
        f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v4"
    )
    assert v4.nonpolar_model == "torch-legacy-smd-cds"


@pytest.mark.parametrize(
    "scalar_id",
    [
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
        EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CUDA_V5,
    ],
)
def test_v5_scalar_is_registered_without_admission(scalar_id) -> None:
    entry = get_scalar_definition(scalar_id)
    assert entry.enabled is False
    assert entry.admitted_capabilities.enabled_tiers == ()
    assert entry.experimental_evidence_artifact_ids == (
        PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
    )
    assert "legacy_dareal_analytic_area" in entry.excluded_components


def _force_record(**overrides) -> AnalyticForceEvaluation:
    values = dict(
        energy_eV=-1.0,
        forces_eV_per_A=np.zeros((3, 3)),
        component_energies_eV={"vacuum": -1.0},
        geometry_sha256="a" * 64,
        model_input_sha256="b" * 64,
        configuration_sha256="c" * 64,
        scalar_contract_id=EXPERIMENTAL_PURE_MACEPOLAR_POINT_L1_DDPCM_SMD_TORCH_CPU_V5,
        device="cpu",
        provider_id="maple.pure-macepolar-frozen-ddpcm-smooth-cds.torch-v5",
        profile_id="pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v5",
        verification_evidence_id=PURE_MACEPOLAR_TORCH_FP32_V5_ENGINEERING_EVIDENCE_ID,
        computation_dtype="float32",
    )
    values.update(overrides)
    return AnalyticForceEvaluation(**values)


def test_v5_analytic_records_bind_float32_and_their_own_evidence() -> None:
    assert _force_record().computation_dtype == "float32"
    with pytest.raises(ValueError, match="verification evidence"):
        _force_record(
            verification_evidence_id="route2-pure-macepolar-torch-fp32-v4-engineering-tests"
        )
    with pytest.raises(ValueError, match="float32"):
        _force_record(computation_dtype="float64")


def test_stat_cached_file_digest_follows_rewrites(tmp_path: Path) -> None:
    import hashlib
    import os

    target = tmp_path / "module.py"
    target.write_bytes(b"value = 1\n")
    first = file_sha256_stat_cached(target)
    assert first == hashlib.sha256(b"value = 1\n").hexdigest()
    assert file_sha256_stat_cached(target) == first
    target.write_bytes(b"value = 22\n")  # size changes
    assert file_sha256_stat_cached(target) == hashlib.sha256(b"value = 22\n").hexdigest()
    stat = target.stat()
    target.write_bytes(b"value = 33\n")  # same size; only mtime distinguishes it
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    assert file_sha256_stat_cached(target) == hashlib.sha256(b"value = 33\n").hexdigest()


def test_v5_hessian_budget_uses_the_audited_1000_eps_factor() -> None:
    from maple.solvation.experimental import mace_polar_torch as pes_module
    from maple.solvation.numerical_precision import hessian_antisymmetry_tolerance

    hessian = torch.eye(6, dtype=torch.float32) * 76.0
    eps = torch.finfo(torch.float32).eps
    assert hessian_antisymmetry_tolerance(hessian) == pytest.approx(100 * eps * 76.0)
    assert hessian_antisymmetry_tolerance(hessian, safety_factor=1000.0) == (
        pytest.approx(1000 * eps * 76.0)
    )
    assert hessian_antisymmetry_tolerance(
        hessian.double(), safety_factor=1000.0
    ) == 1.0e-4
    with pytest.raises(ValueError, match="at least 100"):
        hessian_antisymmetry_tolerance(hessian, safety_factor=10.0)
    assert pes_module._HESSIAN_SAFETY_FACTORS == {
        "v3": 100.0,
        "v4": 100.0,
        "v5": 1000.0,
        "v6": 1000.0,
        # Opt-in Branch-A SM8-CDS scalar: same v5 FP32 execution and gate.
        "v5-sm8ols-a": 1000.0,
    }


def test_hessian_policy_enters_the_fingerprint_only_for_v5(monkeypatch) -> None:
    from maple.solvation.experimental import mace_polar_torch as pes_module

    payloads: list[dict] = []
    monkeypatch.setattr(pes_module, "_sha", lambda value: payloads.append(value) or "x")
    common = dict(
        provider_id="p",
        scalar_contract_id="s",
        profile_id="q",
        symbols=("O", "H", "H"),
        solvent="water",
        device="cpu",
        fp32=True,
        component_hashes=("a" * 64, "b" * 64, "c" * 64),
        testing=False,
    )
    pes_module.mace_polar_torch_configuration_fingerprint(**common)
    pes_module.mace_polar_torch_configuration_fingerprint(
        **common, hessian_safety_factor=1000.0
    )
    assert payloads[0]["hessian_antisymmetry_policy"] == "max(1e-4,100eps*maxabsH)"
    assert payloads[1]["hessian_antisymmetry_policy"] == "max(1e-4,1000eps*maxabsH)"


def _polyethylene(carbons: int):
    from ase import Atoms

    symbols, positions = [], []
    for index in range(carbons):
        x, y = 1.27 * index, 0.84 * (index % 2)
        symbols.append("C")
        positions.append((x, y, 0.0))
        for z in (1.02, -1.02):
            symbols.append("H")
            positions.append((x, y, z))
    symbols += ["H", "H"]
    positions += [(-1.02, 0.0, 0.0), (1.27 * (carbons - 1) + 1.02, 0.84 * ((carbons - 1) % 2), 0.0)]
    atoms = Atoms(symbols, positions=positions)
    atoms.info.update(charge=0, mult=1)
    return atoms


def test_v5_has_no_molecular_mass_upper_bound() -> None:
    from maple.function.calculator.extra_correction.implicit.route2_domain import (
        validate_route2_domain,
    )
    from maple.function.route2_smd_profiles import route2_max_molecular_mass_da

    large = _polyethylene(40)  # C40H82, about 563 Da
    assert float(large.get_masses().sum()) > 500.0
    with pytest.raises(ValueError, match="from 16 to 500 Da"):
        validate_route2_domain(large, allow_charged=True)
    validate_route2_domain(large, allow_charged=True, max_molecular_mass_da=None)
    for kind in ("cpu", "cuda"):
        assert route2_max_molecular_mass_da(
            f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v5"
        ) is None
        assert route2_max_molecular_mass_da(
            f"pure-macepolar-frozen-point-l1-ddpcm-smd-torch-{kind}-v4"
        ) == 500.0
    with pytest.raises(ValueError, match="at least 16 Da"):
        small = _polyethylene(1)[:1]
        small.info.update(charge=0, mult=1)
        validate_route2_domain(small, max_molecular_mass_da=None)


def test_vectorized_connectivity_counts_components() -> None:
    from ase import Atoms
    from ase.data import covalent_radii

    from maple.function.calculator.extra_correction.implicit.route2_domain import (
        CONNECTEDNESS_BOND_SCALE,
        _covalent_component_count,
    )

    def historical(atoms) -> int:  # the pre-2026-12-02 pair loop
        positions = atoms.get_positions()
        neighbours = [[] for _ in range(len(atoms))]
        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                limit = CONNECTEDNESS_BOND_SCALE * (
                    covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]]
                )
                if np.linalg.norm(positions[i] - positions[j]) <= limit:
                    neighbours[i].append(j)
                    neighbours[j].append(i)
        seen, count = set(), 0
        for start in range(len(atoms)):
            if start not in seen:
                count += 1
                seen.add(start)
                stack = [start]
                while stack:
                    for k in neighbours[stack.pop()]:
                        if k not in seen:
                            seen.add(k)
                            stack.append(k)
        return count

    chain = _polyethylene(12)
    assert _covalent_component_count(chain) == 1
    second = chain.copy()
    second.translate((0.0, 25.0, 0.0))
    assert _covalent_component_count(chain + second) == 2
    assert _covalent_component_count(Atoms("C", positions=[[0, 0, 0]])) == 1
    rng = np.random.default_rng(5)
    for size in (2, 7, 30, 90):
        cloud = Atoms(
            rng.choice(["H", "C", "N", "O", "S", "Cl"], size=size),
            positions=rng.uniform(0.0, 1.6 * size ** (1 / 3), size=(size, 3)),
        )
        assert _covalent_component_count(cloud) == historical(cloud)
    # A pair just inside and just outside the bond threshold.
    limit = CONNECTEDNESS_BOND_SCALE * 2.0 * covalent_radii[6]
    for gap, expected in ((limit * (1 - 1e-12), 1), (limit * (1 + 1e-12), 2)):
        pair = Atoms("CC", positions=[[0.0, 0.0, 0.0], [gap, 0.0, 0.0]])
        assert _covalent_component_count(pair) == expected == historical(pair)


@pytest.mark.parametrize("bound", [500.0, None])
@pytest.mark.parametrize("mass", [float("nan"), float("inf")])
def test_non_finite_molecular_mass_is_rejected_for_every_bound(bound, mass) -> None:
    from maple.function.calculator.extra_correction.implicit.route2_domain import (
        validate_route2_domain,
    )

    atoms = _polyethylene(3)
    masses = atoms.get_masses()
    masses[0] = mass
    atoms.set_masses(masses)
    with pytest.raises(ValueError, match="Route 2 requires molecules"):
        validate_route2_domain(atoms, max_molecular_mass_da=bound)


def test_v5_dense_limit_is_the_device_not_a_fixed_cap(monkeypatch) -> None:
    from maple.solvation.experimental import mace_polar_torch as pes_module

    symbols = tuple(_polyethylene(40).get_chemical_symbols())  # 122 atoms
    # v4 keeps the historical 1 GB first-order cap at construction.
    with pytest.raises(MemoryError, match="dense preflight"):
        pes_module.build_registered_torch_components(
            symbols, solvent="water", device="cpu", version="v4"
        )
    continuum, _ = pes_module.build_registered_torch_components(
        symbols, solvent="water", device="cpu", version="v5"
    )
    assert continuum._max_dense_bytes == pes_module._V5_MAX_DENSE_BYTES
    first = continuum.estimate_resources(derivative_order=1)
    reserve = pes_module._MODEL_RUNTIME_RESERVE_BYTES + 4 * 1024**2 * len(symbols)
    need = first.conservative_peak_bytes + reserve
    assert first.conservative_peak_bytes > 1_000_000_000  # beyond the old cap
    monkeypatch.setattr(pes_module, "_available_host_memory_bytes", lambda: need - 1)
    with pytest.raises(MemoryError, match="first-order preflight .* including runtime"):
        pes_module._resource_preflight(
            continuum, "cpu", derivative_order=1,
            limit_bytes=pes_module._V5_MAX_DENSE_BYTES,
        )
    monkeypatch.setattr(pes_module, "_available_host_memory_bytes", lambda: need)
    record = pes_module._resource_preflight(
        continuum, "cpu", derivative_order=1,
        limit_bytes=pes_module._V5_MAX_DENSE_BYTES,
    )
    assert record["policy"] == "torch-v5-device-memory-envelope-v1"
    assert record["estimated_total_bytes"] == need
    assert pes_module._SECOND_ORDER_LIMIT_BYTES == {
        "v3": 4_000_000_000,
        "v4": 4_000_000_000,
        "v5": pes_module._V5_MAX_DENSE_BYTES,
        "v6": pes_module._V5_MAX_DENSE_BYTES,
        "v5-sm8ols-a": pes_module._V5_MAX_DENSE_BYTES,
    }


def test_second_order_limit_enters_the_fingerprint_only_for_v5(monkeypatch) -> None:
    from maple.solvation.experimental import mace_polar_torch as pes_module

    payloads: list[dict] = []
    monkeypatch.setattr(pes_module, "_sha", lambda value: payloads.append(value) or "x")
    common = dict(
        provider_id="p",
        scalar_contract_id="s",
        profile_id="q",
        symbols=("O", "H", "H"),
        solvent="water",
        device="cpu",
        fp32=True,
        component_hashes=("a" * 64, "b" * 64, "c" * 64),
        testing=False,
    )
    pes_module.mace_polar_torch_configuration_fingerprint(**common)
    pes_module.mace_polar_torch_configuration_fingerprint(
        **common, second_order_limit_bytes=pes_module._V5_MAX_DENSE_BYTES
    )
    assert payloads[0]["second_order_continuum_limit_bytes"] == 4_000_000_000
    assert payloads[1]["second_order_continuum_limit_bytes"] == 1 << 40


# Ethanol, 0.02 A random displacement (rng 0, trial 10) of the RDKit/MMFF
# conformer: one ddPCM node has two interior switch contributions with
# |f-1| <= 100 eps (FP32 'topology_branch_margin').
_GATED_ETHANOL = (
    ("C", "C", "O", "H", "H", "H", "H", "H", "H"),
    [
        [-0.8080441951751709, 0.24123720824718475, 0.18709659576416016],
        [0.37954092025756836, -0.3945152163505554, -0.37042751908302307],
        [1.528076410293579, 0.38872215151786804, -0.003527605440467596],
        [-1.7100387811660767, -0.34978827834129333, -0.1116270199418068],
        [-0.9927484393119812, 1.2448421716690063, -0.19062171876430511],
        [-0.8187990188598633, 0.2209898680448532, 1.2766143083572388],
        [0.5386609435081482, -1.3866411447525024, -0.042757175862789154],
        [0.335845947265625, -0.37371304631233215, -1.4479148387908936],
        [1.54224693775177, 0.41101548075675964, 0.9881883859634399],
    ],
)


def test_v5_records_instead_of_rejecting_the_fp32_branch_ambiguity() -> None:
    import warnings

    symbols, coordinates = _GATED_ETHANOL
    water = route2_solvent_spec("water")
    embedding = torch.tensor(
        mace_polar_learned_source_embedding_matrix(), dtype=torch.float32
    )
    charges = torch.tensor([-0.18, 0.15, -0.68, 0.06, 0.06, 0.06, 0.04, 0.04, 0.45])
    source = torch.cat((charges[:, None], torch.zeros(9, 3)), dim=1) @ embedding.T

    def build(**policies):
        return TorchDDPCM(
            symbols,
            smd_coulomb_radii(symbols, solvent="water"),
            dielectric=water.descriptors.dielectric,
            dtype=torch.float32,
            device="cpu",
            **policies,
        )

    strict = build(**{**V5_POLICIES, "topology_ambiguity": "reject"})
    warn = build(**V5_POLICIES)
    assert "fp32_branch_ambiguity" in dict(warn.numerical_policy)
    assert warn.configuration_sha256() != strict.configuration_sha256()
    positions = torch.tensor(coordinates, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="branch-change margin"):
        strict._state_torch(positions, source)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = warn._state_torch(positions, source)
    assert any("recorded, not rejected" in str(item.message) for item in caught)
    assert state.fp32_partition.hard_failures == ("topology_branch_margin",)
    assert "topology_branch_margin" not in state.assessment_gate_failures
    # Same computation as the strict policy without its gate.
    unchecked = strict._state_torch(positions, source, enforce_checks=False)
    assert float(state.energy) == float(unchecked.energy)
    gradient = torch.autograd.grad(state.energy, positions)[0]
    assert bool(torch.isfinite(gradient).all())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diagnostics = warn.diagnostics(positions.detach(), source)
    assert diagnostics["assessment_gate_pass"] is True
    assert diagnostics["execution_receipt"]["topology_ambiguity"] == "warn"
    assert diagnostics["fp32_partition"]["hard_failures"] == ("topology_branch_margin",)
    with pytest.raises(ValueError, match="float32"):
        TorchDDPCM(
            symbols,
            smd_coulomb_radii(symbols, solvent="water"),
            dielectric=water.descriptors.dielectric,
            dtype=torch.float64,
            device="cpu",
            topology_ambiguity="warn",
        )


def test_sp_collection_identity_accepts_the_v5_smooth_cds_child() -> None:
    from types import SimpleNamespace

    from ase import Atoms

    from maple.function.calculator.route2._mace_polar_torch_calculator import (
        RegisteredSPCollectionCalculatorFactory,
    )
    from maple.solvation.experimental.mace_polar_torch import (
        MACEPolarTorchPES,
        build_registered_torch_components,
    )

    class _Model:
        device = "cpu"
        dtype = torch.float32

        def configuration_sha256(self):
            return "a" * 64

    atoms = Atoms(SYMBOLS, positions=POSITIONS, info={"charge": 0, "mult": 1})
    continuum, cds = build_registered_torch_components(
        SYMBOLS, solvent="water", device="cpu", version="v5"
    )
    pes = MACEPolarTorchPES._for_testing(
        symbols=SYMBOLS,
        model=_Model(),
        continuum=continuum,
        solvent_term=cds,
        device="cpu",
        requested_profile="pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cpu-v5",
    )
    record = SimpleNamespace(
        **{
            name: "x"
            for name in (
                "solvent", "profile", "scalar_contract_id", "device", "dtype",
                "provider_id", "model_provider_id", "model_profile_id",
                "model_configuration_sha256", "checkpoint_sha256",
                "source_configuration_epoch",
            )
        }
    )
    child = SimpleNamespace(_validate_atoms=lambda _: ("m" * 64, "p" * 64), pes=pes)
    identity = RegisteredSPCollectionCalculatorFactory._identity(
        SimpleNamespace(record=record), atoms, child
    )
    assert identity.cds_configuration_sha256 == cds.configuration_sha256()
    assert identity.ddpcm_configuration_sha256 == continuum.configuration_sha256()
