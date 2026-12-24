"""Property-based & bug-regression tests for the accelerated implicit solvation stack.

Covers every historical/discovered counterexample (CE-1, CE-2, CE-2b, CE-3) and
all physical/mathematical invariants of:
  - Pure-real solid harmonics & Kelvin inversion (`real_harmonics.py`)
  - Fused Triton & chunked Torch Smooth-SASA (`smooth_sasa.py`, `smooth_sasa_triton.py`)
  - Matrix-free Triton adjoint ddPCM (`matrix_free_ddpcm.py`, `ddpcm_triton.py`, `torch_ddpcm.py`)
  - FP32 partition branch assessment & block-subspace matrix stability checks
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from maple.solvation.continuum.fp32_partition import (
    assess_fp32_partition,
    assess_fp32_partition_fast,
    fp32_partition_normalizer,
    fp32_partition_upper_branch,
)
from maple.solvation.continuum.matrix_free_ddpcm import (
    _build_overlap_table,
    matrix_free_resource_bytes,
)
from maple.solvation.continuum.real_harmonics import (
    irregular_solid_harmonics,
    regular_and_irregular_solid_harmonics,
    regular_solid_harmonics,
)
from maple.solvation.continuum.torch_ddpcm import TorchDDPCM
from maple.solvation.experimental.mace_polar_torch import (
    _V5_CUDA_DDPCM_POLICIES,
    _V5_CPU_DDPCM_POLICIES,
    build_registered_torch_components,
)
from maple.solvation.surfaces.smooth_sasa import (
    SmoothSASAConfig,
    _smooth_sasa_chunked_torch,
    lebedev_tensors,
    smooth_sasa_areas_torch,
)

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_cluster(
    n_atoms: int,
    *,
    seed: int = 123,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    spacing: float = 1.45,
) -> tuple[tuple[str, ...], torch.Tensor, np.ndarray, torch.Tensor]:
    """Generate a physically non-coincident 3D molecular cluster with neutral L=1 sources."""
    rng = np.random.default_rng(seed)
    side = int(math.ceil(n_atoms ** (1.0 / 3.0)))
    coords = []
    for ix in range(side):
        for iy in range(side):
            for iz in range(side):
                if len(coords) >= n_atoms:
                    break
                jitter = rng.uniform(-0.22, 0.22, size=3)
                coords.append(
                    np.array([ix, iy, iz], dtype=np.float64) * spacing + jitter
                )
    palette = ("C", "O", "N", "H")
    symbols = tuple(palette[i % len(palette)] for i in range(n_atoms))
    pos_np = np.asarray(coords, dtype=np.float64)
    rad_np = rng.uniform(1.25, 1.85, size=n_atoms)
    src_np = np.zeros((n_atoms, 8), dtype=np.float64)
    q = rng.uniform(-0.45, 0.45, size=n_atoms)
    q -= q.mean()
    src_np[:, 0] = q
    src_np[:, 2:5] = rng.uniform(-0.25, 0.25, size=(n_atoms, 3))
    pos = torch.tensor(pos_np, dtype=dtype, device=device)
    src = torch.tensor(src_np, dtype=dtype, device=device)
    return symbols, pos, rad_np, src


def _random_rotation_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _rotate_sources(sources: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Rotate L=0 (invariant) and L=1 dipole columns (2:5) by proper rotation `rot`.

    In MACE-POLAR layout, columns (2, 3, 4) correspond to spherical (y, z, x),
    i.e. Cartesian vector d = (col4, col2, col3).
    """
    out = sources.clone()
    cart = torch.stack((sources[..., 4], sources[..., 2], sources[..., 3]), dim=-1)
    cart_rot = cart @ rot.T
    out[..., 2] = cart_rot[..., 1]
    out[..., 3] = cart_rot[..., 2]
    out[..., 4] = cart_rot[..., 0]
    return out


def _unpruned_smooth_sasa_reference(
    positions: torch.Tensor,
    radii: torch.Tensor,
    width: float,
    lebedev_order: int = 194,
) -> torch.Tensor:
    """Naive exact O(N^2 * P) reference with zero neighbor pruning."""
    grid_xyz, grid_w = lebedev_tensors(
        SmoothSASAConfig(n_lebedev=lebedev_order),
        dtype=positions.dtype,
        device=positions.device,
    )
    n_atoms = positions.shape[0]
    probe_xyz = positions[:, None, :] + radii[:, None, None] * grid_xyz[None, :, :]
    delta = probe_xyz[:, :, None, :] - positions[None, None, :, :]
    dist = torch.linalg.norm(delta, dim=-1)
    eye = torch.eye(n_atoms, device=positions.device, dtype=torch.bool)[:, None, :]
    r_j = radii[None, None, :]
    x = (dist - (r_j - 0.5 * width)) / width
    t = x.clamp(0.0, 1.0)
    poly = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
    w_pair = torch.where(eye, torch.ones_like(poly), poly)
    exposed = torch.prod(w_pair, dim=-1)
    # Lebedev weights already integrate to 4*pi on the unit sphere
    return (radii ** 2) * torch.sum(exposed * grid_w[None, :], dim=-1)


def _chunked_sasa_reference(
    positions: torch.Tensor,
    radii: torch.Tensor,
    width: float,
    lebedev_order: int = 194,
) -> torch.Tensor:
    """Invoke the chunked PyTorch Smooth-SASA backend directly for Triton parity checks."""
    grid_xyz, grid_w = lebedev_tensors(
        SmoothSASAConfig(n_lebedev=lebedev_order),
        dtype=positions.dtype,
        device=positions.device,
    )
    n_atoms = positions.shape[-2]
    idx = torch.arange(n_atoms, device=positions.device, dtype=torch.long).unsqueeze(0).expand(n_atoms, n_atoms)
    valid = ~torch.eye(n_atoms, device=positions.device, dtype=torch.bool)
    return _smooth_sasa_chunked_torch(positions, radii, grid_xyz, grid_w, idx, valid, width)


# =============================================================================
# 1. Bug-Regression Property Tests (CE-1, CE-2, CE-2b, CE-3)
# =============================================================================


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6, 7])
def test_ce1_adversarial_isolated_ill_conditioned_matrices_caught(seed: int) -> None:
    """CE-1: Block-subspace stability check must catch isolated small singular values."""
    rng = np.random.default_rng(seed)
    n = 240
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    v, _ = np.linalg.qr(rng.normal(size=(n, n)))
    if seed % 2 == 0:
        # Isolated tiny singular value at an arbitrary subspace direction
        s = np.ones(n, dtype=np.float64)
        s[-1] = 2.0e-4
        s[-2] = 0.98
    else:
        # Geometric spectrum collapsing below stability floor
        s = np.geomspace(2.0, 2.0e-4, n)
    mat = torch.tensor((u * s) @ v.T, dtype=torch.float32)

    diag, failures = TorchDDPCM._assess_matrix_stability_estimated("R_eps", mat)
    assert failures, (
        f"CE-1 regression (seed={seed}): failed to flag ill-conditioned matrix "
        f"(est sigma_min={diag.minimum_singular_value:.3e}, cond={diag.condition_number:.2e})"
    )
    assert diag.minimum_singular_value < 1.0e-3


def test_ce2_fp32_partition_upper_branch_exact_consistency_and_c2_smoothness() -> None:
    """CE-2: upper_branch helper must agree identically with normalizer at fi==1.0 and C2 endpoints."""
    eta = 0.1
    # 5 test nodes on atom 0 with 3 other atoms (indices 1, 2, 3):
    # node 0: two interior neighbors summing to fi == 1.0 (CE-2 exact boundary!) -> upper=True
    # node 1: one plateau-1 neighbor (r <= 1 - eta/2), zero interior (C2 endpoint) -> upper=False
    # node 2: two interior neighbors summing to fi == 0.8 -> upper=False
    # node 3: one plateau-1 neighbor + one interior neighbor -> upper=True
    # node 4: two plateau-1 neighbors (fi == 2.0) -> upper=True
    owner = torch.zeros((1, 5, 4), dtype=torch.bool)
    owner[0, :, 0] = True
    ratios = torch.full((1, 5, 4), 2.0, dtype=torch.float32)
    ratios[0, :, 0] = 1.0
    # node 0: 2 interior (ratio = 1.0 -> chi = 0.5 each)
    ratios[0, 0, 1] = 1.0
    ratios[0, 0, 2] = 1.0
    # node 1: 1 plateau-1 (ratio = 0.90 <= 0.95), 0 interior
    ratios[0, 1, 1] = 0.90
    # node 2: 2 interior (fi = 0.8)
    ratios[0, 2, 1] = 1.01
    ratios[0, 2, 2] = 1.01
    # node 3: 1 plateau-1 + 1 interior
    ratios[0, 3, 1] = 0.90
    ratios[0, 3, 2] = 1.00
    # node 4: 2 plateau-1
    ratios[0, 4, 1] = 0.85
    ratios[0, 4, 2] = 0.88

    fi = torch.tensor([[1.0, 1.0, 0.8, 1.5, 2.0]], dtype=torch.float32)

    upper = fp32_partition_upper_branch(ratios, owner, fi, eta=eta)
    expected = torch.tensor([[True, False, False, True, True]], dtype=torch.bool)
    assert torch.equal(upper, expected)

    norm = fp32_partition_normalizer(ratios, owner, fi, eta=eta)
    expected_norm = torch.tensor([[1.0, 1.0, 1.0, 1.5, 2.0]], dtype=torch.float32)
    assert torch.allclose(norm, expected_norm, atol=1e-7)


def test_ce2_fast_partition_assessment_matches_reference() -> None:
    """Fast GPU-friendly partition assessment must match full assess_fp32_partition flags."""
    eta = 0.1
    margin = 1e-4
    rng = np.random.default_rng(77)
    n, p = 14, 194
    owner = torch.eye(n, dtype=torch.bool)[:, None, :].expand(n, p, n)
    ratios = torch.tensor(rng.uniform(0.75, 1.35, size=(n, p, n)), dtype=torch.float32)
    ratios = torch.where(owner, torch.ones_like(ratios), ratios)

    low = 1.0 - 0.5 * eta
    high = 1.0 + 0.5 * eta
    s = ((ratios - low) / eta).clamp(0.0, 1.0)
    poly = 1.0 - s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
    chi = torch.where(owner, torch.zeros_like(poly), poly)
    chi = torch.where(ratios <= low, torch.where(owner, torch.zeros_like(chi), torch.ones_like(chi)), chi)
    chi = torch.where(ratios >= high, torch.zeros_like(chi), chi)
    fi = chi.sum(dim=-1)
    ui = (1.0 - fi).clamp(min=0.0)

    full = assess_fp32_partition(ratios, owner, chi, fi, ui, eta=eta, margin=margin)
    fast_warn, fast_hard = assess_fp32_partition_fast(ratios, owner, fi, eta=eta, margin=margin)
    assert fast_hard == full.hard_failures
    assert fast_warn == full.warnings


def test_ce2b_topology_gate_preserves_unrelated_failure_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-2b: warn policy may only downgrade topology_branch_margin, never unrelated failures."""
    symbols, _, rad_np, _ = _make_cluster(4, seed=9, dtype=torch.float32)
    ddpcm = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=torch.float32,
        device="cpu",
        topology_ambiguity="warn",
    )

    from maple.solvation.continuum import torch_ddpcm as td_mod

    class _FakePartition:
        contract = "test"
        support_sha256 = "0" * 64
        active_node_count = 10
        buried_plateau_node_count = 2
        transition_node_count = 3
        minimum_switch_margin = 1e-2
        minimum_active_f_margin = 1e-6
        hard_failures = ("topology_branch_margin", "topology_switch_margin")
        warnings = ("fp32_plateau_one_buried_branch",)

    monkeypatch.setattr(td_mod, "assess_fp32_partition", lambda *a, **k: _FakePartition())
    dummy = torch.ones((4, 194, 4), dtype=torch.float32)
    owner = torch.eye(4, dtype=torch.bool)[:, None, :].expand(4, 194, 4)
    fi = torch.ones((4, 194), dtype=torch.float32)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        _, remaining, _ = ddpcm._topology_gate(dummy, owner, dummy, fi, fi)
    assert "topology_switch_margin" in remaining, "Unrelated failure code must NOT be swallowed!"
    assert "topology_branch_margin" not in remaining


@pytest.mark.parametrize("n_atoms", [128, 130, 160])
def test_ce3_no_int8_neighbor_overflow_at_n_ge_128(n_atoms: int) -> None:
    """CE-3: Smooth-SASA and matrix-free ddPCM overlap tables must remain exact for N >= 128."""
    _, pos, rad_np, _ = _make_cluster(n_atoms, seed=300 + n_atoms, spacing=1.65)
    rad = torch.tensor(rad_np, dtype=torch.float64)
    pos_sasa = pos.clone().requires_grad_(True)
    pos_ref = pos.clone().requires_grad_(True)

    # 1. Verify Smooth-SASA exact match against unpruned O(N^2) reference
    cfg = SmoothSASAConfig(n_lebedev=194, switch_width_angstrom=0.3)
    res = smooth_sasa_areas_torch(pos_sasa, rad, cfg, compute_diagnostics=False)
    ref_areas = _unpruned_smooth_sasa_reference(pos_ref, rad, width=0.3, lebedev_order=194)
    assert torch.allclose(res.areas_angstrom2, ref_areas, rtol=1e-12, atol=1e-12)

    (g_fast,) = torch.autograd.grad(res.areas_angstrom2.sum(), pos_sasa)
    (g_ref,) = torch.autograd.grad(ref_areas.sum(), pos_ref)
    assert torch.allclose(g_fast, g_ref, rtol=1e-11, atol=1e-11)

    # 2. Verify matrix-free ddPCM overlap table contains EVERY exact overlapping neighbor
    rad_bohr = rad * 1.8897261246257702
    pos_bohr = pos * 1.8897261246257702
    table = _build_overlap_table(pos_bohr.unsqueeze(0), rad_bohr, eta=0.1)
    nbr_idx_0 = table.index.cpu().numpy()
    nbr_valid_0 = table.valid.cpu().numpy()

    dist_mat = torch.cdist(pos_bohr, pos_bohr)
    cutoff = rad_bohr[:, None] + rad_bohr[None, :] * (1.0 + 0.5 * 0.1) + 1.0e-4
    exact_mask = (dist_mat < cutoff) & (~torch.eye(n_atoms, dtype=torch.bool))
    for i in range(n_atoms):
        expected_nbrs = set(torch.where(exact_mask[i])[0].tolist())
        got_nbrs = {int(j) for j, v in zip(nbr_idx_0[i], nbr_valid_0[i]) if v}
        assert got_nbrs == expected_nbrs, f"Atom {i} neighbor mismatch at N={n_atoms}"


# =============================================================================
# 2. Real Solid Harmonics Mathematical Invariants
# =============================================================================


def test_real_solid_harmonics_homogeneity_kelvin_and_laplace() -> None:
    """Verify homogeneity, Kelvin inversion, and harmonicity (Laplacian == 0) of real harmonics."""
    rng = np.random.default_rng(42)
    pts = torch.tensor(rng.normal(size=(16, 3)), dtype=torch.float64)
    pts = pts / torch.linalg.norm(pts, dim=-1, keepdim=True) * 1.35

    lmax = 5
    alpha = 1.73
    r_base = regular_solid_harmonics(pts, lmax)
    r_scaled = regular_solid_harmonics(pts * alpha, lmax)
    for ell in range(lmax + 1):
        sl = slice(ell * ell, (ell + 1) * (ell + 1))
        assert torch.allclose(
            r_scaled[:, sl], (alpha ** ell) * r_base[:, sl], rtol=1e-13, atol=1e-13
        )

    # Kelvin inversion: I_{lm}(v) == |v|^{-1} R_{lm}(v / |v|^2)
    reg, irr = regular_and_irregular_solid_harmonics(pts, lmax)
    irr_only = irregular_solid_harmonics(pts, lmax)
    r2 = (pts * pts).sum(dim=-1, keepdim=True)
    kelvin_ref = regular_solid_harmonics(pts / r2, lmax) / torch.sqrt(r2)
    assert torch.allclose(reg, r_base, rtol=1e-14, atol=1e-14)
    assert torch.allclose(irr, kelvin_ref, rtol=1e-13, atol=1e-13)
    assert torch.allclose(irr_only, kelvin_ref, rtol=1e-13, atol=1e-13)

    # Harmonicity: Laplacian(R_{lm}) == 0 for every (l, m)
    p0 = torch.tensor([0.7, -1.1, 0.5], dtype=torch.float64, requires_grad=True)
    vals = regular_solid_harmonics(p0.unsqueeze(0), lmax).squeeze(0)
    for idx in range(vals.shape[0]):
        (g,) = torch.autograd.grad(vals[idx], p0, create_graph=True)
        lap = sum(
            torch.autograd.grad(g[c], p0, retain_graph=True)[0][c] for c in range(3)
        )
        assert abs(float(lap)) < 1e-12, f"Non-harmonic basis index {idx}: lap={float(lap)}"


# =============================================================================
# 3. Smooth-SASA Physical & Triton Parity Invariants
# =============================================================================


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_smooth_sasa_parity_e3_symmetry_and_batch_isolation(
    device: str, dtype: torch.dtype
) -> None:
    """Verify Triton/chunked parity, E(3) invariance, HVP, and batch isolation."""
    _, pos, rad_np, _ = _make_cluster(14, seed=21, dtype=dtype, device=device)
    rad = torch.tensor(rad_np, dtype=dtype, device=device)
    cfg = SmoothSASAConfig(n_lebedev=194, switch_width_angstrom=0.3)

    # 1. Single-geometry parity vs chunked PyTorch reference
    p_fast = pos.clone().requires_grad_(True)
    p_ref = pos.clone().requires_grad_(True)
    a_fast = smooth_sasa_areas_torch(p_fast, rad, cfg, compute_diagnostics=False).areas_angstrom2
    a_ref = _chunked_sasa_reference(p_ref, rad, width=0.3, lebedev_order=194)
    tol = 1e-12 if dtype == torch.float64 else 2e-5
    assert torch.allclose(a_fast, a_ref, rtol=tol, atol=tol)

    w = torch.linspace(0.5, 1.5, pos.shape[0], dtype=dtype, device=device)
    (g_fast,) = torch.autograd.grad((a_fast * w).sum(), p_fast)
    (g_ref,) = torch.autograd.grad((a_ref * w).sum(), p_ref)
    assert torch.allclose(g_fast, g_ref, rtol=tol * 5, atol=tol * 5)

    # 2. E(3) translation invariance & zero net force
    shift = torch.tensor([12.3, -4.5, 7.8], dtype=dtype, device=device)
    a_shift = smooth_sasa_areas_torch(pos + shift, rad, cfg, compute_diagnostics=False).areas_angstrom2
    assert torch.allclose(a_shift, a_fast.detach(), rtol=tol, atol=tol)
    assert torch.allclose(
        g_fast.sum(dim=0), torch.zeros(3, dtype=dtype, device=device), atol=tol * 25
    )

    # Permutation equivariance (exact to machine precision)
    perm = torch.tensor(np.random.default_rng(11).permutation(pos.shape[0]), device=device)
    a_perm = smooth_sasa_areas_torch(
        pos[perm], rad[perm], cfg, compute_diagnostics=False
    ).areas_angstrom2
    assert torch.allclose(a_perm, a_fast.detach()[perm], rtol=tol, atol=tol)

    # 3. 2nd-order HVP (create_graph=True) parity in FP64
    if dtype == torch.float64:
        p_h1 = pos.clone().requires_grad_(True)
        p_h2 = pos.clone().requires_grad_(True)
        v = torch.randn_like(pos)
        a1 = smooth_sasa_areas_torch(p_h1, rad, cfg, compute_diagnostics=False).areas_angstrom2
        a2 = _chunked_sasa_reference(p_h2, rad, width=0.3, lebedev_order=194)
        (g1,) = torch.autograd.grad((a1 * w).sum(), p_h1, create_graph=True)
        (g2,) = torch.autograd.grad((a2 * w).sum(), p_h2, create_graph=True)
        (hvp1,) = torch.autograd.grad((g1 * v).sum(), p_h1)
        (hvp2,) = torch.autograd.grad((g2 * v).sum(), p_h2)
        assert torch.allclose(hvp1, hvp2, rtol=1e-11, atol=1e-11)

    # 4. Batched (B=4) parity & strict batch member isolation
    batch_pos = torch.stack([pos + 0.05 * b * torch.sin(pos) for b in range(4)], dim=0)
    bp1 = batch_pos.clone().requires_grad_(True)
    ba1 = smooth_sasa_areas_torch(bp1, rad, cfg, compute_diagnostics=False).areas_angstrom2
    (bg1,) = torch.autograd.grad((ba1 * w[None, :]).sum(), bp1)

    batch_pos_pert = batch_pos.clone()
    batch_pos_pert[0] = batch_pos_pert[0] + 0.15
    bp2 = batch_pos_pert.clone().requires_grad_(True)
    ba2 = smooth_sasa_areas_torch(bp2, rad, cfg, compute_diagnostics=False).areas_angstrom2
    (bg2,) = torch.autograd.grad((ba2 * w[None, :]).sum(), bp2)
    iso_tol = 1e-13 if dtype == torch.float64 else 1e-6
    assert torch.allclose(ba1[1:], ba2[1:], rtol=0.0, atol=iso_tol)
    assert torch.allclose(bg1[1:], bg2[1:], rtol=0.0, atol=iso_tol)


@pytest.mark.parametrize("device", _DEVICES)
def test_smooth_sasa_singular_grid_on_center_and_multi_buried_zero(device: str) -> None:
    """Grid point on another atom center & multi-buried zeros must produce finite exact grads."""
    cfg = SmoothSASAConfig(n_lebedev=194, switch_width_angstrom=0.3)
    grid_xyz, _ = lebedev_tensors(
        cfg, dtype=torch.float64, device=torch.device(device)
    )
    r0 = 1.5
    p0 = torch.zeros(3, dtype=torch.float64, device=device)
    p1 = r0 * grid_xyz[0]
    p2 = r0 * grid_xyz[1] + torch.tensor([0.05, 0.0, 0.0], dtype=torch.float64, device=device)
    p3 = r0 * grid_xyz[1] + torch.tensor([-0.05, 0.0, 0.0], dtype=torch.float64, device=device)
    pos = torch.stack([p0, p1, p2, p3], dim=0).requires_grad_(True)
    rad = torch.tensor([r0, 1.5, 1.8, 1.8], dtype=torch.float64, device=device)

    res = smooth_sasa_areas_torch(pos, rad, cfg, compute_diagnostics=False)
    (grad,) = torch.autograd.grad(res.areas_angstrom2.sum(), pos)
    assert torch.isfinite(res.areas_angstrom2).all()
    assert torch.isfinite(grad).all()


# =============================================================================
# 4. Matrix-Free Adjoint ddPCM Parity, Physics, Hessian & Domain Invariants
# =============================================================================


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_matrix_free_vs_dense_ddpcm_parity_hvp_and_e3_symmetry(
    device: str, dtype: torch.dtype
) -> None:
    """Exact E, F, source grad, coupled HVP, and E(3) symmetry parity vs dense TorchDDPCM."""
    symbols, pos, rad_np, src = _make_cluster(
        10, seed=101, dtype=dtype, device=device, spacing=1.55
    )
    topo_policy = "warn" if dtype is torch.float32 else "reject"

    dense = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=dtype,
        device=device,
        topology_ambiguity=topo_policy,
    )
    mf = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=dtype,
        device=device,
        operator_assembly="matrix-free",
        stability_check="residual-certified",
        memory_policy="adjoint",
        topology_ambiguity=topo_policy,
    )

    p_d = pos.clone().requires_grad_(True)
    s_d = src.clone().requires_grad_(True)
    p_m = pos.clone().requires_grad_(True)
    s_m = src.clone().requires_grad_(True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e_d = dense.energy_torch(p_d, s_d)
        e_m = mf.energy_torch(p_m, s_m)
        gp_d, gs_d = torch.autograd.grad(e_d, (p_d, s_d), create_graph=True)
        gp_m, gs_m = torch.autograd.grad(e_m, (p_m, s_m), create_graph=True)

        vp = torch.randn_like(pos) * 0.2
        vs = torch.zeros_like(src)
        vs[:, 0] = torch.randn(pos.shape[0], dtype=dtype, device=device) * 0.1
        vs[:, 0] -= vs[:, 0].mean()
        vs[:, 2:5] = torch.randn((pos.shape[0], 3), dtype=dtype, device=device) * 0.1

        hp_d, hs_d = torch.autograd.grad((gp_d * vp).sum() + (gs_d * vs).sum(), (p_d, s_d))
        hp_m, hs_m = torch.autograd.grad((gp_m * vp).sum() + (gs_m * vs).sum(), (p_m, s_m))

    if dtype is torch.float64:
        assert abs(float(e_m - e_d)) < 1e-12
        assert float((gp_m - gp_d).abs().max()) < 1e-11
        assert float((gs_m - gs_d).abs().max()) < 1e-11
        assert float((hp_m - hp_d).abs().max()) < 1e-10
        assert float((hs_m - hs_d).abs().max()) < 1e-10
    else:
        assert abs(float(e_m - e_d)) < 5e-5
        assert float((gp_m - gp_d).abs().max()) < 5e-5
        assert float((gs_m - gs_d).abs().max()) < 5e-5
        assert float((hp_m - hp_d).abs().max()) < 2e-4
        assert float((hs_m - hs_d).abs().max()) < 2e-4

    # E(3) translation invariance & zero net force (Newton's 3rd law)
    shift = torch.tensor([5.2, -3.1, 2.7], dtype=dtype, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e_shift = mf.energy_torch(pos + shift, src)
    e_tol = 1e-12 if dtype is torch.float64 else 5e-5
    f_tol = 1e-11 if dtype is torch.float64 else 5e-5
    assert abs(float(e_shift - e_m.detach())) < e_tol
    assert float(gp_m.detach().sum(dim=0).abs().max()) < f_tol

    # E(3) exact octahedral (90-degree) rotation invariance (exact symmetry of Lebedev grid)
    rot_90 = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device
    )
    p_rot90 = (pos @ rot_90.T).detach().requires_grad_(True)
    s_rot90 = _rotate_sources(src, rot_90).detach()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e_rot90 = mf.energy_torch(p_rot90, s_rot90)
        (gp_rot90,) = torch.autograd.grad(e_rot90, p_rot90)
    assert abs(float(e_rot90.detach() - e_m.detach())) < e_tol
    assert float((gp_rot90 - gp_m.detach() @ rot_90.T).abs().max()) < f_tol

    # Arbitrary SO(3) rotation: exact parity vs dense TorchDDPCM
    rot = torch.tensor(_random_rotation_matrix(88), dtype=dtype, device=device)
    p_rot = (pos @ rot.T).detach()
    s_rot = _rotate_sources(src, rot).detach()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e_rot = mf.energy_torch(p_rot, s_rot)
        e_rot_dense = dense.energy_torch(p_rot, s_rot)
    assert abs(float(e_rot - e_rot_dense)) < e_tol
    assert abs(float(e_rot - e_m.detach())) < 5e-3

    # Permutation equivariance (exact to machine precision)
    perm_np = np.random.default_rng(7).permutation(pos.shape[0])
    perm = torch.tensor(perm_np, device=device)
    p_perm = pos[perm].detach().requires_grad_(True)
    s_perm = src[perm].detach()
    mf_perm = TorchDDPCM(
        tuple(symbols[i] for i in perm_np),
        rad_np[perm_np],
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=dtype,
        device=device,
        operator_assembly="matrix-free",
        stability_check="residual-certified",
        memory_policy="adjoint",
        topology_ambiguity=topo_policy,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e_perm = mf_perm.energy_torch(p_perm, s_perm)
        (gp_perm,) = torch.autograd.grad(e_perm, p_perm)
    assert abs(float(e_perm.detach() - e_m.detach())) < e_tol
    assert float((gp_perm - gp_m.detach()[perm]).abs().max()) < f_tol


def test_matrix_free_analytic_hessian_symmetry_and_finite_difference() -> None:
    """Full 3N x 3N analytic Hessian of matrix-free ddPCM must be symmetric and match FD."""
    symbols, pos, rad_np, src = _make_cluster(
        5, seed=31, dtype=torch.float64, device="cpu", spacing=1.6
    )
    mf = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=torch.float64,
        device="cpu",
        operator_assembly="matrix-free",
        stability_check="residual-certified",
        memory_policy="adjoint",
    )

    n = pos.shape[0]
    p = pos.clone().requires_grad_(True)
    e = mf.energy_torch(p, src)
    (g,) = torch.autograd.grad(e, p, create_graph=True)
    g_flat = g.reshape(-1)
    hess_rows = []
    for k in range(3 * n):
        (hk,) = torch.autograd.grad(g_flat[k], p, retain_graph=(k + 1 < 3 * n))
        hess_rows.append(hk.reshape(-1))
    hess = torch.stack(hess_rows, dim=0)

    assert float((hess - hess.T).abs().max()) < 1e-11

    eps = 1e-5
    for k in (0, 2, 7, 3 * n - 1):
        delta = torch.zeros_like(pos).reshape(-1)
        delta[k] = eps
        delta = delta.reshape_as(pos)
        p_plus = (pos + delta).requires_grad_(True)
        p_minus = (pos - delta).requires_grad_(True)
        (gp,) = torch.autograd.grad(mf.energy_torch(p_plus, src), p_plus)
        (gm,) = torch.autograd.grad(mf.energy_torch(p_minus, src), p_minus)
        col_fd = ((gp - gm) / (2.0 * eps)).reshape(-1)
        assert float((hess[:, k] - col_fd).abs().max()) < 1e-7


@pytest.mark.parametrize("device", _DEVICES)
def test_matrix_free_batched_parity_and_member_isolation(device: str) -> None:
    """Batched matrix-free ddPCM matches dense per-member and strictly isolates batch members."""
    symbols, pos, rad_np, src = _make_cluster(
        12, seed=404, dtype=torch.float32, device=device, spacing=1.55
    )
    b = 4
    batch_pos = torch.stack([pos + 0.04 * i * torch.cos(pos + i) for i in range(b)], dim=0)
    batch_src = torch.stack([src * (1.0 + 0.05 * i) for i in range(b)], dim=0)

    dense = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=torch.float32,
        device=device,
        operator_assembly="batched-fp32",
        topology_ambiguity="warn",
    )
    mf = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        lmax=5,
        n_lebedev=194,
        eta=0.1,
        dtype=torch.float32,
        device=device,
        operator_assembly="matrix-free",
        stability_check="residual-certified",
        memory_policy="adjoint",
        topology_ambiguity="warn",
    )

    bp_d = batch_pos.clone().requires_grad_(True)
    bp_m = batch_pos.clone().requires_grad_(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ed = dense.energy_torch_batch(bp_d, batch_src)
        em = mf.energy_torch_batch(bp_m, batch_src)
        (gd,) = torch.autograd.grad(ed.sum(), bp_d)
        (gm,) = torch.autograd.grad(em.sum(), bp_m)

    assert float((em - ed).abs().max()) < 5e-5
    assert float((gm - gd).abs().max()) < 5e-5

    # Perturb member 0 strongly -> members 1..B-1 must stay completely unaffected
    batch_pos_pert = batch_pos.clone()
    batch_pos_pert[0] = batch_pos_pert[0] + 0.25 * torch.sin(pos)
    bp_p = batch_pos_pert.clone().requires_grad_(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        em_p = mf.energy_torch_batch(bp_p, batch_src)
        (gm_p,) = torch.autograd.grad(em_p.sum(), bp_p)
    assert float((em_p[1:] - em[1:]).abs().max()) < 1e-6
    assert float((gm_p[1:] - gm[1:]).abs().max()) < 1e-6


def test_matrix_free_resource_envelope_diagnostics_and_fail_closed_contracts() -> None:
    """Verify O(N*P) memory estimate, factory helper, diagnostics contract, and fail-closed checks."""
    # O(N*P) resource envelope at N=200 must stay far below dense >3 GiB footprint
    est_op, est_work, est_peak = matrix_free_resource_bytes(
        200, 5, 194, 1, 4
    )
    assert est_op > 0 and est_work > 0
    assert est_peak < 200 * 1024 * 1024  # < 200 MiB

    symbols, pos, rad_np, src = _make_cluster(
        6, seed=19, dtype=torch.float64, device="cpu", spacing=2.2
    )

    # The registered V5 profile executes ddPCM matrix-free on CUDA and with the
    # dense batched assembly on CPU (same equations; matrix-free CPU is slower).
    registered, cds = build_registered_torch_components(
        symbols, solvent="water", device="cpu", version="v5"
    )
    assert registered.execution_policies == _V5_CPU_DDPCM_POLICIES
    assert _V5_CUDA_DDPCM_POLICIES["operator_assembly"] == "matrix-free"

    # The same policy in float64 (branch ambiguity rejected, as for any FP64 run)
    continuum = TorchDDPCM(
        symbols,
        rad_np,
        dielectric=78.3553,
        dtype=torch.float64,
        **{**_V5_CUDA_DDPCM_POLICIES, "topology_ambiguity": "reject"},
    )
    diag = continuum.diagnostics(pos, src)
    receipt = diag["execution_receipt"]
    assert receipt["operator_assembly_policy"] == "matrix-free"
    assert receipt["stability_check"] == "residual-certified"
    assert receipt["reverse_memory_policy"] == "adjoint"
    assert diag["assessment_gate_pass"] is True

    # Non-zero unused source columns (1, 5, 6, 7) must fail closed
    bad_src = src.clone()
    bad_src[0, 5] = 0.01
    with pytest.raises(ValueError):
        continuum.energy_torch(pos, bad_src)

    # Coincident atomic centers must fail closed
    coincident = pos.clone()
    coincident[1] = coincident[0]
    with pytest.raises((ValueError, RuntimeError)):
        continuum.energy_torch(coincident, src)

    # Invalid policy combination (matrix-free with dense-only policy) must fail closed
    with pytest.raises(ValueError):
        TorchDDPCM(
            symbols,
            rad_np,
            dielectric=78.3553,
            operator_assembly="matrix-free",
            stability_check="estimated",
            memory_policy="adjoint",
        )
    assert cds is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("solvent", ["water", "chloroform"])
def test_cuda_smooth_tensions_exact_parity_all_elements_and_hvp(
    dtype: torch.dtype, solvent: str
) -> None:
    """Native CUDA C++ smooth atomic tensions match PyTorch across all elements, rtkk==0, grad & HVP."""
    from maple.solvation.nonpolar.smooth_sm8_cds import TorchSmoothSM8CDS
    from maple.solvation.nonpolar.smooth_smd_cds import (
        TorchSmoothSMDCDS,
        _smooth_atomic_tensions_torch,
        smooth_atomic_tensions,
    )
    from maple.solvation.surfaces.smooth_sasa_cuda import cuda_smooth_sasa_available

    if not cuda_smooth_sasa_available():
        pytest.skip("nvcc native CUDA SASA library unavailable")

    syms = (
        "C", "C", "O", "H", "H", "H", "H",
        "C", "N", "H", "H",
        "C", "O", "N", "H", "H",
        "S", "H", "P", "O", "F", "Cl", "Br",
        "N",  # isolated N -> exact rtkk == 0 branch
    )
    coords = [
        [0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [2.1, 1.15, 0.0],
        [-0.4, 0.9, 0.4], [-0.4, -0.9, 0.4], [-0.4, 0.0, -0.95], [2.95, 1.0, 0.1],
        [1.5, -1.35, 0.1], [2.65, -1.45, 0.15], [3.1, -2.2, 0.4], [3.2, -0.8, -0.3],
        [0.2, 1.45, 1.2], [0.2, 2.68, 1.2], [-0.95, 1.35, 1.9], [-1.7, 1.95, 1.7], [-1.0, 0.65, 2.6],
        [-2.2, -0.8, 0.2], [-3.2, -0.4, 0.5], [-2.5, 0.9, -1.4], [-3.7, 1.5, -1.2],
        [1.4, 0.2, -1.3], [-1.2, -1.8, -1.2], [2.5, 2.4, -1.1],
        [12.0, 12.0, 12.0],
    ]
    pos = torch.tensor(coords, dtype=dtype, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(77)
    pos_b = torch.stack([pos, pos + 0.06 * torch.randn_like(pos, generator=g)], dim=0)

    rtol = 1e-12 if dtype is torch.float64 else 1e-5
    atol = 1e-11 if dtype is torch.float64 else 1e-4

    for cls in (TorchSmoothSMDCDS, TorchSmoothSM8CDS):
        cds = cls(syms, solvent, device="cuda", dtype=dtype)
        w = torch.randn((2, len(syms)), generator=g, dtype=dtype, device="cuda")
        v = torch.randn_like(pos_b, generator=g)

        # 1st-order fast CUDA backward
        p_fast = pos_b.clone().requires_grad_(True)
        t_cu = smooth_atomic_tensions(p_fast, cds._tables)
        (g_fast,) = torch.autograd.grad((t_cu * w).sum(), p_fast)

        # Reference PyTorch + 2nd-order HVP
        p_ref = pos_b.clone().requires_grad_(True)
        t_ref = _smooth_atomic_tensions_torch(p_ref, cds._tables)
        (g_ref,) = torch.autograd.grad((t_ref * w).sum(), p_ref, create_graph=True)
        (h_ref,) = torch.autograd.grad((g_ref * v).sum(), p_ref)

        p_hvp = pos_b.clone().requires_grad_(True)
        t_hvp = smooth_atomic_tensions(p_hvp, cds._tables)
        (g_hvp,) = torch.autograd.grad((t_hvp * w).sum(), p_hvp, create_graph=True)
        (h_cu,) = torch.autograd.grad((g_hvp * v).sum(), p_hvp)

        torch.testing.assert_close(t_cu.detach(), t_ref.detach(), rtol=rtol, atol=atol)
        torch.testing.assert_close(g_fast, g_ref.detach(), rtol=rtol, atol=atol)
        torch.testing.assert_close(h_cu, h_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_coupled_smooth_cds_create_graph_hvp_matches_finite_difference(device: str) -> None:
    """Regression CE-4: coupled A(r)*T(r) create_graph=True must not double-count dT/dr or dA/dr."""
    from maple.solvation.nonpolar.smooth_sm8_cds import TorchSmoothSM8CDS
    from maple.solvation.nonpolar.smooth_smd_cds import TorchSmoothSMDCDS

    syms = ("C", "O", "N", "H", "H")
    p0 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.1, 0.0],
            [0.2, 1.35, 0.4],
            [-0.5, 0.9, 0.2],
            [1.9, -0.6, 0.3],
        ],
        dtype=torch.float64,
        device=device,
    )
    g = torch.Generator(device=device).manual_seed(99)
    v = torch.randn(p0.shape, generator=g, dtype=torch.float64, device=device)

    for cls in (TorchSmoothSMDCDS, TorchSmoothSM8CDS):
        cds = cls(syms, "water", device=device, dtype=torch.float64)
        p1 = p0.clone().requires_grad_(True)
        (g1,) = torch.autograd.grad(cds.energy_torch(p1), p1, create_graph=False)

        p2 = p0.clone().requires_grad_(True)
        (g2,) = torch.autograd.grad(cds.energy_torch(p2), p2, create_graph=True)
        (h_ana,) = torch.autograd.grad((g2 * v).sum(), p2)

        eps = 1e-6
        pp = (p0 + eps * v).requires_grad_(True)
        pm = (p0 - eps * v).requires_grad_(True)
        (gp,) = torch.autograd.grad(cds.energy_torch(pp), pp)
        (gm,) = torch.autograd.grad(cds.energy_torch(pm), pm)
        h_fd = (gp - gm) / (2.0 * eps)

        assert float((g1 - g2.detach()).abs().max()) < 1e-13
        assert float((h_ana - h_fd).abs().max()) < 1e-7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_ddpcm_single_atom_coincident_and_hessian() -> None:
    """Native CUDA C++ ddPCM handles N=1, fails closed on coincident centres, and has symmetric Hessian."""
    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available

    if not cuda_ddpcm_available():
        pytest.skip("nvcc native CUDA ddPCM library unavailable")

    # 1. Single atom N=1 (K=0, Kr=0) exact parity vs dense TorchDDPCM
    pos1 = torch.tensor([[0.3, -0.5, 0.7]], dtype=torch.float64, device="cuda")
    src1 = torch.zeros((1, 8), dtype=torch.float64, device="cuda")
    src1[0, 0] = 0.5
    src1[0, 2:5] = torch.tensor([0.1, -0.05, 0.08], dtype=torch.float64, device="cuda")
    rad1 = np.array([1.7], dtype=np.float64)
    dense1 = TorchDDPCM(["C"], rad1, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1, dtype=torch.float64, device="cuda")
    mf1 = TorchDDPCM(
        ["C"], rad1, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=torch.float64, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
    )
    p1_d = pos1.clone().requires_grad_(True)
    p1_m = pos1.clone().requires_grad_(True)
    s1_d = src1.clone().requires_grad_(True)
    s1_m = src1.clone().requires_grad_(True)
    e1_d = dense1.energy_torch(p1_d, s1_d)
    e1_m = mf1.energy_torch(p1_m, s1_m)
    gp1_d, gs1_d = torch.autograd.grad(e1_d, (p1_d, s1_d))
    gp1_m, gs1_m = torch.autograd.grad(e1_m, (p1_m, s1_m))
    assert abs(float((e1_m - e1_d).detach())) < 1e-12
    assert float((gp1_m - gp1_d).abs().max()) < 1e-12
    assert float((gs1_m - gs1_d).abs().max()) < 1e-12

    # 2. Coincident centres fail closed on CUDA
    symbols, pos, rad_np, src = _make_cluster(
        5, seed=31, dtype=torch.float64, device="cuda", spacing=1.6
    )
    mf = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=torch.float64, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
    )
    coinc = pos.clone()
    coinc[1] = coinc[0]
    with pytest.raises((ValueError, RuntimeError)):
        mf.energy_torch(coinc, src)

    # 3. Full 3N x 3N analytic Hessian on CUDA using cuda_linear_solve must be symmetric!
    n = pos.shape[0]
    p = pos.clone().requires_grad_(True)
    e = mf.energy_torch(p, src)
    (g,) = torch.autograd.grad(e, p, create_graph=True)
    g_flat = g.reshape(-1)
    hess = torch.stack(
        [
            torch.autograd.grad(g_flat[k], p, retain_graph=(k + 1 < 3 * n))[0].reshape(-1)
            for k in range(3 * n)
        ],
        dim=0,
    )
    assert float((hess - hess.T).abs().max()) < 1e-11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_ddpcm_warm_start_trajectory_parity_and_batch_failsafe(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2-step Krylov warm-start matches cold start along MD steps and fails safe per batch member."""
    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available

    if not cuda_ddpcm_available():
        pytest.skip("nvcc native CUDA ddPCM library unavailable")

    from ase.build import molecule
    from maple.solvation.nonpolar.legacy_smd_cds import _BONDI_MANTINA

    mol = molecule("CH3CH2OH")
    symbols = list(mol.get_chemical_symbols())
    rad_np = np.array([float(_BONDI_MANTINA[s]) for s in symbols], dtype=np.float64)
    pos0 = torch.tensor(mol.get_positions(), dtype=dtype, device="cuda")
    B = 3
    g = torch.Generator(device="cuda").manual_seed(61)
    pos_b = pos0[None].expand(B, -1, -1) + 0.015 * torch.randn(
        (B, len(symbols), 3), generator=g, dtype=dtype, device="cuda"
    )
    src_b = torch.zeros((B, len(symbols), 8), dtype=dtype, device="cuda")
    q = torch.randn((B, len(symbols)), generator=g, dtype=dtype, device="cuda") * 0.25
    src_b[:, :, 0] = q - q.mean(dim=-1, keepdim=True)
    src_b[:, :, 2:5] = torch.randn((B, len(symbols), 3), generator=g, dtype=dtype, device="cuda") * 0.06
    topo = "warn" if dtype is torch.float32 else "reject"
    margin = None if dtype is torch.float32 else 1.0e-10

    mf_warm = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=dtype, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
        topology_ambiguity=topo, topology_margin=margin, warm_start=True,
    )
    mf_cold = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=dtype, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
        topology_ambiguity=topo, topology_margin=margin,
    )
    tol_e = 1e-12 if dtype is torch.float64 else 5e-6
    tol_g = 5e-12 if dtype is torch.float64 else 5e-5

    # Run 4 smooth MD steps + 1 giant jump on member 0 only (while members 1,2 move smoothly!)
    step_dir = 0.008 * torch.randn(pos_b.shape, generator=g, dtype=dtype, device="cuda")
    cur_pos = pos_b.clone()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for step in range(5):
            if step == 4:
                # Member 0 jumps wildly (uniform expansion + shift, staying off f=1 kinks);
                # members 1..2 continue smoothly along the MD trajectory.
                cur_pos = cur_pos + step_dir
                cur_pos[0] = cur_pos[0] * 1.45 + torch.tensor(
                    [3.0, -2.5, 4.0], dtype=dtype, device="cuda"
                )
            elif step > 0:
                cur_pos = cur_pos + step_dir

            pw = cur_pos.clone().requires_grad_(True)
            sw = src_b.clone().requires_grad_(True)
            ew = mf_warm.energy_torch_batch(pw, sw)
            gpw, gsw = torch.autograd.grad(ew.sum(), (pw, sw))

            pc = cur_pos.clone().requires_grad_(True)
            sc = src_b.clone().requires_grad_(True)
            ec = mf_cold.energy_torch_batch(pc, sc)
            gpc, gsc = torch.autograd.grad(ec.sum(), (pc, sc))

            assert float((ew.detach() - ec.detach()).abs().max()) < tol_e
            assert float((gpw - gpc).abs().max()) < tol_g
            assert float((gsw - gsc).abs().max()) < tol_g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("dtype", "sparse"),
    [(torch.float64, False), (torch.float32, False), (torch.float32, True)],
)
def test_cuda_ddpcm_and_smooth_cds_coupled_hvp_exact_parity(
    dtype: torch.dtype, sparse: bool
) -> None:
    """Native CUDA analytical 2nd-order HVP (ddPCM + Smooth-CDS, batched & unbatched) matches dense."""
    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available
    from maple.solvation.nonpolar.smooth_smd_cds import TorchSmoothSMDCDS
    from maple.solvation.surfaces.smooth_sasa_cuda import cuda_smooth_sasa_available

    if not cuda_ddpcm_available() or not cuda_smooth_sasa_available():
        pytest.skip("nvcc native CUDA solvation libraries unavailable")

    symbols, pos0, rad_np, src0 = _make_cluster(
        10, seed=71, dtype=dtype, device="cuda", spacing=1.65
    )
    g = torch.Generator(device="cuda").manual_seed(83)
    pos_b = torch.stack(
        [pos0, pos0 + 0.05 * torch.randn(pos0.shape, generator=g, dtype=dtype, device="cuda")],
        dim=0,
    )
    src_b = torch.stack([src0, src0 * 0.9], dim=0)
    vp = torch.randn(pos_b.shape, generator=g, dtype=dtype, device="cuda") * 0.2
    vs = torch.zeros_like(src_b)
    vs[..., 0] = torch.randn((2, len(symbols)), generator=g, dtype=dtype, device="cuda") * 0.2
    vs[..., 2:5] = torch.randn((2, len(symbols), 3), generator=g, dtype=dtype, device="cuda") * 0.2
    if sparse:
        # Eight ten-atom members exercise the single-warp path. A stationary
        # pair may still have a nonzero charge or dipole tangent at its source.
        pos_b = pos_b.repeat(4, 1, 1)
        src_b = src_b.repeat(4, 1, 1)
        vp = vp.repeat(4, 1, 1)
        vs = vs.repeat(4, 1, 1)
        vp[:6].zero_()
        vs[:6].zero_()
        vp[0, 0, 0] = 1.0
        vs[1, 1, 0] = 1.0
        vs[2, 1, 2] = 1.0
        vs[3, 1, 3] = 1.0
        vs[4, 1, 4] = 1.0
        # Member 5 has an exactly zero tangent; 6 and 7 are fully coupled.
    topo = "warn" if dtype is torch.float32 else "reject"

    dense = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=dtype, device="cuda",
        operator_assembly=("batched-fp32" if dtype is torch.float32 else "device-default"),
        topology_ambiguity=topo,
    )
    mf = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=dtype, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
        topology_ambiguity=topo,
    )
    cds = TorchSmoothSMDCDS(symbols, "water", device="cuda", dtype=dtype)

    tol_h = 1e-11 if dtype is torch.float64 else 2e-4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Batched CUDA HVP
        pm = pos_b.clone().requires_grad_(True)
        sm = src_b.clone().requires_grad_(True)
        em = mf.energy_torch_batch(pm, sm) + cds.energy_torch_batch(pm)
        gpm, gsm = torch.autograd.grad(em.sum(), (pm, sm), create_graph=True)
        hpm, hsm = torch.autograd.grad((gpm * vp).sum() + (gsm * vs).sum(), (pm, sm))

        # Per-member dense reference HVP
        hp_ref, hs_ref = [], []
        for b in range(len(pos_b)):
            pd = pos_b[b].clone().requires_grad_(True)
            sd = src_b[b].clone().requires_grad_(True)
            ed = dense.energy_torch(pd, sd) + cds.energy_torch(pd)
            gpd, gsd = torch.autograd.grad(ed, (pd, sd), create_graph=True)
            hpd, hsd = torch.autograd.grad((gpd * vp[b]).sum() + (gsd * vs[b]).sum(), (pd, sd))
            hp_ref.append(hpd)
            hs_ref.append(hsd)

    assert float((hpm - torch.stack(hp_ref, dim=0)).abs().max()) < tol_h
    assert float((hsm - torch.stack(hs_ref, dim=0)).abs().max()) < tol_h


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_ddpcm_hvp_shared_geometry_keeps_rhs_independent() -> None:
    """Permuting AABB into ABAB disables geometry sharing, not the physics."""
    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available

    if not cuda_ddpcm_available():
        pytest.skip("nvcc native CUDA ddPCM library unavailable")

    # 32 x 32 spheres exercise both paired R_eps products. Within each
    # geometry pair, only one member has a nonzero tangent in the first pair.
    symbols, pos, radii, src = _make_cluster(
        32, seed=131, dtype=torch.float32, device="cuda", spacing=2.35
    )
    model = TorchDDPCM(
        symbols, radii, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=pos.dtype, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint", topology_ambiguity="warn",
    )
    xyz = pos.repeat(32, 1, 1)
    xyz[2::4, 0, 0] += 0.04
    xyz[3::4, 0, 0] += 0.04
    scales = torch.linspace(0.82, 1.18, len(xyz), dtype=pos.dtype, device=pos.device)
    sources = src * scales[:, None, None]
    vp = torch.zeros_like(xyz)
    vs = torch.zeros_like(sources)
    vp[1::4, 1, 2] = 1.0
    vs[2::4, 3, 0] = 1.0
    vp[3::4, 0, 0] = 1.0
    vs[3::4, 4, 2:5] = -0.25

    def hvp(order):
        x = xyz[order].requires_grad_()
        s = sources[order].requires_grad_()
        energy = model.energy_torch_batch(x, s)
        gx, gs = torch.autograd.grad(energy.sum(), (x, s), create_graph=True)
        return torch.autograd.grad((gx * vp[order]).sum() + (gs * vs[order]).sum(), (x, s))

    original = torch.arange(len(xyz), device=pos.device)
    shuffled = original.view(-1, 4)[:, [0, 2, 1, 3]].flatten()
    for paired, separate in zip(hvp(original), hvp(shuffled), strict=True):
        torch.testing.assert_close(paired[shuffled], separate, rtol=0, atol=0)


def test_shared_overlap_table_requires_full_identity_and_capacity() -> None:
    from maple.solvation.continuum import ddpcm_cuda as cuda

    centres = torch.zeros(32, 32, 3, dtype=torch.float32)
    capacity = 32 * 194 * 12
    assert cuda._share_overlap_table(centres, 194, 12, capacity)
    assert not cuda._share_overlap_table(centres, 194, 12, capacity - 1)
    assert not cuda._share_overlap_table(centres.double(), 194, 12, capacity)
    assert not cuda._share_overlap_table(centres, 194, 0, capacity)
    assert not cuda._share_overlap_table(centres[:16], 194, 12, capacity)
    assert not cuda._share_overlap_table(centres, 110, 12, capacity)
    # All adjacent pairs still match, but the whole batch does not.
    centres[2:4, 0, 0] = torch.finfo(centres.dtype).eps
    assert not cuda._share_overlap_table(centres, 194, 12, capacity)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("spacing", [1.65, 2.65])
def test_native_cuda_shared_overlap_preserves_tangent_solves(monkeypatch, spacing) -> None:
    """Compare L and LT with the same inputs, Krylov stopping test and stream."""
    from maple.solvation.continuum import ddpcm_cuda as cuda
    from maple.solvation.continuum import matrix_free_ddpcm as mf

    if not cuda.cuda_ddpcm_available():
        pytest.skip("nvcc native CUDA ddPCM library unavailable")
    symbols, pos, radii, source = _make_cluster(
        32, seed=151, dtype=torch.float32, device="cuda", spacing=spacing
    )
    model = TorchDDPCM(
        symbols, radii, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=pos.dtype, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint", topology_ambiguity="warn",
    )
    checked = []

    def compare(op, *args, **kwargs):
        result = cuda.cuda_linear_solve(op, *args, **kwargs)
        if op in (2, 3):
            centres = args[0]
            scratch = cuda._SCRATCH.get(32, 32, 194, centres.dtype, centres.device)
            if op == 2:
                assert int(scratch["act_cnt"][:32].max()) == 1
            else:
                assert bool(scratch["act_meta"][1]) == (spacing == 1.65)
            # Do not split the batch: GMRES uses a joint convergence check.
            with monkeypatch.context() as patch:
                patch.setattr(cuda, "_share_overlap_table", lambda *unused: False)
                reference = cuda.cuda_linear_solve(op, *args, **kwargs)
            for value, original in zip(result, reference, strict=True):
                torch.testing.assert_close(value, original, rtol=0, atol=0)
            checked.append(op)
        return result

    monkeypatch.setattr(mf, "cuda_linear_solve", compare)
    x = pos.repeat(32, 1, 1).requires_grad_()
    scales = torch.linspace(0.82, 1.18, 32, dtype=x.dtype, device=x.device)
    energy = model.energy_torch_batch(x, source * scales[:, None, None])
    gradient, = torch.autograd.grad(energy.sum(), x, create_graph=True)
    hvp, = torch.autograd.grad(gradient.flatten(1).diagonal().sum(), x)
    assert bool(torch.isfinite(hvp).all())
    assert checked == [2, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_d_offdiag_grad_pair_preserves_both_weighted_gradients() -> None:
    """Exercise independent weights, an empty sphere and the second 128-point tile."""
    from ase.units import Bohr

    from maple.solvation.continuum.ddpcm_triton import (
        triton_d_offdiag_grad,
        triton_d_offdiag_grad_pair,
        triton_ddpcm_available,
    )
    from maple.solvation.continuum.matrix_free_ddpcm import _torch_d_offdiag_matvec

    if not triton_ddpcm_available():
        pytest.skip("Triton unavailable")
    symbols, pos, radii_np, _ = _make_cluster(
        4, seed=139, dtype=torch.float32, device="cuda", spacing=4.0
    )
    model = TorchDDPCM(
        symbols, radii_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=pos.dtype, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint", topology_ambiguity="warn",
    )
    radii = model._cached_tensors[0]
    assert model._grid_tensors is not None
    directions = model._grid_tensors[0]
    rng = torch.Generator(device="cuda").manual_seed(149)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, device=pos.device, dtype=pos.dtype)

    centres = pos / Bohr + 0.02 * sample(16, 4, 3)
    points = torch.arange(194, device=pos.device, dtype=torch.int32).expand(16, 4, -1)
    exposed = torch.ones_like(points, dtype=torch.bool)
    exposed[:, 2, ::3] = False
    exposed[:, 3] = False
    indices = torch.where(exposed, points, 194).sort(-1).values
    counts = exposed.sum(-1, dtype=torch.int32)
    w1, w2 = 0.03 * sample(2, 16, 4, 194) * exposed
    w1[:, 0] = 0
    w2[:, 1] = 0
    v1, v2 = 0.04 * sample(2, 16, 4, 36)
    paired = triton_d_offdiag_grad_pair(
        centres, radii, directions, w1, v1, w2, v2, 5, indices, counts,
    )
    for result, weight, coeff in zip(paired, (w1, w2), (v1, v2), strict=True):
        separate = triton_d_offdiag_grad(
            centres, radii, directions, weight, coeff, 5, _native_cuda_hvp=True
        )
        # Differentiate the field itself, independently of the shift matrices.
        x = centres.double().requires_grad_()
        field = _torch_d_offdiag_matvec(
            x, radii.double(), directions.double(), exposed, coeff.double(), 5
        )
        oracle, = torch.autograd.grad((field * weight.double()).sum(), x)
        torch.testing.assert_close(result, separate, rtol=1.2e-7, atol=1e-10)
        torch.testing.assert_close(result.double(), oracle, rtol=2e-5, atol=2e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_point_source_vjp_matches_independent_torch_reference() -> None:
    """The compact native VJP preserves geometry, monopole and dipole gradients."""
    from maple.solvation.continuum.ddpcm_cuda import (
        cuda_ddpcm_available,
        cuda_point_source_bwd,
    )
    from maple.solvation.continuum.matrix_free_ddpcm import (
        _solve_primal_state,
        _source_to_charges_dipoles_psi,
        _torch_point_source_bwd,
    )

    if not cuda_ddpcm_available():
        pytest.skip("nvcc native CUDA ddPCM library unavailable")

    symbols, pos0, rad_np, src0 = _make_cluster(
        10, seed=109, dtype=torch.float32, device="cuda", spacing=1.65
    )
    generator = torch.Generator(device="cuda").manual_seed(113)
    positions = pos0 + 0.025 * torch.randn(
        (8, *pos0.shape), generator=generator, device=pos0.device, dtype=pos0.dtype
    )
    sources = src0 * torch.linspace(0.82, 1.1, 8, device=src0.device, dtype=src0.dtype)[:, None, None]
    sources[2, :, 0] = 0.0
    sources[3, :, 2:5] = 0.0

    model = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=torch.float32, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint", topology_ambiguity="warn",
    )
    radii, _, single_scale, double_scale, _ = model._cached_tensors
    assert model._grid_tensors is not None
    directions, weights, design = model._grid_tensors
    state = _solve_primal_state(
        positions, sources, radii=radii, directions=directions, weights=weights, design=design,
        single_scale=single_scale, double_scale=double_scale, lmax=model._lmax, eta=model._eta,
        dielectric=model._dielectric, solve_tol=model._solve_residual_tolerance,
        topology_margin=model._topology_margin, topology_ambiguity=model._topology_ambiguity,
        topology_callback=model._topology_gate_matrix_free, limit_bytes=model._max_dense_bytes,
    )
    assert state.use_cuda
    assert state.flat_xyz is not None and state.flat_atom is not None
    assert state.flat_p is not None and state.flat_cnt is not None
    assert state.exp_idx is not None and state.n_exp is not None
    charges, dipoles, _ = _source_to_charges_dipoles_psi(state.source, state.radii, state.lmax)
    tangent_weights = state.ui * torch.randn(
        state.ui.shape, generator=generator, dtype=state.ui.dtype, device=state.ui.device
    )
    tangent_weights[0].zero_()
    tangent_weights[1, :, ::2] = 0.0

    args = (state.centres, state.radii, state.directions, charges, dipoles, tangent_weights)
    grid = (state.flat_xyz, state.flat_atom, state.flat_p, state.flat_cnt, state.exp_idx, state.n_exp)
    expected = _torch_point_source_bwd(*args)
    actual = cuda_point_source_bwd(*args, *grid)
    replay = cuda_point_source_bwd(*args, *grid)
    for observed, repeated, reference in zip(actual, replay, expected, strict=True):
        assert bool(torch.isfinite(observed).all())
        torch.testing.assert_close(observed, repeated, rtol=0, atol=0)
        torch.testing.assert_close(observed, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_ddpcm_nonoverlapping_spheres_hvp_exact_parity() -> None:
    """Native CUDA ddPCM K=0 (zero sphere overlap) handles E, F, S and HVP identically to dense."""
    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available

    if not cuda_ddpcm_available():
        pytest.skip("nvcc native CUDA ddPCM library unavailable")

    symbols, pos, rad_np, src = _make_cluster(
        4, seed=91, dtype=torch.float64, device="cuda", spacing=8.0
    )
    g = torch.Generator(device="cuda").manual_seed(97)
    vp = torch.randn(pos.shape, generator=g, dtype=torch.float64, device="cuda") * 0.2
    vs = torch.zeros_like(src)
    vs[:, 0] = torch.randn((4,), generator=g, dtype=torch.float64, device="cuda") * 0.2
    vs[:, 2:5] = torch.randn((4, 3), generator=g, dtype=torch.float64, device="cuda") * 0.2

    dense = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=torch.float64, device="cuda",
    )
    mf = TorchDDPCM(
        symbols, rad_np, dielectric=78.3553, lmax=5, n_lebedev=194, eta=0.1,
        dtype=torch.float64, device="cuda", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
    )

    pd = pos.clone().requires_grad_(True)
    sd = src.clone().requires_grad_(True)
    ed = dense.energy_torch(pd, sd)
    gpd, gsd = torch.autograd.grad(ed, (pd, sd), create_graph=True)
    hpd, hsd = torch.autograd.grad((gpd * vp).sum() + (gsd * vs).sum(), (pd, sd))

    pm = pos.clone().requires_grad_(True)
    sm = src.clone().requires_grad_(True)
    em = mf.energy_torch(pm, sm)
    gpm, gsm = torch.autograd.grad(em, (pm, sm), create_graph=True)
    hpm, hsm = torch.autograd.grad((gpm * vp).sum() + (gsm * vs).sum(), (pm, sm))

    assert abs(float((em - ed).detach())) < 1e-12
    assert float((gpm - gpd.detach()).abs().max()) < 1e-12
    assert float((hpm - hpd).abs().max()) < 1e-11
    assert float((hsm - hsd).abs().max()) < 1e-11


def test_warm_start_is_explicit_opt_in_and_part_of_the_configuration() -> None:
    symbols, _pos, rad_np, _src = _make_cluster(4, seed=31, dtype=torch.float64, device="cpu", spacing=2.2)
    common = dict(
        dielectric=78.3553, dtype=torch.float64, operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint",
    )
    cold = TorchDDPCM(symbols, rad_np, **common)
    warm = TorchDDPCM(symbols, rad_np, warm_start=True, **common)
    assert cold._mf_warm_cache is None
    assert "krylov_initial_guess" not in cold.numerical_policy
    assert warm.numerical_policy["krylov_initial_guess"] == "two-step-trajectory-warm-start"
    assert warm.configuration_sha256() != cold.configuration_sha256()
    with pytest.raises(ValueError, match="matrix-free"):
        TorchDDPCM(symbols, rad_np, dielectric=78.3553, warm_start=True)


@pytest.mark.parametrize("weight", [0.0, 1.e-18, -0.7])
def test_matrix_free_energy_weight_mixed_derivative(weight):
    """d/dw grad(w E) = grad(E), including at w=0 and below the solve tolerance."""
    symbols, pos, radii, src = _make_cluster(3, seed=19, spacing=2.2)
    mf = TorchDDPCM(symbols, radii, dielectric=78.3553, dtype=pos.dtype,
                    operator_assembly="matrix-free", stability_check="residual-certified",
                    memory_policy="adjoint")
    pos.requires_grad_()
    src.requires_grad_()
    energy = mf.energy_torch(pos, src)
    ref = torch.autograd.grad(energy, (pos, src), retain_graph=True)
    w = torch.tensor(weight, dtype=pos.dtype, requires_grad=True)
    grads = torch.autograd.grad(w * energy, (pos, src), create_graph=True)
    directions = tuple(torch.cos(torch.arange(g.numel(), dtype=g.dtype)).reshape_as(g)
                       for g in grads)
    mixed, = torch.autograd.grad(grads, w, grad_outputs=directions)
    expected = (ref[0] * directions[0]).sum() + (ref[1] * directions[1]).sum()
    assert abs(expected.item()) > 1.e-3
    torch.testing.assert_close(mixed, expected, atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize("policy", ["full-spectrum-svd", "guarded-lu-power-estimate"])
def test_matrix_free_rejects_unexecuted_stability_check(policy):
    symbols, _, radii, _ = _make_cluster(3)
    with pytest.raises(ValueError, match="residual-certified"):
        TorchDDPCM(symbols, radii, dielectric=78.3553, operator_assembly="matrix-free",
                   stability_check=policy, memory_policy="adjoint")


def test_matrix_free_receipt_identifies_cpu_backend():
    symbols, pos, radii, src = _make_cluster(3, spacing=2.2)
    mf = TorchDDPCM(symbols, radii, dielectric=78.3553, dtype=pos.dtype,
                    operator_assembly="matrix-free", stability_check="residual-certified",
                    memory_policy="adjoint")
    receipt = mf.diagnostics(pos, src)["execution_receipt"]
    assert isinstance(receipt, dict)
    assert receipt["operator_assembly"] == "matrix-free-torch-krylov-v1"


def test_cuda_ddpcm_build_error_is_not_silently_treated_as_unavailable(monkeypatch):
    from maple.solvation.continuum import ddpcm_cuda

    def broken():
        raise RuntimeError("compiler error")

    monkeypatch.setattr(ddpcm_cuda, "_load_cuda_lib", broken)
    with pytest.raises(RuntimeError, match="compiler error"):
        ddpcm_cuda.cuda_ddpcm_available()


@pytest.mark.parametrize(
    "name,invalid,error,match",
    [
        ("source", torch.zeros((2, 8), dtype=torch.float16), TypeError, "float32 or float64"),
        ("positions", torch.zeros((2, 3), dtype=torch.bfloat16), TypeError, "float32 or float64"),
        ("weights", torch.zeros(6, dtype=torch.float64), TypeError, "dtype"),
        ("radii", torch.zeros(2, device="meta"), ValueError, "device"),
        ("source", torch.zeros((3, 8)), ValueError, "source shape"),
        ("design", torch.zeros((6, 3)), ValueError, "design shape"),
        ("directions", torch.empty((0, 3)), ValueError, "directions"),
        ("positions", torch.empty((0, 2, 3)), ValueError, "positions"),
        ("eta", np.nan, ValueError, "eta"),
        ("dielectric", 1.0, ValueError, "dielectric"),
        ("solve_tol", -1.0, ValueError, "solve_residual_tolerance"),
        ("topology_margin", 0.0, ValueError, "topology_margin"),
        ("topology_ambiguity", "ignore", ValueError, "topology_ambiguity"),
    ],
)
def test_matrix_free_invalid_inputs_fail_before_dispatch(monkeypatch, name, invalid, error, match):
    from maple.solvation.continuum import matrix_free_ddpcm as mf

    def unexpected(*args, **kwargs):
        pytest.fail("invalid tensors reached the solver")

    monkeypatch.setattr(mf._MatrixFreeDDPCMFunction, "apply", unexpected)
    inputs = dict(
        positions=torch.zeros((2, 3)), source=torch.zeros((2, 8)),
        radii=torch.ones(2), directions=torch.zeros((6, 3)),
        weights=torch.ones(6), design=torch.zeros((6, 4)),
        single_scale=torch.ones(4), double_scale=torch.ones(4),
        lmax=1, eta=0.1, dielectric=78.3553, solve_tol=1.e-8,
        topology_margin=1.e-6, topology_ambiguity="reject",
    )
    inputs[name] = invalid
    with pytest.raises(error, match=match):
        mf.matrix_free_ddpcm_energy(**inputs)


def test_matrix_free_same_named_custom_topology_callback_is_not_native_trusted():
    from maple.solvation.continuum import matrix_free_ddpcm as mf

    def _topology_gate_matrix_free(*args):
        raise AssertionError("custom callback should be reached by the non-native path")

    assert not mf._is_builtin_topology_callback(_topology_gate_matrix_free)


@pytest.mark.parametrize("kind", ["ddpcm", "sasa"])
def test_native_cuda_selects_arch_for_requested_device_without_launch(kind, monkeypatch, tmp_path):
    from maple.solvation.continuum import ddpcm_cuda
    from maple.solvation.surfaces import smooth_sasa_cuda

    module = ddpcm_cuda if kind == "ddpcm" else smooth_sasa_cuda
    source = tmp_path / module._CU_PATH.name
    source.write_text("// test only")
    monkeypatch.setattr(module, "_CU_PATH", source)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("MAPLE_NVCC", str(source))
    monkeypatch.delenv("MAPLE_DISABLE_CUDA_" + kind.upper(), raising=False)
    seen = []

    def capture_arch(index):
        seen.append(index)
        raise RuntimeError("stop before compile")

    monkeypatch.setattr(torch.cuda, "get_device_capability", capture_arch)
    for index in (3, 0):
        with pytest.raises(RuntimeError, match="stop before compile"):
            module._load_cuda_lib(torch.device("cuda", index))
    assert seen == [3, 0]


@pytest.mark.parametrize("kind", ["ddpcm", "sasa"])
def test_native_entry_guards_device_and_restores_it_on_failure(kind, monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import Mock
    from maple.solvation.continuum import ddpcm_cuda
    from maple.solvation.surfaces import smooth_sasa_cuda

    module = ddpcm_cuda if kind == "ddpcm" else smooth_sasa_cuda
    invoke = (
        ddpcm_cuda.cuda_build_overlap_tables if kind == "ddpcm"
        else smooth_sasa_cuda.cuda_sasa_neighbour_table
    )
    original = torch.device("cuda:0")
    current = [original]
    target = torch.device("cuda:1")
    tensor = Mock(spec=torch.Tensor, device=target, dtype=torch.float32, is_cuda=True)

    @contextmanager
    def guard(device):
        current.append(device)
        try:
            yield
        finally:
            current.pop()

    def before_launch():
        assert current[-1] == target
        raise RuntimeError("stop before launch")

    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(module, "_load_cuda_lib", before_launch)
    with pytest.raises(RuntimeError, match="stop before launch"):
        invoke(tensor, tensor, 0.1)
    assert current == [original]


def test_ddpcm_scratch_is_private_to_thread_and_stream(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from maple.solvation.continuum.ddpcm_cuda import _CudaScratchPool

    pool = _CudaScratchPool()
    stream = SimpleNamespace(cuda_stream=11)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)

    def get():
        return pool.get(1, 2, 194, torch.float32, torch.device("cpu"))["V"]

    first = get()
    assert get() is first
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(get).result() is not first
    stream.cuda_stream = 12
    assert get() is not first


def test_matrix_free_budget_checks_actual_overlap_before_partition(monkeypatch):
    from maple.solvation.continuum import matrix_free_ddpcm

    symbols, pos, radii, src = _make_cluster(30, seed=51, spacing=0.32)
    budget = matrix_free_resource_bytes(30, 5, 194, 1, 8)[1]
    mf = TorchDDPCM(symbols, radii, dielectric=78.3553, dtype=pos.dtype,
                    operator_assembly="matrix-free", stability_check="residual-certified",
                    memory_policy="adjoint", max_dense_bytes=budget)

    def unexpected(*args, **kwargs):
        pytest.fail("allocated the overlap partition despite exceeding the byte budget")

    monkeypatch.setattr(matrix_free_ddpcm, "_overlap_partition", unexpected)
    with pytest.raises(MemoryError, match="overlap"):
        mf.energy_torch(pos, src)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_ddpcm_concurrent_streams_match_serial():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available

    if not cuda_ddpcm_available():
        pytest.skip("native ddPCM unavailable")
    cases = [_make_cluster(n, seed=n, device="cuda", spacing=2.2) for n in (4, 7)]
    models = [
        TorchDDPCM(symbols, radii, dielectric=78.3553, dtype=pos.dtype, device="cuda",
                   operator_assembly="matrix-free", stability_check="residual-certified",
                   memory_policy="adjoint")
        for symbols, pos, radii, _ in cases
    ]

    def evaluate(index):
        _, pos, _, src = cases[index]
        x = pos.detach().requires_grad_()
        e = models[index].energy_torch(x, src)
        g, = torch.autograd.grad(e, x, create_graph=True)
        hv, = torch.autograd.grad(g, x, grad_outputs=pos)
        return torch.cat((e.reshape(1), g.flatten(), hv.flatten())).detach().cpu()

    reference = [evaluate(i) for i in range(2)]
    barrier = Barrier(2, timeout=30)

    def worker(i):
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(3):
                barrier.wait()
                torch.testing.assert_close(evaluate(i), reference[i], atol=1e-9, rtol=1e-9)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(worker, range(2)))


def test_matrix_free_second_reverse_respects_byte_limit():
    symbols, pos, radii, src = _make_cluster(3, seed=22, spacing=2.0)
    first = matrix_free_resource_bytes(3, 5, 194, 1, 8)[1]
    mf = TorchDDPCM(symbols, radii, dielectric=78.3553, dtype=pos.dtype,
                    operator_assembly="matrix-free", stability_check="residual-certified",
                    memory_policy="adjoint", max_dense_bytes=first)
    pos.requires_grad_()
    g, = torch.autograd.grad(mf.energy_torch(pos, src), pos, create_graph=True)
    with pytest.raises(MemoryError, match="overlap"):
        torch.autograd.grad(g, pos, grad_outputs=pos.detach())
