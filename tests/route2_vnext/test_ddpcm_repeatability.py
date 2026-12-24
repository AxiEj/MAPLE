"""Native CUDA ddPCM must not depend on block scheduling order."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_overlap_union_has_canonical_forward_and_transpose_order():
    from maple.solvation.continuum.ddpcm_cuda import cuda_build_overlap_tables, cuda_ddpcm_available
    from maple.solvation.continuum.matrix_free_ddpcm import _OVERLAP_SAFETY_BOHR

    if not cuda_ddpcm_available():
        pytest.skip("native CUDA ddPCM is unavailable")
    # Cross a full 256-thread tile, with two unequal member graphs. The
    # asymmetric radius extension makes forward and reverse tables distinct.
    n = 271
    rng = np.random.default_rng(20261218)
    grid = np.indices((7, 7, 7)).reshape(3, -1).T[:n]
    xyz = grid * 2.6 + rng.uniform(-0.22, 0.22, (n, 3))
    x = torch.tensor(xyz, dtype=torch.float32, device="cuda:0")
    radii = torch.tensor(rng.uniform(1.25, 1.85, n), dtype=x.dtype, device=x.device)
    centres = torch.stack((x, 0.91 * x))
    cutoff = radii[:, None] + 1.05 * radii[None, :] + _OVERLAP_SAFETY_BOHR
    squared = (centres[:, :, None] - centres[:, None, :]).square().sum(-1)
    mask = (squared < cutoff.square()).any(0)
    mask.fill_diagonal_(False)
    assert not torch.equal(mask, mask.T)
    expected = []
    for adjacent in (mask, mask.T):
        width = int(adjacent.sum(1).max())
        atom = torch.arange(n, device=x.device).expand(n, -1)
        indices = torch.where(adjacent, atom, n).sort(1).values[:, :width]
        valid = indices < n
        expected.extend((torch.where(valid, indices, 0), valid, width))
    for _ in range(8):
        observed = cuda_build_overlap_tables(centres, radii, 0.1, _OVERLAP_SAFETY_BOHR)
        for actual, reference in zip(observed, expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("atom_count", [9, 60, 113, 114])
def test_native_cuda_cold_states_repeat_bitwise(atom_count: int) -> None:
    from maple.solvation.continuum.ddpcm_cuda import cuda_ddpcm_available
    from maple.solvation.continuum.torch_ddpcm import TorchDDPCM

    if not cuda_ddpcm_available():
        pytest.skip("native CUDA ddPCM is unavailable")
    # 36 coefficients per atom: 113 and 114 straddle the 4096-entry
    # Arnoldi launch boundary; neither length is a multiple of a warp.
    rng = np.random.default_rng(20261218 + atom_count)
    side = int(np.ceil(atom_count ** (1 / 3)))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:atom_count]
    positions = grid * 2.2 + rng.uniform(-0.08, 0.08, (atom_count, 3))
    radii = rng.uniform(1.35, 1.75, atom_count)
    source = np.zeros((atom_count, 8))
    source[:, 0] = rng.normal(0, 0.2, atom_count)
    source[:, 0] -= source[:, 0].mean()
    source[:, 2:5] = rng.normal(0, 0.03, (atom_count, 3))
    symbols = tuple("C" for _ in range(atom_count))
    observed = []
    for _ in range(8):
        model = TorchDDPCM(
            symbols, radii, dielectric=78.3553, lmax=5, n_lebedev=194,
            eta=0.1, dtype=torch.float32, device="cuda:0",
            operator_assembly="matrix-free", stability_check="residual-certified",
            memory_policy="adjoint", topology_ambiguity="warn",
        )
        pos = torch.tensor(positions, dtype=torch.float32, device="cuda:0", requires_grad=True)
        src = torch.tensor(source, dtype=torch.float32, device="cuda:0", requires_grad=True)
        energy = model.energy_torch(pos, src)
        grad_pos, grad_src = torch.autograd.grad(energy, (pos, src))
        torch.cuda.synchronize()
        observed.append((energy.detach().cpu(), grad_pos.cpu(), grad_src.cpu()))
        del model, pos, src, energy, grad_pos, grad_src
        torch.cuda.empty_cache()
    reference = observed[0]
    for result in observed[1:]:
        for actual, expected in zip(result, reference, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_arnoldi_zero_extension_preserves_krylov_basis():
    """Adding an isolated zero RHS block crosses the launch boundary without changing L."""
    from maple.solvation.continuum import ddpcm_cuda as cuda
    from maple.solvation.continuum.torch_ddpcm import TorchDDPCM

    if not cuda.cuda_ddpcm_available():
        pytest.skip("native CUDA ddPCM is unavailable")
    model = TorchDDPCM(
        ("C",) * 114, np.full(114, 1.55), dielectric=78.3553, lmax=5, n_lebedev=194,
        eta=0.1, dtype=torch.float32, device="cuda:0", operator_assembly="matrix-free",
        stability_check="residual-certified", memory_policy="adjoint", topology_ambiguity="warn",
    )
    radii, _, single, double, _ = model._cached_tensors
    assert model._grid_tensors is not None
    directions, weights, design = model._grid_tensors
    # Units here are bohr. The last sphere cannot overlap any of the first 113.
    grid = np.indices((5, 5, 5)).reshape(3, -1).T[:114] * 4.8
    grid[-1] = 100.0
    centres = torch.tensor(grid, device=radii.device, dtype=radii.dtype).unsqueeze(0)
    gen = torch.Generator(device=radii.device).manual_seed(231)
    rhs = torch.randn(1, 114, 36, generator=gen, dtype=radii.dtype, device=radii.device)
    rhs[:, -1] = 0

    def solve(n):
        # The extra block contributes only zero terms in the original lane order.
        xyz = centres[:, :n]
        idx, valid, _, _, _, _ = cuda.cuda_build_overlap_tables(xyz, radii[:n], model._eta)
        if n == 114:
            assert not valid[-1].any()
        data = cuda.cuda_primal_solve(
            xyz, radii[:n], directions, weights, design, single, double,
            torch.zeros_like(xyz[..., 0]), torch.zeros_like(xyz), idx, valid,
            eta=model._eta, dielectric=model._dielectric, solve_tol=model._solve_residual_tolerance,
            topo_margin=model._topology_margin, check_topo=True,
        )
        scratch = cuda._SCRATCH.get(1, n, 194, radii.dtype, radii.device)
        scratch["V"].zero_()
        x, residual = cuda.cuda_linear_solve(
            2, xyz, radii[:n], directions, weights, design, single, double,
            idx, valid, data["ui"], data["inv_norm"], data["exp_idx"],
            data["n_exp"], data["flat_xyz"], data["flat_atom"], data["flat_off"],
            data["flat_cnt"], data["d_diag"], data["lu_f"], data["lu_p"], rhs[:, :n],
            eta=model._eta, dielectric=model._dielectric, tol=1e-6,
        )
        basis = scratch["V"][:41 * n * 36].view(41, n, 36)[:, :113].clone()
        assert torch.isfinite(basis).all() and basis[1].abs().max() > 0
        return x[:, :113], residual, basis

    for fused, parallel in zip(solve(113), solve(114), strict=True):
        torch.testing.assert_close(parallel, fused, rtol=0, atol=0)
