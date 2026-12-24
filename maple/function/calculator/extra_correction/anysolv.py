"""AnySolv solvation correction for additive composition with a gas-phase MLIP.

    E_total = E_gas + dE_AnySolv,   F_total = F_gas + dF_AnySolv,   H_total = H_gas + dH_AnySolv

dE_AnySolv is AnySolv's geometry-level correction (E_solv - E_gas of its own
model), not an absolute solvation free energy. The correction uses the pinned
AnySolv quaternion FP32 source (revision ANYSOLV_SOURCE_REVISION; every file is
checked against ANYSOLV_SOURCE_SHA256) and the MoE checkpoint model_moe.pt
(ANYSOLV_CHECKPOINT_SHA256). The model runs in FP32 with TF32 disabled
unless tf32=true is requested (opt-in, see _matmul_precision).
Energies, forces and Hessians are widened to float64 before the eV -> Hartree
conversion so that the gas + correction sum keeps the gas energy's precision
(FP32 storage of a total between 2048 and 4096 Ha, e.g. 2177 Ha for a 74-atom
glycoside, has a ULP of 2.4e-4 Ha, 0.15 kcal/mol).

This is an explicit, experimental combination: no gas-model/correction pair
has been chemically validated by MAPLE. Non-periodic systems only.

Process-level side effects: the pinned tree is imported as the top-level
package ``anysolv`` (a different ``anysolv`` already imported is refused), the
general model is cached per (source, checkpoint SHA256, device), and each
evaluation sets and restores the process-global TF32 flags. MAPLE serializes
these evaluations, including retries, to protect shared model and precision
state. External code changing PyTorch precision must not run concurrently.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
import time
from functools import lru_cache
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

EV_PER_HARTREE = 27.211386245988
ANYSOLV_CHECKPOINT_SHA256 = "77b7d883ac1a01fc13d78b8cf5530e5709af679e6fbdec53cb086ae0a90bd251"
ANYSOLV_SOURCE_REVISION = "a4fa252e9030e8b58f034d5af5b66f04d292fe7d"
ANYSOLV_SOURCE_SHA256 = {
    "LICENSE": "8e329a100b25a4caaa2db75bdbe7ba494d7b61673470a666b87745eb808d287a",
    "__init__.py": "93ec85c99be8dad866be3358b74883e16e9da2f332d780030766c149fc48d481",
    "_backbone/Jd.pt": "b4059c45be246dcb6c49c545670b65c56550eb0c2e7a9c92b4b50a92d370dbe2",
    "_backbone/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "_backbone/_compat/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "_backbone/_compat/base.py": "a75384cf0bed5071fe5e90ad82a448e95eae6c642b18506f9d15930fa52a757c",
    "_backbone/_compat/gp_utils.py": "752f6f6387ed9ac4a083541c0987a4e8c1bbef890f6a3d74e7003fa7905f8502",
    "_backbone/_compat/graph_compute.py": "b26913eb60ffa3e66edfa5e01a879cf70d1bbe5a6861f264ec77aaffb47167fa",
    "_backbone/_compat/inference.py": "0a4a76703335da244ef3b69d23549aae2283d4e7d297ce522bdf3d1966ec5698",
    "_backbone/_compat/registry.py": "ea5ec900e00dea55abcb919d00180e5d9fd47eeca12504de44fd0783e34efc7e",
    "_backbone/_compat/utils.py": "242527e1fe7de71090fb9fc051ae52e1b07dfa1a7359616c1957b5393586a6a5",
    "_backbone/common/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "_backbone/common/quaternion/LICENSE": "da6d3703ed11cbe42bd212c725957c98da23cbff1998c05fa4b3d976d1a58e93",
    "_backbone/common/quaternion/UPSTREAM.md": "637b260cae333b6a381aff02a9c5352e068d4855471157bbac2a0b2cd4c64cd6",
    "_backbone/common/quaternion/__init__.py": "970f0661b4c0e6080c7e5606f7b974121730f1d53218d76615346d1812b7fd3b",
    "_backbone/common/quaternion/quaternion_utils.py": "f614dcd655c209f5f4b412d77abb9313409dbdeb8dea798fe46fb74d028cc77f",
    "_backbone/common/quaternion/quaternion_wigner_utils.py": "5c21bfd4348e70c7e6ec9960f0432940ad933cd9232abada811f5386fa6e3a0d",
    "_backbone/common/quaternion/wigner_d_coefficients.pt": "f431b4f95162bdc6f69460db46ae9c386103c9289adcc348016918921dfdacf7",
    "_backbone/common/quaternion/wigner_d_custom_kernels.py": "a861802877dce4e391b9f9c1e8250e4f73bec3c2b138dda2c28d44f7a8165b32",
    "_backbone/common/quaternion/wigner_d_hybrid.py": "7c1214971bc5a8cec8d901fca896fdb8b16c4a08fdc4797dac68794f657c9759",
    "_backbone/common/rotation.py": "eea376121696bad26ba045d253197c73ab1429ff41c24a9b28f8747858a149f4",
    "_backbone/common/so3.py": "a73c2910c9ec5ee3c953e641f5e372b44d8a77ce68361a182d00eb2b4f4200d2",
    "_backbone/escn_md.py": "eeea9fde2cef2f5d70a50fdff2e0cc13dad1d6df2474923b925797bf8aca268c",
    "_backbone/escn_md_block.py": "84d9ba1218d50eb1cb3eed53cb6ee19ec59bda27ad2ee298fbd6ef49a0edeec0",
    "_backbone/escn_moe.py": "ff0a053805f1100977476ab8ddba8100b7f21e3e2bf8352145d37f562defd220",
    "_backbone/nn/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "_backbone/nn/activation.py": "b2a1ae6f08f5c6e04eb48c560b212c20d0101129e803f61985a8911cdeb5dd65",
    "_backbone/nn/embedding.py": "78f541c1fa2731f72bd4df416a4f9875b2c7f16757b86c1374fa1a2eb8c099bf",
    "_backbone/nn/execution_backends.py": "de1776fe51fd6deab77b92d77f633bc6bf7b92d9f7924cd23ce0e378e8c77fdf",
    "_backbone/nn/layer_norm.py": "6c6178b87945287ce95f9f2d12af899a50262509f07779713bb0ff5780b63ed7",
    "_backbone/nn/mole.py": "41bed38865f0b42476e3d4ccdb93f3d2f865883a32f911bbced45c7568e96fd7",
    "_backbone/nn/mole_utils.py": "fbea03ff90d9dc8b1625aad61cfbf5241139a576114eccb5637216d8fcddfd02",
    "_backbone/nn/radial.py": "c75e8b401b6110b872515d397c6fdf4f47cbb209ba6be612894c224d729ac092",
    "_backbone/nn/so2_layers.py": "fd8d0c8cdac8cfb6ad1d486663caa76d2e44a027fe9d956e7f48b0f579042255",
    "_backbone/nn/so3_layers.py": "dbb656b749175b5f7cfb3d0d751004a22fc7ce15961e3199a6cf4f3a57a492e1",
    "_backbone/nn/unified_radial.py": "45de4b13c063732664935bc9e77640b3d6beac2f4a9510fb85520931b95c89cb",
    "_backbone/outputs.py": "6d494873eb4e6aa563c19300bd569fd20c2a0c5cad3357521c2ba38fe732a3b4",
    "_backbone/triton/__init__.py": "827bbbf7f0a02be15a0496c26c7f9cdfe30d0c9546a84dd47c5cbd2ca5a3a72d",
    "_backbone/triton/constants.py": "8b978ed67c08e0f3ac2190dcdfc1678a65b60febef9c7c439affa9fce2b42c97",
    "_backbone/triton/custom_ops.py": "c4d9695158ef2def9464ef12eb82be13cdc4ca156251f0769092ebbb38eed191",
    "_backbone/triton/kernels.py": "9e64d1de476a5118ce44820f6d3e961790ce41d151feef5252c136db0129fb86",
    "_backbone/triton/node_to_edge_wigner_permute.py": "6732824a988a13187b38f30e2f9429a5dcbe1e02a5376feb0281c469df7b60ed",
    "_backbone/triton/permute_wigner_inv_edge_to_node.py": "5df1c26683c6b6689acf65894d436e064766c1254ab1c3b29fb6c6930d079917",
    "_const/grid_mats.pt": "35411a01d3fb6ec5b9a690c2b664afcb979634f6f64130c5e5b767b18ca19622",
    "_const/solvent_descriptors.json": "21fc32459bea59b64441da1af2da4a0dab6ae3509920eea84bb3f16a555f3bec",
    "data.py": "230310d321ccaccad92933e8eb8d04471591346802ae2e7f2cd3526ad489120d",
    "model.py": "de24d2e578ea0fb1823253e7f9e95764b99d308613c55990574fe72cf962e945",
    "predict.py": "e3ece22aa323c8b1165dbe588c8340735e0bc9be4ebe2a7276349bd691c4a0fc",
    "pyproject.toml": "a3586df6d2f3625056785b4c3bf117b0e61391b8f86827ac364730ffcdc40047",
    "solvent.py": "301111cf396a674b615fa0ec5aec87219ca381210c99c44d78964e807f00e595",
}

_MODELS: dict = {}
_LOCK = threading.RLock()
SUPPORTED_ANYSOLV_EXECUTION_MODES = ("general", "fast_pt_fp32", "fast_gpu_fp32")


@contextmanager
def _model_access():
    # TF32 is process-wide, even for different models. A batch or an OOM
    # fallback can re-enter the single-structure path on the owning thread.
    with _LOCK:
        yield


def clear_model_cache() -> None:
    with _LOCK:
        _MODELS.clear()


def _sha256(path: Path) -> str:
    """Reuse hashes for stable files, not just stable pathnames."""
    path = Path(path)
    stat = path.stat()
    # WSL can assign identical ctime/mtime to same-tick in-place writes.
    # Never cache a file still within the filesystem timestamp window.
    if time.time_ns() - stat.st_ctime_ns < 1_000_000_000:
        return _hash_contents(path)
    return _stable_digest(path, stat.st_dev, stat.st_ino, stat.st_size,
                          stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=256)
def _stable_digest(path: Path, *identity: int) -> str:
    return _hash_contents(path)


def _hash_contents(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_source(root: Path) -> None:
    for relative, expected in ANYSOLV_SOURCE_SHA256.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Pinned AnySolv source file is missing: {path}")
        if _sha256(path) != expected:
            raise ValueError(
                f"AnySolv source file {relative} does not match revision "
                f"{ANYSOLV_SOURCE_REVISION[:8]}; source_root must be that exact checkout."
            )


def _validate_assets(root: Path, checkpoint: Path) -> None:
    _validate_source(root)
    actual = _sha256(checkpoint)
    if actual != ANYSOLV_CHECKPOINT_SHA256:
        raise ValueError(
            f"AnySolv checkpoint SHA256 {actual} does not match {ANYSOLV_CHECKPOINT_SHA256}."
        )


def _general_model(package, key, checkpoint, device):
    if key not in _MODELS:
        _MODELS[key] = package.load_model(
            checkpoint, device=device, dtype=torch.float32,
            inference_settings=package.InferenceSettings(),
        )
    return _MODELS[key]


def _import_source(root: Path):
    module = sys.modules.get("anysolv")
    if module is None:
        spec = importlib.util.spec_from_file_location(
            "anysolv", root / "__init__.py", submodule_search_locations=[str(root)]
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import AnySolv from {root}.")
        module = importlib.util.module_from_spec(spec)
        sys.modules["anysolv"] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            for name in tuple(sys.modules):
                if name == "anysolv" or name.startswith("anysolv."):
                    sys.modules.pop(name, None)
            raise
    location = getattr(module, "__file__", None)
    if not location or Path(location).resolve().parent != root:
        raise ImportError(
            f"An AnySolv package from {location!r} is already "
            f"imported; expected the pinned source {root}."
        )
    return module


@contextmanager
def _matmul_precision(tf32: bool = False):
    """FP32 matmuls with TF32 off (reference) or on, for one evaluation; caller state restored.

    TF32 rounds matmul inputs to a 10-bit mantissa on Ampere and newer GPUs and
    has no effect on CPU. Measured on (2R)-eriocitrin conformer 12 (RTX 4060):
    dE +0.0011 kcal/mol, max|dF| 1.1e-5 Ha/A, Gcorr +0.001 kcal/mol, GPU kernel
    time -5 %.
    """
    saved = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.backends.cudnn.allow_tf32 = saved[1]
        torch.set_float32_matmul_precision(saved[2])


def _rows_loop(gradient, positions, index):
    return [torch.autograd.grad(gradient[i], positions, retain_graph=True)[0].reshape(-1)
            for i in index]


def _rows_vmapped(gradient, positions, index):
    """Rows `index` of d(gradient)/d(positions) in one vmapped reverse pass."""
    size = len(index)
    basis = torch.zeros((size, gradient.numel()), dtype=gradient.dtype, device=gradient.device)
    basis[torch.arange(size, device=gradient.device),
          torch.as_tensor(index, device=gradient.device)] = 1.0
    (values,) = torch.autograd.grad(gradient, positions, grad_outputs=basis,
                                    retain_graph=True, is_grads_batched=True)
    return list(values.reshape(size, -1))


# eSCN edge-block size of the upstream activation checkpointing
# (fairchem/AnySolv ``ESCNMD_DEFAULT_EDGE_ACTIVATION_CHECKPOINT_CHUNK_SIZE``).
_CHECKPOINT_EDGE_CHUNK = 1024 * 128
# Central-difference step (Angstrom) of the out-of-memory Hessian fallback,
# the same step as the UMA fallback so a composite FD Hessian is consistent.
_FD_HESSIAN_STEP = 0.002


def hessian_rows(gradient, positions, chunk=None, row_indices=None):
    """Jacobian of `gradient` (built with create_graph=True) w.r.t. `positions`, row by row.

    chunk None or 1: one reverse pass per row. chunk > 1: `chunk` rows per
    vmapped reverse pass; the block halves on out-of-memory and the remaining
    rows use the row loop if an operator has no vmap rule. Both give the same
    rows up to FP32 summation order. vmap pays off only when the per-row pass
    is dominated by launch overhead (fast GPUs); on an RTX 4060 with 74 atoms
    it was 0.84x and used 2.7x the memory. On Windows/WSL an oversized block
    can spill to shared system memory instead of raising out-of-memory.
    """
    import warnings

    from .._batch import _oom

    all_indices = list(range(gradient.numel())) if row_indices is None else list(row_indices)
    count = len(all_indices)
    if chunk is None or int(chunk) <= 1:
        return torch.stack(_rows_loop(gradient, positions, all_indices))
    rows, done, block, vmapped = [], 0, int(chunk), True
    while done < count:
        index = all_indices[done:min(count, done + block)]
        failure = None
        try:
            values = (_rows_vmapped if vmapped else _rows_loop)(gradient, positions, index)
        except Exception as error:
            if _oom(error) and len(index) > 1:
                failure = "out of memory"
            elif vmapped and isinstance(error, RuntimeError) and not _oom(error):
                failure = f"{type(error).__name__}: {error}"
            else:
                raise
        if failure == "out of memory":
            # After the handler, so the failed block's buffers are no longer pinned.
            if positions.is_cuda:
                torch.cuda.empty_cache()
            block = max(1, len(index) // 2)
            warnings.warn(f"AnySolv hessian_chunk does not fit in memory; using {block} rows.",
                          RuntimeWarning, stacklevel=2)
            continue
        if failure is not None:
            warnings.warn(f"AnySolv Hessian rows cannot be vmapped ({failure[:200]}); "
                          "using one reverse pass per row.", RuntimeWarning, stacklevel=2)
            vmapped = False
            continue
        rows.extend(values)
        done += len(index)
    return torch.stack(rows)


def _dense_edges(positions, cutoff, max_neighbors):
    """(B, N, 3) positions -> global (source, target) indices and B edge counts."""
    n = positions.shape[1]
    if positions.is_cuda:
        # Direct differences avoid cancellation from the quadratic expansion
        # in the default large-N cdist, and do not use reduced-precision GEMMs.
        squared = torch.cdist(
            positions, positions, compute_mode="donot_use_mm_for_euclid_dist"
        ).square_()
        squared.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        mask = squared <= cutoff * cutoff
        if n - 1 <= max_neighbors or not bool((mask.sum(-1) > max_neighbors).any()):
            member, dst, src = torch.nonzero(mask, as_tuple=True)
            offset = member * n
            return torch.stack((src + offset, dst + offset)), mask.sum(dim=(1, 2))
        squared_np = squared.cpu().numpy()
    else:
        xyz = positions.cpu().numpy()
        # Accumulate x², y², z² in the same FP32 order without allocating
        # two B x N x N x 3 arrays of coordinate differences.
        squared_np = np.subtract(xyz[:, :, None, 0], xyz[:, None, :, 0])
        np.square(squared_np, out=squared_np)
        axis_diff = np.empty_like(squared_np)
        for axis in (1, 2):
            np.subtract(xyz[:, :, None, axis], xyz[:, None, :, axis], out=axis_diff)
            np.square(axis_diff, out=axis_diff)
            squared_np += axis_diff
        diagonal = np.arange(n)
        squared_np[:, diagonal, diagonal] = np.inf
        mask = squared_np <= cutoff * cutoff
        if n - 1 <= max_neighbors or not (mask.sum(-1) > max_neighbors).any():
            member, dst, src = np.nonzero(mask)
            offset = member * n
            edges = np.stack((src + offset, dst + offset))
            return (torch.from_numpy(edges).to(positions.device),
                    torch.from_numpy(mask.sum(axis=(1, 2))).to(positions.device))

    # Preserve the pinned non-strict cap: the (max_neighbors + 1)th nearest
    # distance plus 0.01 Angstrom includes ties. Sort only overflowing rows.
    edges, counts = [], []
    for member, matrix in enumerate(np.sqrt(squared_np)):
        count = 0
        for dst, row in enumerate(matrix):
            src = np.flatnonzero(row <= cutoff)
            if src.size > max_neighbors:
                src = src[np.argsort(row[src])]
                src = src[row[src] <= row[src[max_neighbors]] + 0.01]
            if src.size:
                edges.append(np.stack((src, np.full_like(src, dst))) + member * n)
                count += len(src)
        counts.append(count)
    indices = torch.as_tensor(np.concatenate(edges, axis=1), dtype=torch.long, device=positions.device)
    return indices, torch.tensor(counts, dtype=torch.long, device=positions.device)


def _batch_edges(positions, counts, cutoff, max_neighbors):
    # Match the pinned build_atomic_data threshold. Larger systems already
    # have device-resident indices, so no CPU round trip is necessary.
    if len(set(counts)) == 1 and counts[0] <= 2000:
        return _dense_edges(positions.view(len(counts), counts[0], 3), cutoff, max_neighbors)

    blocks = []
    offset = 0
    for member in positions.split(counts):
        if len(member) > 2000:
            edges = importlib.import_module("anysolv.data").radius_graph_cell_list(member, cutoff)
        else:
            edges, _ = _dense_edges(member.unsqueeze(0), cutoff, max_neighbors)
        blocks.append(edges + offset)
        offset += len(member)
    counts = torch.tensor([block.shape[1] for block in blocks], dtype=torch.long, device=positions.device)
    return torch.cat(blocks, dim=1), counts


def _chunk_size(members, start, cap, budget):
    """Estimate an edge workload; admit at least one molecule for the retry path."""
    size = used = 0
    for i in range(start, min(start + cap, len(members))):
        n = len(members[i])
        cost = max(n, n * min(n, 40))
        if size and used + cost > budget:
            break
        size += 1
        used += cost
    return size


class AnySolvCorrection:
    """Additive AnySolv correction in Hartree units (float64 outputs)."""

    supports_pbc = False
    changes_process_precision = True
    hessian_fd_step = _FD_HESSIAN_STEP
    _checkpoint_blocks = ()

    # The resident model and lazy merged weights outlive the caller's SP context.
    @torch.inference_mode(False)
    def __init__(self, solvent: str, source_root, model_path=None, device="cpu",
                 hessian_chunk=None, tf32: bool = False, execution_mode: str = "general"):
        import warnings

        if hessian_chunk is not None and (
                isinstance(hessian_chunk, bool) or not isinstance(hessian_chunk, int)
                or hessian_chunk < 1):
            raise ValueError("AnySolv hessian_chunk must be a positive integer (rows per pass).")
        if not isinstance(tf32, bool):
            raise ValueError("AnySolv tf32 must be true or false.")
        exec_mode = str(execution_mode or "general").strip().lower()
        if exec_mode not in SUPPORTED_ANYSOLV_EXECUTION_MODES:
            raise ValueError(
                f"AnySolv execution_mode must be one of {SUPPORTED_ANYSOLV_EXECUTION_MODES}; got {execution_mode!r}."
            )
        root = Path(source_root).expanduser().resolve()
        default = Path(__file__).resolve().parents[1] / "model" / "anysolv" / "model_moe.pt"
        checkpoint = Path(model_path).expanduser().resolve() if model_path else default
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"AnySolv checkpoint not found: {checkpoint}; pass model_path=..."
            )
        device = str(device)
        device = "cuda:0" if device == "cuda" else device
        if exec_mode == "fast_gpu_fp32" and not device.startswith("cuda"):
            warnings.warn(
                "AnySolv execution_mode='fast_gpu_fp32' requires CUDA; falling back to 'general' on CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            exec_mode = "general"

        key = (str(root), ANYSOLV_CHECKPOINT_SHA256, device)
        with _LOCK:
            _validate_assets(root, checkpoint)
            package = _import_source(root)
            data_module = importlib.import_module("anysolv.data")
            solvent_module = importlib.import_module("anysolv.solvent")
            if exec_mode == "general":
                self._model = _general_model(package, key, checkpoint, device)
            else:
                # Composition/solvent-locked strict-FP32 accelerated MoE-merged instance (never shared across compositions)
                inf_settings = package.InferenceSettings(
                    execution_mode="umas_fast_gpu" if exec_mode == "fast_gpu_fp32" else "umas_fast_pytorch",
                    tf32=bool(tf32),
                    merge_mole=True,
                    compile=(exec_mode == "fast_gpu_fp32"),
                    use_quaternion_wigner=True,
                )
                self._model = package.load_model(
                    checkpoint,
                    device=device,
                    dtype=torch.float32,
                    inference_settings=inf_settings,
                )

        self._general_cache_key = key
        self.execution_mode = exec_mode
        self.solvent = str(solvent).strip().lower()
        self._solvent_vector = solvent_module.get_solvent_vector(
            self.solvent, eps_transform=getattr(self._model, "eps_transform", None)
        )
        self.device = device
        self.source_root = root
        self.checkpoint = checkpoint
        self.hessian_chunk = hessian_chunk
        self.tf32 = tf32
        self._rmsd = self._model.norm["energy"]["rmsd"]
        self._mean = self._model.norm["energy"]["mean"]
        self._atomic_data_cls = data_module.AtomicData
        self._merged_state = None
        self.reset_job_state()

    @_model_access()
    def reset_job_state(self):
        self._batch_cap = 64
        self._checkpoint_blocks = ()
        # Analytic Hessians that ran out of memory and used central differences.
        self.hessian_fallbacks = 0

    @property
    def provenance(self) -> dict:
        _validate_assets(self.source_root, self.checkpoint)
        return {
            "correction": "anysolv-quaternion-fp32",
            "solvent": self.solvent,
            "anysolv_checkpoint": str(self.checkpoint),
            "anysolv_checkpoint_sha256": ANYSOLV_CHECKPOINT_SHA256,
            "anysolv_source_root": str(self.source_root),
            "anysolv_source_revision": ANYSOLV_SOURCE_REVISION,
            "device": self.device,
            "execution_mode": self.execution_mode,
            "model_dtype": ("float32, TF32 matmuls (tf32=true, opt-in)" if self.tf32
                            else "float32 (TF32 off)"),
            "hessian_rows": (f"vmapped blocks of {self.hessian_chunk} rows"
                             if self.hessian_chunk and self.hessian_chunk > 1
                             else "auto (graph-dependent)" if self.hessian_chunk is None and self.device.startswith("cuda")
                             else "one reverse pass per row"),
            "composition_dtype": "float64",
            "activation_checkpoint_chunk": _CHECKPOINT_EDGE_CHUNK if self._checkpoint_blocks else None,
            "hessian_fallbacks": self.hessian_fallbacks,
        }

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _state(atoms) -> tuple[int, int]:
        # The same charge/multiplicity resolution as the gas-phase backends.
        from .._inputs import _state

        charge, mult = _state(atoms)
        if not float(charge).is_integer():
            raise ValueError("AnySolv needs an integer total charge.")
        if not -100 <= charge <= 100 or not 1 <= mult <= 100:
            raise ValueError("AnySolv charge/multiplicity outside the model embedding range.")
        return int(charge), int(mult)

    def _validated_inputs(self, atoms):
        if np.any(atoms.pbc):
            raise NotImplementedError("AnySolv is non-periodic; remove #pbc.")
        numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        if not numbers.size or numbers.min() < 1 or numbers.max() > 99:
            raise ValueError("AnySolv atomic numbers must lie in 1..99.")
        positions = np.asarray(atoms.get_positions(), dtype=np.float32)
        if not np.isfinite(positions).all():
            raise ValueError("AnySolv coordinates must be finite in FP32.")
        return numbers, positions, self._state(atoms)

    def _check_fast_state(self, members):
        """Check the entire request before the first, composition-locked MoE merge."""
        if self.execution_mode == "general":
            return
        expected = self._merged_state
        for atoms in members:
            # The pinned model compares fractional composition, not atom order.
            elements, _, electronic_state = self._validated_inputs(atoms)
            numbers, counts = np.unique(elements, return_counts=True)
            ratio = counts // np.gcd.reduce(counts)
            state = (tuple(zip(numbers, ratio)), *electronic_state, self.solvent)
            if expected is not None and expected != state:
                raise ValueError(
                    "Fast AnySolv requires a fixed composition, charge, spin and solvent; "
                    "use execution_mode='general' for a mixed batch."
                )
            expected = state
        return expected

    def _build_batch_data(self, atoms_list, cutoff: float = 6.0, max_neighbors: int = 300):
        """Assemble one disjoint AtomicData graph, retaining member order."""
        numbers, coordinates, states = zip(*(self._validated_inputs(a) for a in atoms_list))
        charges, spins = zip(*states)
        counts = [len(z) for z in numbers]
        batch_size = len(counts)
        device = self.device
        pos = torch.as_tensor(np.concatenate(coordinates), dtype=torch.float32, device=device)
        edges, nedges = _batch_edges(pos, counts, cutoff, max_neighbors)
        return self._atomic_data_cls(
            pos=pos,
            atomic_numbers=torch.as_tensor(np.concatenate(numbers), dtype=torch.long, device=device),
            batch=torch.as_tensor(np.repeat(np.arange(batch_size), counts), dtype=torch.long, device=device),
            natoms=torch.tensor(counts, dtype=torch.long, device=device),
            charge=torch.tensor(charges, dtype=torch.long, device=device),
            spin=torch.tensor(spins, dtype=torch.long, device=device),
            dataset=["omol"] * batch_size,
            edge_index=edges,
            cell=pos.new_zeros((batch_size, 3, 3)),
            cell_offsets=pos.new_zeros((edges.shape[1], 3)),
            nedges=nedges,
            solvent=self._solvent_vector.to(pos).expand(batch_size, -1).contiguous(),
        )

    @staticmethod
    def _unwrap(value, key):
        return value[key] if isinstance(value, dict) else value

    @contextmanager
    def _energy_only_heads(self, model):
        """Temporarily disable force/hessian regression on backbone and EFS head."""
        from dataclasses import replace

        heads = [model.backbone, model.output_heads["efs"]]
        saved = [head.regress_config for head in heads]
        no_forces = replace(saved[0], forces=False, hessian=False)
        for head in heads:
            head.regress_config = no_forces
        try:
            yield
        finally:
            for head, config in zip((model.backbone, model.output_heads["efs"]), saved):
                head.regress_config = config

    # ------------------------------------------------------- memory recovery
    def _release_memory(self) -> None:
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    def _with_checkpointing_retry(self, run):
        """Retry E/F once and remember the smaller activation budget for this job.

        The general model is shared. Change only eSCN blocks with checkpointing
        off, and restore them even if the retry fails. Hessians cannot benefit
        because the double-backward graph retains recomputed activations.
        """
        import warnings

        from .._batch import _oom

        if not self._checkpoint_blocks:
            try:
                return run()
            except Exception as error:
                if not _oom(error) or self.execution_mode != "general":
                    raise
                self._checkpoint_blocks = tuple(
                    block for block in self._model.modules()
                    if getattr(block, "activation_checkpoint_chunk_size", 0) is None
                )
                if not self._checkpoint_blocks:
                    raise
            self._release_memory()
            warnings.warn("AnySolv ran out of memory; retrying with activation checkpointing "
                          "for this job (same results up to FP32 summation order).",
                          RuntimeWarning, stacklevel=3)
        try:
            for block in self._checkpoint_blocks:
                block.activation_checkpoint_chunk_size = _CHECKPOINT_EDGE_CHUNK
            return run()
        finally:
            for block in self._checkpoint_blocks:
                block.activation_checkpoint_chunk_size = None

    # ------------------------------------------------------------- evaluation
    @_model_access()
    def evaluate(self, atoms, need_forces: bool = True):
        """(energy in Hartree, forces in Hartree/Angstrom or None), float64."""
        energies, forces = self._with_checkpointing_retry(
            lambda: self._evaluate_chunk([atoms], need_forces)
        )
        return float(energies[0]), forces[0]

    @torch.inference_mode(False)
    def _evaluate_chunk(self, members, need_forces):
        """Keep graph references inside one attempt, including on OOM."""
        data = self._build_batch_data(members)
        if self.execution_mode != "general":
            self._merged_state = self._check_fast_state(members)
        # Lazy MoE weights must be ordinary tensors for later force autograd.
        heads = nullcontext() if need_forces else self._energy_only_heads(self._model)
        compilation = nullcontext()
        if self.execution_mode == "fast_gpu_fp32":
            from torch._dynamo import config

            # Pinned AnySolvModel._prepare sets 32 on the first compiled
            # forward. Keep that policy local even if compilation fails.
            compilation = config.patch("recompile_limit", 32)
        with heads, _matmul_precision(self.tf32), torch.set_grad_enabled(need_forces), compilation:
            out = self._model(data)
        raw_e = self._unwrap(out["energy"], "energy").reshape(-1)
        energies = (raw_e * self._rmsd + self._mean).detach().cpu().double().numpy() / EV_PER_HARTREE
        if energies.shape != (len(members),) or not np.isfinite(energies).all():
            raise ValueError("Expected one finite AnySolv energy per molecule.")
        if not need_forces:
            return energies, [None] * len(members)
        raw_f = self._unwrap(out["forces"], "forces")
        forces = (raw_f * self._rmsd).detach().cpu().numpy().astype(np.float64) / EV_PER_HARTREE
        counts = [len(a) for a in members]
        if forces.shape != (sum(counts), 3) or not np.isfinite(forces).all():
            raise ValueError("Expected one finite AnySolv force vector per atom.")
        if len(members) == 1:
            return energies, [forces]
        return energies, list(np.split(forces, np.cumsum(counts)[:-1]))

    @_model_access()
    def evaluate_batch(self, atoms_list, need_forces: bool = True):
        """Batched AnySolv evaluation with memory-bounded chunking and OOM halving."""
        from .._batch import _oom

        members = list(atoms_list)
        if not members:
            return [], []
        if len(members) == 1 or self.execution_mode != "general":
            self._check_fast_state(members)
            es, fs = [], []
            for atoms in members:
                e, f = self.evaluate(atoms, need_forces=need_forces)
                es.append(e)
                fs.append(f)
            return es, fs

        # Cap batch by approximate atom-edge workload so large molecules (>=60 atoms)
        # do not spill VRAM on 8 GB GPUs, while small/medium molecules saturate GPU.
        edge_budget = 16000 if need_forces else 40000
        energies, forces = [], []
        cap = min(self._batch_cap, len(members))
        while len(energies) < len(members):
            start = len(energies)
            size = _chunk_size(members, start, cap, edge_budget)
            if size == 1:
                # One member: the single-structure path (with its out-of-memory recovery).
                energy, force = self.evaluate(members[start], need_forces=need_forces)
                energies.append(energy)
                forces.append(force)
                continue
            chunk = members[start:start + size]
            try:
                e_arr, chunk_f = self._evaluate_chunk(chunk, need_forces)
            except Exception as error:
                if not _oom(error):
                    raise
            else:
                energies.extend(e_arr.tolist())
                forces.extend(chunk_f)
                continue
            self._release_memory()
            cap = size // 2
            self._batch_cap = min(self._batch_cap, cap)
        return energies, forces

    def _general_model_for_hessian(self):
        """Return the unmerged FP32 model for exact double-autograd analytic Hessians."""
        if self.execution_mode == "general":
            return self._model
        with _LOCK:
            if self._general_cache_key not in _MODELS:
                _validate_assets(self.source_root, self.checkpoint)
            return _general_model(_import_source(self.source_root), self._general_cache_key,
                                  self.checkpoint, self.device)

    @_model_access()
    def evaluate_hessian(self, atoms) -> np.ndarray:
        """Correction Hessian (Hartree/Angstrom^2), analytic by double autograd.

        Out of memory: central differences of the analytic correction forces
        (step ``_FD_HESSIAN_STEP``), counted in ``hessian_fallbacks`` so the
        frequency output names the method.  Activation checkpointing is not
        tried: it does not lower second-derivative memory (the double-backward
        graph retains the recomputed activations).
        """
        from .._batch import _oom

        self._check_fast_state([atoms])
        try:
            return self._analytic_hessian(atoms)
        except Exception as error:
            if not _oom(error):
                raise
        self._release_memory()
        import warnings

        warnings.warn("AnySolv analytic Hessian ran out of memory; using central differences "
                      f"of AnySolv forces (step {self.hessian_fd_step} Angstrom) for this structure.",
                      RuntimeWarning, stacklevel=2)
        hessian = self._central_difference_hessian(atoms)
        self.hessian_fallbacks += 1
        return hessian

    def _central_difference_hessian(self, atoms) -> np.ndarray:
        """Symmetrized central differences of the correction forces (Hartree/Angstrom^2)."""
        step = self.hessian_fd_step
        origin = atoms.get_positions()
        displaced = []
        for coordinate in range(origin.size):
            for sign in (1.0, -1.0):
                member = atoms.copy()
                positions = origin.copy()
                positions.reshape(-1)[coordinate] += sign * step
                member.set_positions(positions, apply_constraint=False)
                displaced.append(member)
        _, forces = self.evaluate_batch(displaced, need_forces=True)
        hessian = np.empty((origin.size, origin.size), dtype=np.float64)
        for coordinate in range(origin.size):
            plus, minus = forces[2 * coordinate], forces[2 * coordinate + 1]
            hessian[:, coordinate] = -(plus - minus).reshape(-1) / (2.0 * step)
        return 0.5 * (hessian + hessian.T)

    def _analytic_hessian(self, atoms) -> np.ndarray:
        return self._hessian_chunk([atoms])[0]

    @torch.inference_mode(False)
    def _hessian_chunk(self, members):
        """One disjoint graph per attempt. Release it before any smaller retry."""
        model = self._general_model_for_hessian()
        with self._energy_only_heads(model), _matmul_precision(self.tf32), torch.enable_grad():
            data = self._build_batch_data(members)
            pos = data["pos"].requires_grad_(True)
            out = model(data)
            energies = self._unwrap(out["energy"], "energy").reshape(-1)
            if energies.numel() != len(members):
                raise ValueError("Expected one AnySolv energy per molecule.")
            energy = (energies * self._rmsd + self._mean).sum()
            gradient, = torch.autograd.grad(energy, pos, create_graph=True)
            counts = [len(atoms) for atoms in members]
            # Cross-member blocks vanish. Summing equally indexed gradient
            # entries gives one Hessian row for each molecule per reverse pass.
            # The acoustic sum rule supplies the last atom's three rows.
            local = [g[:-1].flatten() if n > 1 else g.flatten()
                     for g, n in zip(gradient.split(counts), counts)]
            packed = (local[0] if len(local) == 1 else
                      torch.nn.utils.rnn.pad_sequence(local).sum(dim=1))
            chunk = self.hessian_chunk
            if chunk is None and pos.is_cuda:
                units = int(pos.shape[0]) + int(data["edge_index"].shape[1])
                if units <= 1600:
                    width = 36 if len(members) == 1 else (12 if units <= 800 else 6)
                    chunk = min(width, packed.numel())
            rows = hessian_rows(packed, pos, chunk).detach().cpu().double().numpy()

        result = []
        offset = 0
        for n, g in zip(counts, local):
            block = rows[:g.numel(), offset:offset + 3 * n]
            offset += 3 * n
            if n > 1:
                last = -block.reshape(n - 1, 3, 3 * n).sum(axis=0)
                block = np.vstack((block, last))
            result.append(0.5 * (block + block.T) / EV_PER_HARTREE)
        return result

    @_model_access()
    def evaluate_hessian_batch(self, atoms_list) -> list[np.ndarray]:
        """Exact block-diagonal batched analytic correction Hessians (Hartree/Angstrom^2)."""
        from .._batch import _oom

        members = list(atoms_list)
        self._check_fast_state(members)
        hessians = []
        cap = 16
        while len(hessians) < len(members):
            start = len(hessians)
            size = _chunk_size(members, start, cap, 1600)
            if size == 1:
                hessians.append(self.evaluate_hessian(members[start]))
                continue
            try:
                hessians.extend(self._hessian_chunk(members[start:start + size]))
            except Exception as error:
                if not _oom(error):
                    raise
            else:
                continue
            self._release_memory()
            cap = size // 2
        return hessians
