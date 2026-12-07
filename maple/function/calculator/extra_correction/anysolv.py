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
loaded model is cached per (source, checkpoint, device), and each evaluation
sets the global TF32 flags (off by default) and restores them. Not thread-safe; MAPLE
evaluates one structure at a time.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
from contextlib import contextmanager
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
_VALIDATED_SOURCES: set = set()
_VALIDATED_CHECKPOINTS: set = set()
_LOCK = threading.Lock()
SUPPORTED_ANYSOLV_EXECUTION_MODES = ("general", "fast_pt_fp32", "fast_gpu_fp32")


def _sha256(path: Path) -> str:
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
    if Path(module.__file__).resolve().parent != root:
        raise ImportError(
            f"An AnySolv package from {Path(module.__file__).parent} is already "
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


def hessian_rows(gradient, positions, chunk=None):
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

    count = gradient.numel()
    if chunk is None or int(chunk) <= 1:
        return torch.stack(_rows_loop(gradient, positions, range(count)))
    rows, done, block, vmapped = [], 0, int(chunk), True
    while done < count:
        index = list(range(done, min(count, done + block)))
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


class AnySolvCorrection:
    """Additive AnySolv correction in Hartree units (float64 outputs)."""

    supports_pbc = False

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

        key = (str(root), str(checkpoint), device)
        with _LOCK:
            if str(root) not in _VALIDATED_SOURCES:
                _validate_source(root)
                _VALIDATED_SOURCES.add(str(root))
            if str(checkpoint) not in _VALIDATED_CHECKPOINTS:
                actual = _sha256(checkpoint)
                if actual != ANYSOLV_CHECKPOINT_SHA256:
                    raise ValueError(
                        f"AnySolv checkpoint SHA256 {actual} does not match "
                        f"{ANYSOLV_CHECKPOINT_SHA256}."
                    )
                _VALIDATED_CHECKPOINTS.add(str(checkpoint))
            package = _import_source(root)
            data_module = importlib.import_module("anysolv.data")
            solvent_module = importlib.import_module("anysolv.solvent")
            if exec_mode == "general":
                if key not in _MODELS:
                    model = package.load_model(
                        checkpoint,
                        device=device,
                        dtype=torch.float32,
                        inference_settings=package.InferenceSettings(),
                    )
                    _MODELS[key] = (model, data_module.build_atomic_data, solvent_module.get_solvent_vector)
                self._model, self._build_data, get_vector = _MODELS[key]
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
                self._build_data = data_module.build_atomic_data
                get_vector = solvent_module.get_solvent_vector

        self._general_cache_key = key
        self.execution_mode = exec_mode
        self.solvent = str(solvent).strip().lower()
        self._solvent_vector = get_vector(
            self.solvent, eps_transform=getattr(self._model, "eps_transform", None)
        )
        self.device = device
        self.source_root = root
        self.checkpoint = checkpoint
        self.hessian_chunk = hessian_chunk
        self.tf32 = tf32
        self._rmsd = self._model.norm["energy"]["rmsd"]
        self._mean = self._model.norm["energy"]["mean"]
        self._default_build_data = self._build_data
        self._atomic_data_cls = getattr(
            sys.modules.get("anysolv.data"), "AtomicData", dict
        )
        self._batch_cap = 64

    @property
    def provenance(self) -> dict:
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
                             else "one reverse pass per row"),
            "composition_dtype": "float64",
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

    def _data(self, atoms):
        if np.any(atoms.pbc):
            raise NotImplementedError("AnySolv is non-periodic; remove #pbc.")
        numbers = np.asarray(atoms.get_atomic_numbers())
        if numbers.size == 0 or numbers.min() < 1 or numbers.max() > 99:
            raise ValueError("AnySolv atomic numbers must lie in 1..99.")
        charge, mult = self._state(atoms)
        return self._build_data(
            (numbers, np.asarray(atoms.get_positions(), dtype=np.float32)),
            charge=charge,
            spin=mult,
            solvent=self._solvent_vector,
            dtype=torch.float32,
            device=self.device,
        )

    def _build_batch_data(self, atoms_list, cutoff: float = 6.0, max_neighbors: int = 300):
        """Assemble one batched AtomicData without per-atom CUDA synchronizations."""
        device = self.device
        dtype = torch.float32
        pos_list, z_list, batch_list, natoms_list, chg_list, spin_list = [], [], [], [], [], []
        src_list, dst_list, nedges_list = [], [], []
        offset = 0
        cut2 = cutoff * cutoff
        for idx, atoms in enumerate(atoms_list):
            if np.any(atoms.pbc):
                raise NotImplementedError("AnySolv is non-periodic; remove #pbc.")
            numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
            n = numbers.size
            if n == 0 or numbers.min() < 1 or numbers.max() > 99:
                raise ValueError("AnySolv atomic numbers must lie in 1..99.")
            charge, mult = self._state(atoms)
            pos_np = np.asarray(atoms.get_positions(), dtype=np.float32)
            pos_list.append(pos_np)
            z_list.append(numbers)
            batch_list.append(np.full(n, idx, dtype=np.int64))
            natoms_list.append(n)
            chg_list.append(charge)
            spin_list.append(mult)
            if n >= 2:
                if n > 2000:
                    data_mod = sys.modules.get("anysolv.data")
                    pos_t = torch.from_numpy(pos_np).to(device=device, dtype=dtype)
                    ei = data_mod.radius_graph_cell_list(pos_t, cutoff).cpu().numpy()
                    src_i, dst_i = ei[0], ei[1]
                else:
                    diff = pos_np[:, None, :] - pos_np[None, :, :]
                    d2 = (diff * diff).sum(axis=-1)
                    np.fill_diagonal(d2, np.inf)
                    dst_i, src_i = np.nonzero(d2 <= cut2)
                    if n - 1 > max_neighbors and src_i.size:
                        counts = np.bincount(dst_i, minlength=n)
                        if counts.max() > max_neighbors:
                            d = np.sqrt(d2)
                            keep_s, keep_d = [], []
                            for a in range(n):
                                nbr = np.flatnonzero(d[a] <= cutoff)
                                if nbr.size > max_neighbors:
                                    dd = d[a, nbr]
                                    order = np.argsort(dd)
                                    nbr, dd = nbr[order], dd[order]
                                    nbr = nbr[dd <= dd[max_neighbors] + 0.01]
                                if nbr.size:
                                    keep_s.append(nbr)
                                    keep_d.append(np.full(nbr.size, a, dtype=np.int64))
                            src_i = np.concatenate(keep_s) if keep_s else np.empty(0, dtype=np.int64)
                            dst_i = np.concatenate(keep_d) if keep_d else np.empty(0, dtype=np.int64)
                if src_i.size:
                    src_list.append(src_i + offset)
                    dst_list.append(dst_i + offset)
                nedges_list.append(int(src_i.size))
            else:
                nedges_list.append(0)
            offset += n
        B = len(atoms_list)
        total_edges = sum(nedges_list)
        if total_edges > 0:
            edge_index = torch.from_numpy(
                np.vstack([np.concatenate(src_list), np.concatenate(dst_list)])
            ).to(device=device, dtype=torch.long)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
        return self._atomic_data_cls(
            pos=torch.from_numpy(np.concatenate(pos_list, axis=0)).to(device=device, dtype=dtype),
            atomic_numbers=torch.from_numpy(np.concatenate(z_list, axis=0)).to(device=device, dtype=torch.long),
            batch=torch.from_numpy(np.concatenate(batch_list, axis=0)).to(device=device, dtype=torch.long),
            natoms=torch.tensor(natoms_list, dtype=torch.long, device=device),
            charge=torch.tensor(chg_list, dtype=torch.long, device=device),
            spin=torch.tensor(spin_list, dtype=torch.long, device=device),
            dataset=["omol"] * B,
            edge_index=edge_index,
            cell=torch.zeros(B, 3, 3, dtype=dtype, device=device),
            cell_offsets=torch.zeros(total_edges, 3, dtype=dtype, device=device),
            nedges=torch.tensor(nedges_list, dtype=torch.long, device=device),
            solvent=self._solvent_vector.to(dtype=dtype, device=device).expand(B, -1).contiguous(),
        )

    @staticmethod
    def _unwrap(value, key):
        return value[key] if isinstance(value, dict) else value

    @contextmanager
    def _energy_only_heads(self):
        """Temporarily disable force/hessian regression on backbone and EFS head."""
        from dataclasses import replace

        model = self._model
        heads = [model.backbone, model.output_heads["efs"]]
        saved = [head.regress_config for head in heads]
        no_forces = replace(saved[0], forces=False, hessian=False)
        for head in heads:
            head.regress_config = no_forces
        try:
            yield
        finally:
            for head, config in zip(heads, saved):
                head.regress_config = config

    # ------------------------------------------------------------- evaluation
    def evaluate(self, atoms, need_forces: bool = True):
        """(energy in Hartree, forces in Hartree/Angstrom or None), float64."""
        use_fast = self._build_data is self._default_build_data
        data = self._build_batch_data([atoms]) if use_fast else self._data(atoms)
        if need_forces:
            with _matmul_precision(self.tf32):
                out = self._model(data)
            raw_e = self._unwrap(out["energy"], "energy").reshape(-1)[0]
            energy_ev = float((raw_e * self._rmsd + self._mean).detach().cpu().double())
            raw_f = self._unwrap(out["forces"], "forces")
            forces = (raw_f * self._rmsd).detach().cpu().numpy().astype(np.float64) / EV_PER_HARTREE
            return energy_ev / EV_PER_HARTREE, forces
        with self._energy_only_heads(), _matmul_precision(self.tf32), torch.inference_mode():
            out = self._model(data)
        raw_e = self._unwrap(out["energy"], "energy").reshape(-1)[0]
        energy_ev = float((raw_e * self._rmsd + self._mean).detach().cpu().double())
        return energy_ev / EV_PER_HARTREE, None

    def evaluate_batch(self, atoms_list, need_forces: bool = True):
        """Batched AnySolv evaluation with memory-bounded chunking and OOM halving."""
        from .._batch import _oom

        members = list(atoms_list)
        if not members:
            return [], []
        if len(members) == 1 or self._build_data is not self._default_build_data or self.execution_mode != "general":
            es, fs = [], []
            for atoms in members:
                e, f = self.evaluate(atoms, need_forces=need_forces)
                es.append(e)
                fs.append(f)
            return es, fs

        # Cap batch by approximate atom-edge workload so large molecules (>=60 atoms)
        # do not spill VRAM on 8 GB GPUs, while small/medium molecules saturate GPU.
        edge_budget = 16000 if need_forces else 40000
        energies, forces = [None] * len(members), [None] * len(members)
        start = 0
        cap = min(self._batch_cap, len(members))
        while start < len(members):
            # Estimate batch size from atom counts (conservative upper bound on edges)
            size, used = 0, 0
            for idx in range(start, min(start + cap, len(members))):
                n = len(members[idx])
                cost = max(n, n * min(n, 40))
                if size and used + cost > edge_budget:
                    break
                size += 1
                used += cost
            size = max(1, size)
            chunk = members[start:start + size]
            oom_hit = False
            try:
                data = self._build_batch_data(chunk)
                if need_forces:
                    with _matmul_precision(self.tf32):
                        out = self._model(data)
                    raw_e = self._unwrap(out["energy"], "energy").reshape(-1)
                    e_arr = (raw_e * self._rmsd + self._mean).detach().cpu().double().numpy() / EV_PER_HARTREE
                    raw_f = self._unwrap(out["forces"], "forces")
                    f_all = (raw_f * self._rmsd).detach().cpu().numpy().astype(np.float64) / EV_PER_HARTREE
                    offsets = np.cumsum([0] + [len(a) for a in chunk])
                    chunk_f = [f_all[offsets[i]:offsets[i + 1]].copy() for i in range(len(chunk))]
                else:
                    with self._energy_only_heads(), _matmul_precision(self.tf32), torch.inference_mode():
                        out = self._model(data)
                    raw_e = self._unwrap(out["energy"], "energy").reshape(-1)
                    e_arr = (raw_e * self._rmsd + self._mean).detach().cpu().double().numpy() / EV_PER_HARTREE
                    chunk_f = [None] * len(chunk)
            except Exception as error:
                if not _oom(error) or size == 1:
                    raise
                oom_hit = True
            if oom_hit:
                if str(self.device).startswith("cuda"):
                    torch.cuda.empty_cache()
                cap = max(1, size // 2)
                self._batch_cap = min(self._batch_cap, cap)
                continue
            for slot, val_e in enumerate(e_arr):
                energies[start + slot] = float(val_e)
                forces[start + slot] = chunk_f[slot]
            start += size
        return energies, forces

    def _general_model_for_hessian(self):
        """Return the unmerged FP32 model for exact double-autograd analytic Hessians."""
        if self.execution_mode == "general":
            return self._model
        key = self._general_cache_key
        with _LOCK:
            if key not in _MODELS:
                package = _import_source(self.source_root)
                data_module = importlib.import_module("anysolv.data")
                solvent_module = importlib.import_module("anysolv.solvent")
                model = package.load_model(
                    self.checkpoint,
                    device=self.device,
                    dtype=torch.float32,
                    inference_settings=package.InferenceSettings(),
                )
                _MODELS[key] = (model, data_module.build_atomic_data, solvent_module.get_solvent_vector)
            return _MODELS[key][0]

    def evaluate_hessian(self, atoms) -> np.ndarray:
        """Analytic correction Hessian (Hartree/Angstrom^2) by double autograd."""
        use_fast = self._build_data is self._default_build_data
        saved_model = self._model
        self._model = self._general_model_for_hessian()
        try:
            with self._energy_only_heads(), _matmul_precision(self.tf32), torch.enable_grad():
                # Graph built under the same precision settings as evaluate().
                data = self._build_batch_data([atoms]) if use_fast else self._data(atoms)
                data["pos"].requires_grad_(True)
                out = self._model(data)
                energy = self._unwrap(out["energy"], "energy").reshape(-1)[0] * self._rmsd + self._mean
                (gradient,) = torch.autograd.grad(energy, data["pos"], create_graph=True)
                chunk = self.hessian_chunk
                if chunk is None and data["pos"].is_cuda:
                    # Auto-vmap small/medium graphs where CUDA launch overhead dominates;
                    # large graphs (>1600 units, e.g. 74-atom glycosides) keep row-by-row.
                    units = int(data["pos"].shape[0]) + int(data["edge_index"].shape[1])
                    if units <= 1600:
                        chunk = min(36, gradient.numel())
                rows = hessian_rows(gradient.reshape(-1), data["pos"], chunk)
                hessian_ev = rows.detach().cpu().numpy().astype(np.float64)
            return 0.5 * (hessian_ev + hessian_ev.T) / EV_PER_HARTREE
        finally:
            self._model = saved_model
