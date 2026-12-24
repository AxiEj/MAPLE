from __future__ import annotations

import gc
import hashlib
import importlib
import os
import tempfile
import threading
import warnings
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.constraints import FixAtoms

try:
    from fairchem.core import __version__ as FAIRCHEM_VERSION
    from fairchem.core import pretrained_mlip
    from fairchem.core._config import CACHE_DIR
    from fairchem.core.calculate.ase_calculator import (
        AtomicData,
        FAIRChemCalculator,
        UMATask,
    )
    from fairchem.core.common.distutils import CURRENT_DEVICE_TYPE_STR
    from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
    from fairchem.core.units.mlip_unit import load_predict_unit
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
except ImportError:
    raise ImportError("fairchem-core is not installed. Please install it first.")

from maple.function.device import resolve_torch_device

from .._batch_utils import is_out_of_memory as _oom
from .._batch_types import BatchResult
from .._batch_utils import (
    add_solvent_batch,
    empty_batch_result,
    normalize_energy_forces_request,
    sequential_calculate_many,
)
from ..calculator_base import (
    EV2HARTREE,
    IMPLICIT_SOLVENT_FORCE_ERROR,
    CalcABC,
    init_implicit_solvent,
    numerical_hessian_from_atoms,
    register_calculator,
    reject_implicit_solvent_derivatives,
)

UMA_DEFAULT_SIZE = "uma-s-1p1"
UMA_MODELS_MAP = {
    "uma": UMA_DEFAULT_SIZE,
    "uma-s-1p1": "uma-s-1p1",
    "uma-s-1p2": "uma-s-1p2",
    "uma-m-1p1": "uma-m-1p1",
}

UMA_FALLBACK_HF_MODELS = {"uma-s-1p1", "uma-s-1p2", "uma-m-1p1"}
SUPPORTED_UMA_TASKS = {"omol", "omat", "oc20", "odac", "omc", "oc22", "oc25"}
PERIODIC_UMA_TASKS = SUPPORTED_UMA_TASKS - {"omol"}
SUPPORTED_UMA_INFERENCE = {"default", "fast", "turbo", "compile"}

# GPU default and CPU fallback for FAIR Chemistry's inference path. "default"
# is the general-purpose backend; "turbo" speeds up fixed-composition workloads
# (NEB / TS / freq) on CUDA but routes through Triton kernels unavailable on
# CPU. Users override via `model=uma(...,inference=turbo)`; CPU coerces to
# default regardless.
UMA_INFERENCE_SETTINGS = "default"
UMA_CPU_INFERENCE_SETTINGS = "default"


def _compiled_fp32_inference_settings():
    """MAPLE "compile" preset: turbo's kernels without TF32.

    torch.compile, merged MOLE experts and no activation checkpointing, in full
    FP32. On an RTX 4060 (12-42 atoms) E+F took 34-38 ms instead of 73-77 ms
    with "default", forces within 4e-6 eV/Å of "default" (turbo's TF32: 3e-3).
    Compilation costs about 35 s in every new process (it was not reused
    across processes) and writes Inductor/Triton caches, so it pays off only
    after roughly 900 E+F calls in one process (long MD or OPT); a 21-step
    GPU OPT took 43 s instead of 8 s. Like turbo it needs a constant
    composition, charge and spin; its compiled graph does not support MAPLE's
    analytic Hessian, so the default Hessian mode is numerical.
    """
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=True,
        compile=True,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


def _fast_fp32_inference_settings():
    """MAPLE "fast" preset: merged MOLE experts in full FP32, without compile.

    The experts are folded once for the fixed composition, charge and spin, so
    a step skips the expert mixing. Interleaved A/B with Torch OBC-II (RTX 4060
    Ti, 12-42 atoms): E+F 8-16 % faster than "default"; energies within 4e-8 eV,
    forces within 4e-8 eV/Å and analytic Hessians within 4e-7 Hartree/Å² of
    "default". The backend is pinned to FAIR-Chem's general PyTorch path. For
    merged experts without activation checkpointing (as in "compile") FAIR-Chem
    selects its Triton "umas_fast_gpu" kernels, which were not faster for these
    molecules and whose second derivatives were wrong (Hessian errors of 1-2
    Hartree/Å²); the pin keeps "fast" off them whatever FAIR-Chem would pick.
    The composition, charge and spin must stay constant, as for turbo and
    compile; batches run one structure at a time.
    """
    from dataclasses import fields

    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    pinned = {"execution_mode": "general"}
    if "execution_mode" not in {field.name for field in fields(InferenceSettings)}:
        pinned = {}  # FAIR-Chem releases without selectable (Triton) backends
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=True,  # skipped per pass when memory allows
        merge_mole=True,
        compile=False,
        external_graph_gen=False,
        internal_graph_gen_version=2,
        **pinned,
    )


def _analytic_second_derivatives_validated(settings) -> bool:
    """MAPLE's double-autograd Hessian is validated for eager FP32 inference on
    FAIR-Chem's general backend ("default" and "fast"). Compiled graphs, TF32
    and the Triton umas_fast_* backends are not (umas_fast_gpu Hessians were
    wrong by 1-2 Hartree/Å² without any error)."""
    if settings.compile or settings.tf32:
        return False
    if not hasattr(settings, "execution_mode"):
        return True  # FAIR-Chem releases without selectable (Triton) backends
    mode = getattr(settings, "execution_mode", None)
    mode = getattr(mode, "value", mode)
    return mode == "general" if settings.merge_mole else mode in (None, "general")

# Legacy compatibility copy (only for FAIR-Chem releases that cannot parse a
# checkpoint natively). Keys listed here do not enter the multi-atom inference
# function: run metadata, the single-atom lookup switch (natoms >= 2 never uses
# it) and a training-only dropout rate. Architecture keys such as UMA-1.2's
# `charge_balanced_channels` are deliberately absent: removing that key silently
# changes the network (energies off by ~1e2 kcal/mol, forces by ~1 eV/Å).
UMA_COMPAT_TRANSFORM = "maple-compat-v2"
UMA_NEUTRAL_TOP_LEVEL_KEYS = ("model_id", "supports_single_atoms")
UMA_NEUTRAL_BACKBONE_KEYS = ("composition_dropout",)

# Memory policy for batched energies/forces and analytic Hessians. On CUDA a
# chunk may use at most this fraction of the memory that is free on the device
# at that moment (other processes included), minus a fixed fragmentation
# reserve; sizes are learned from measured peaks and halve on out-of-memory.
UMA_GPU_FREE_MEMORY_FRACTION = 0.7
UMA_GPU_RESERVE_BYTES = 256 * 2**20
UMA_GPU_PROBE_ROWS = 4
# Without an explicit max_gpu_memory, a process never grows beyond the memory it
# already holds plus this fraction of the device memory that was free when its
# latest calculator was built.
UMA_GPU_DEFAULT_CAP_FRACTION = 0.9
UMA_CPU_MAX_BATCH_UNITS = 32768
UMA_CPU_HESSIAN_ROWS = 16
# Activation checkpointing recomputes every message block in the backward pass
# to save memory. A single-structure pass whose estimated activations fit skips
# it: E+F 25-30 % faster (RTX 4060 Ti, 24-384 atoms), |dE| <= 3e-8 eV and
# |dF| <= 5e-8 eV/Å, at about 3.5x the activation memory (dense glucose
# clusters: ~100 KiB per graph unit). An out-of-memory pass reruns with
# checkpointing and that size is never tried without it again.
UMA_NO_CHECKPOINT_BASE_BYTES = 256 * 2**20
UMA_NO_CHECKPOINT_BYTES_PER_UNIT = 128 * 2**10
UMA_CPU_NO_CHECKPOINT_MAX_UNITS = 16384

_FAIRCHEM_DEVICE_BINDING_LOCK = threading.RLock()


def _default_gpu_cap_bytes(index: int) -> float:
    """Process-wide CUDA cap without max_gpu_memory: held + fraction of free.

    torch.cuda.mem_get_info counts this process's own cached blocks as used. A
    calculator built after another one in the same process must add them back;
    otherwise the cap shrinks to a fraction of the remainder (360 MiB with
    6.3 GiB free was seen) and analytic Hessians fall back to finite differences.
    """
    free, _total = torch.cuda.mem_get_info(index)
    return torch.cuda.memory_reserved(index) + UMA_GPU_DEFAULT_CAP_FRACTION * free




def _identity_mapping_to_list(config: dict, mapping_key: str, list_key: str) -> None:
    """Rewrite an identity name mapping as the list form older FAIR-Chem expects.

    A mapping that renames datasets is not prediction-neutral, so it is kept and
    the load fails loudly on a FAIR-Chem release that cannot read it.
    """
    mapping = config.get(mapping_key)
    if mapping is None or list_key in config:
        return
    if all(str(name) == str(target) for name, target in dict(mapping).items()):
        config.pop(mapping_key)
        config[list_key] = list(mapping)


@register_calculator
class UMACalculator(FAIRChemCalculator):
    """UMA calculator with MAPLE-specific unit conversion and Hessian support.

    Does NOT inherit CalcABC — UMA already extends third-party FAIRChemCalculator.
    Satisfies the MAPLE calculator protocol via attribute presence (class
    capability attrs + calculate + get_hessian + calculate_many) and composes an
    attached Route 1 solvent correction through CalcABC's shared result writer.

    Explicit `task=` is respected. When `task` is omitted, MAPLE only infers
    `omol` for non-periodic systems; periodic UMA requires an explicit FAIR-Chem
    task because `pbc -> omat` is too broad for production use.
    """

    MODEL_NAMES = ("uma",)
    MODEL_ENERGY_UNIT = "eV"
    # "analytic": second derivatives of the UMA energy by double autograd
    # (default for conservative molecular UMA with default inference).
    # "numerical": central differences of the complete reported force.
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    # UMA + independent Torch OBC-II analytic composition is admitted by a
    # capability check (set_calculator._admit_uma_obc2_analytic_composition),
    # not by the sealed ANI2x/AIMNet2025 qualification receipt.
    ANALYTIC_IMPLICIT_HESSIAN_MODELS = ("uma",)
    ANALYTIC_IMPLICIT_HESSIAN_DEVICES = ("cpu", "cuda")
    SUPPORTS_CHARGE_MULT = True
    SUPPORTS_PBC = True
    SUPPORTS_IMPLICIT_SOLVATION = True
    supports_batch_energy_forces = True
    CHECKPOINT_FILENAME = None
    REQUIRES_LOCAL_MODEL_FILE = False
    solvent_correction: Any
    OPTION_KEYS = (
        'task',
        'size',
        'checkpoint_path',
        'inference',
        'overrides',
        'hessian_chunk',
        'max_gpu_memory',
    )
    MODEL_PATH_OPTION = 'checkpoint_path'
    # Analytic Hessians that ran out of memory and used central differences.
    hessian_fallbacks = 0

    @classmethod
    def build_kwargs_from_options(cls, model, options, *, resolved_model_path=None):
        return {
            'task': options.get('task'),
            'size': options.get('size'),
            'checkpoint_path': options.get('checkpoint_path') or resolved_model_path,
            'inference_settings': options.get('inference'),
            'overrides': options.get('overrides'),
            'hessian_chunk': options.get('hessian_chunk'),
            'max_gpu_memory': options.get('max_gpu_memory'),
        }

    @staticmethod
    def _normalize_device(device) -> Any:
        # Preserve an explicit CUDA ordinal so multi-GPU callers reach the
        # selected device. UMA's FAIR-Chem backend currently supports CPU and
        # CUDA only, so explicit unsupported devices fail rather than silently
        # changing the requested execution path.
        device_name = str(device).lower()
        if device_name != "cpu" and not device_name.startswith("cuda"):
            raise ValueError(
                f"Unsupported UMA device {device!r}; expected cpu or an available cuda[:N]."
            )
        try:
            resolved = resolve_torch_device(device_name)
        except ValueError as exc:
            raise ValueError(f"UMA device error: {exc}") from exc
        return str(resolved)

    @staticmethod
    def _build_predictor(
        checkpoint: str,
        overrides,
        device: str,
        checkpoint_path=None,
        inference_settings=None,
    ):
        device = UMACalculator._normalize_device(device)
        # Turbo selects FAIR Chemistry's fast GPU execution path; CPU uses the
        # general-purpose backend to avoid Triton GPU kernels on CPU tensors.
        # "fast" pins that general backend, so it also runs on CPU.
        if device == "cpu":
            if inference_settings in {"turbo", "compile"}:
                warnings.warn(
                    f"UMA '{inference_settings}' inference requires CUDA; falling back to 'default' on CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if inference_settings != "fast":
                inference_settings = UMA_CPU_INFERENCE_SETTINGS
        elif inference_settings is None:
            inference_settings = UMA_INFERENCE_SETTINGS
        if inference_settings == "compile":
            inference_settings = _compiled_fp32_inference_settings()
        elif inference_settings == "fast":
            inference_settings = _fast_fp32_inference_settings()

        def construct(factory):
            requested_device = torch.device(device)
            backend_device = requested_device.type

            with _FAIRCHEM_DEVICE_BINDING_LOCK:
                had_previous_device_type = CURRENT_DEVICE_TYPE_STR in os.environ
                previous_device_type = os.environ.get(CURRENT_DEVICE_TYPE_STR)
                try:
                    os.environ[CURRENT_DEVICE_TYPE_STR] = backend_device
                    if requested_device.type == "cuda":
                        context = torch.cuda.device(requested_device.index)
                    else:
                        context = nullcontext()
                    with context:
                        predictor = factory(backend_device)
                        actual_device = torch.device(str(predictor.device))
                finally:
                    if had_previous_device_type and previous_device_type is not None:
                        os.environ[CURRENT_DEVICE_TYPE_STR] = previous_device_type
                    else:
                        os.environ.pop(CURRENT_DEVICE_TYPE_STR, None)

            if actual_device != requested_device:
                raise RuntimeError(
                    "FAIR-Chem did not honor the requested UMA device: "
                    f"requested {requested_device}, constructed {actual_device}."
                )
            return predictor

        if checkpoint_path and os.path.isfile(checkpoint_path):
            return construct(
                lambda backend_device: UMACalculator._load_checkpoint_file(
                    checkpoint,
                    checkpoint_path,
                    inference_settings=inference_settings,
                    overrides=overrides,
                    device=backend_device,
                )
            )

        if checkpoint in pretrained_mlip.available_models:
            return construct(
                lambda backend_device: pretrained_mlip.get_predict_unit(
                    checkpoint,
                    inference_settings=inference_settings,
                    overrides=overrides,
                    device=backend_device,
                )
            )

        if os.path.isfile(checkpoint):
            return construct(
                lambda backend_device: UMACalculator._load_checkpoint_file(
                    Path(checkpoint).stem,
                    checkpoint,
                    inference_settings=inference_settings,
                    overrides=overrides,
                    device=backend_device,
                )
            )

        if checkpoint in UMA_FALLBACK_HF_MODELS:
            checkpoint_file = hf_hub_download(
                repo_id="facebook/UMA",
                subfolder="checkpoints",
                filename=f"{checkpoint}.pt",
                cache_dir=CACHE_DIR,
            )
            atom_refs = OmegaConf.load(
                hf_hub_download(
                    repo_id="facebook/UMA",
                    subfolder="references",
                    filename="iso_atom_elem_refs.yaml",
                    cache_dir=CACHE_DIR,
                )
            )
            form_elem_refs = OmegaConf.load(
                hf_hub_download(
                    repo_id="facebook/UMA",
                    subfolder="references",
                    filename="form_elem_refs.yaml",
                    cache_dir=CACHE_DIR,
                )
            )["refs"]
            return construct(
                lambda backend_device: UMACalculator._load_checkpoint_file(
                    checkpoint,
                    checkpoint_file,
                    inference_settings=inference_settings,
                    overrides=overrides,
                    device=backend_device,
                    atom_refs=atom_refs,
                    form_elem_refs=form_elem_refs,
                )
            )

        raise ValueError(
            f"Unsupported UMA checkpoint '{checkpoint}'. "
            f"Built-in models: {sorted(pretrained_mlip.available_models)}"
        )

    @staticmethod
    def _load_checkpoint_file(checkpoint_name: str, checkpoint_path: str, **kwargs):
        """Load a UMA checkpoint file exactly as trained, via FAIR-Chem's own loader.

        A compatibility copy is tried only when the installed FAIR-Chem rejects the
        file; it differs from the original only by keys that cannot change
        multi-atom predictions (see `_prepare_compat_checkpoint`).
        """
        try:
            return load_predict_unit(checkpoint_path, **kwargs)
        except (ImportError, OSError, MemoryError):
            # Environment, file-system or memory failures are not checkpoint
            # format problems; a ~1 GB compatibility copy cannot fix them.
            raise
        except Exception as error:
            if _oom(error):
                raise
            # Keep the message only; the traceback would pin the failed load in memory.
            native_error = f"{type(error).__name__}: {error}"
        gc.collect()
        try:
            compat_path = UMACalculator._prepare_compat_checkpoint(checkpoint_name, checkpoint_path)
            predictor = load_predict_unit(compat_path, **kwargs)
        except Exception as compat_error:
            raise RuntimeError(
                f"FAIR-Chem {FAIRCHEM_VERSION} cannot load UMA checkpoint {checkpoint_path!r} "
                f"natively ({native_error}) or through MAPLE's neutral compatibility copy "
                f"({type(compat_error).__name__}: {compat_error}). "
                "Install a FAIR-Chem release that supports this checkpoint."
            ) from compat_error
        warnings.warn(
            f"UMA checkpoint {checkpoint_path!r} is loaded through MAPLE's compatibility copy "
            f"{compat_path!r}; only {UMA_NEUTRAL_TOP_LEVEL_KEYS + UMA_NEUTRAL_BACKBONE_KEYS} and "
            "identity dataset mappings were rewritten.",
            RuntimeWarning,
            stacklevel=2,
        )
        return predictor

    @staticmethod
    def _prepare_compat_checkpoint(checkpoint_name: str, checkpoint_path: str) -> str:
        """Write once, then reuse, a checkpoint copy that older FAIR-Chem can parse.

        Only prediction-neutral keys are rewritten. A non-identity dataset mapping
        or any other unknown key is left in place, so an incompatible FAIR-Chem
        fails loudly instead of silently building a different network. The copy is
        keyed by the source file identity, the FAIR-Chem version and the transform
        version, and is written atomically (temporary file + os.replace) so
        concurrent MAPLE processes never read a partial file.
        """
        source = Path(checkpoint_path).resolve()
        stat = source.stat()
        identity = f"{source}|{stat.st_size}|{stat.st_mtime_ns}|{UMA_COMPAT_TRANSFORM}|{FAIRCHEM_VERSION}"
        digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
        compat_dir = Path(CACHE_DIR) / "maple_compat"
        compat_path = compat_dir / f"{checkpoint_name}-{UMA_COMPAT_TRANSFORM}-{digest}.pt"
        if compat_path.is_file():
            return str(compat_path)

        raw_checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        model_config = raw_checkpoint.model_config
        for key in UMA_NEUTRAL_TOP_LEVEL_KEYS:
            model_config.pop(key, None)

        backbone = model_config.get("backbone", {})
        for key in UMA_NEUTRAL_BACKBONE_KEYS:
            backbone.pop(key, None)
        _identity_mapping_to_list(backbone, "dataset_mapping", "dataset_list")
        for head_config in model_config.get("heads", {}).values():
            _identity_mapping_to_list(head_config, "dataset_mapping", "dataset_names")

        compat_dir.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=f".{compat_path.name}.", suffix=".tmp", dir=compat_dir)
        os.close(handle)
        try:
            torch.save(raw_checkpoint, temporary)
            os.replace(temporary, compat_path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return str(compat_path)

    def __init__(
        self,
        device,
        model: str = "uma",
        overrides=None,
        implicit: Literal["gbsa", "none"] = "none",
        solvent: str = "none",
        task=None,
        size=None,
        checkpoint_path=None,
        inference_settings=None,
        hessian_chunk=None,
        max_gpu_memory=None,
    ):
        if size is not None:
            size = str(size).lower()
        checkpoint = UMA_MODELS_MAP.get(size, size) if size else UMA_MODELS_MAP.get(model, UMA_DEFAULT_SIZE)
        hessian_chunk = self._parse_positive(hessian_chunk, "hessian_chunk", integer=True)
        gpu_cap_off = max_gpu_memory is not None and str(max_gpu_memory).strip().lower() in {"off", "none", "false"}
        max_gpu_memory = None if gpu_cap_off else self._parse_positive(max_gpu_memory, "max_gpu_memory", integer=False)

        if task is not None:
            task = str(task).lower()
            if task not in SUPPORTED_UMA_TASKS:
                raise ValueError(f"Unsupported UMA task: '{task}'. Supported: {sorted(SUPPORTED_UMA_TASKS)}")

        if inference_settings is not None:
            inference_settings = str(inference_settings).lower()
            if inference_settings not in SUPPORTED_UMA_INFERENCE:
                raise ValueError(
                    f"Unsupported UMA inference mode: '{inference_settings}'. "
                    f"Supported: {sorted(SUPPORTED_UMA_INFERENCE)}"
                )

        device = self._normalize_device(device)

        if not importlib.util.find_spec("fairchem"):
            raise ImportError("fairchem-core is not installed. Please install it first.")

        predictor = self._build_predictor(
            checkpoint,
            overrides,
            device,
            checkpoint_path=checkpoint_path,
            inference_settings=inference_settings,
        )
        super().__init__(predict_unit=predictor, task_name=task or "omol")

        self.device = torch.device(device)
        self._predictor_unit = predictor
        self._auto_task = task is None
        self._hessian_chunk = hessian_chunk
        self.hessian = self._default_hessian_mode(predictor.inference_settings, predictor.direct_forces, task)
        self.analytic_implicit_derivatives_admitted = False
        # Set by SetCalculator when a solvent composition is admitted; recorded
        # in every composed analytic Hessian provenance record.
        self.analytic_composition_qualification = None

        # Learned peak-memory coefficients (bytes per graph unit, see
        # _graph_units) and the largest graphs they were measured on.
        self._bytes_per_unit = None
        self._max_units_seen = 0
        self._bytes_per_row_unit = None
        self._max_hessian_units = 0
        self._no_checkpoint_max_units = None
        self._max_gpu_bytes = None
        # torch.cuda memory queries need the explicit index of the bound device.
        if self.device.type == "cuda":
            self._cuda_index = (
                self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
        else:
            self._cuda_index = None
        if self._cuda_index is not None and not gpu_cap_off:
            total = torch.cuda.get_device_properties(self._cuda_index).total_memory
            if max_gpu_memory is None:
                cap = min(_default_gpu_cap_bytes(self._cuda_index), float(total))
            else:
                cap = min(float(max_gpu_memory) * 2**30, float(total))
            # Hard per-process cap (process-wide; excludes the CUDA context):
            # this process raises OOM instead of growing into memory that
            # concurrent GPU jobs need. Every construction sets it anew, so the
            # latest calculator's cap applies. Set max_gpu_memory=<GiB> for
            # shared GPUs.
            self._max_gpu_bytes = cap
            torch.cuda.set_per_process_memory_fraction(cap / total, self._cuda_index)
        elif self._cuda_index is None and max_gpu_memory is not None:
            warnings.warn("UMA option max_gpu_memory applies to CUDA only; ignored on CPU.",
                          RuntimeWarning, stacklevel=2)

        # The shared helper rejects the removed legacy GBSA/QEq constructor and
        # leaves the audited Route 1 correction to SetCalculator.
        init_implicit_solvent(self, implicit, solvent, self.device)

    @staticmethod
    def _default_hessian_mode(settings, direct_forces: bool, task) -> str:
        """Analytic second derivatives are validated for conservative-force UMA
        with default or fast inference on molecules (task omol). Compiled/TF32
        inference, the Triton backends, direct-force checkpoints and explicitly
        periodic tasks keep central differences unless hessian= is set explicitly."""
        if not _analytic_second_derivatives_validated(settings) or direct_forces:
            return "numerical"
        if task is not None and task in PERIODIC_UMA_TASKS:
            return "numerical"
        return "analytic"

    @staticmethod
    def _parse_positive(value, name, *, integer):
        if value is None or str(value).strip().lower() in {"", "auto", "none"}:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"UMA option {name} must be a positive number or 'auto'; got {value!r}.") from exc
        if not np.isfinite(number) or number <= 0 or (integer and not number.is_integer()):
            kind = "positive integer" if integer else "positive number"
            raise ValueError(f"UMA option {name} must be a {kind} or 'auto'; got {value!r}.")
        return int(number) if integer else number

    def _set_task_from_atoms(self, atoms: Atoms) -> None:
        if not self._auto_task:
            return

        if any(atoms.pbc):
            raise ValueError(
                "UMA periodic calculations require an explicit FAIR-Chem task "
                "(for example task=omat, oc20, oc22, oc25, omc, or odac). "
                "MAPLE no longer silently maps every periodic system to task='omat'."
            )

        task = "omol"
        if task == self.task_name:
            return

        self._task = UMATask(task)
        self._task_name = task
        self.implemented_properties = [
            task_obj.property for task_obj in self.predictor.dataset_to_tasks[self.task_name]
        ]
        if "energy" in self.implemented_properties:
            self.implemented_properties.append("free_energy")

        if self._predictor_unit.inference_settings.external_graph_gen:
            r_edges, max_neigh = True, 300
        else:
            r_edges, max_neigh = False, None

        self.a2g = partial(
            AtomicData.from_ase,
            task_name=task,
            r_edges=r_edges,
            r_data_keys=["spin", "charge"],
            max_neigh=max_neigh,
            radius=6.0,
            target_dtype=self._predictor_unit.inference_settings.base_precision_dtype,
        )

    def _validate_task_atoms_compatibility(self, atoms: Atoms) -> None:
        if not any(atoms.pbc):
            return

        if self.task_name == "omol":
            raise ValueError(
                "UMA task='omol' is molecular and must not be used with periodic atoms. "
                "Use an explicit periodic/domain task such as task=omat, oc20, oc22, "
                "oc25, omc, or odac after confirming the system domain."
            )

        if self.task_name not in PERIODIC_UMA_TASKS:
            raise ValueError(
                f"UMA task='{self.task_name}' is not registered as a MAPLE periodic task; "
                f"supported periodic tasks: {sorted(PERIODIC_UMA_TASKS)}."
            )

    def _validate_charge_spin_task_compatibility(self, atoms: Atoms) -> tuple[int, int]:
        charge = self._integer_info(atoms, "charge", 0)
        mult = self._integer_info(atoms, "mult", 1)
        has_charge = charge != 0
        has_open_shell = mult != 1

        if self.task_name == "omol":
            if has_charge or has_open_shell:
                message = (
                    "UMA omol charged/open-shell inputs are passed through to FAIR-Chem, "
                    "but MAPLE has not yet accepted golden numerical tolerances for these "
                    "states; compare against FAIR-Chem/reference calculations before "
                    "production use."
                )
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            return charge, mult

        if has_charge or has_open_shell:
            raise ValueError(
                f"UMA task='{self.task_name}' does not use charge/spin according to "
                "FAIR-Chem's current calculator contract. Remove atoms.info['charge']/"
                "atoms.info['mult'] or use task='omol' for molecular charged/open-shell "
                "calculations."
            )

        return charge, mult

    @staticmethod
    def _integer_info(atoms: Atoms, key: str, default: int) -> int:
        value = atoms.info.get(key, default)
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"UMA requires integer atoms.info['{key}']; got {value!r}.") from exc
        if not numeric_value.is_integer():
            raise ValueError(f"UMA requires integer atoms.info['{key}']; got {value!r}.")
        return int(numeric_value)

    # ------------------------------------------------------------------
    # Hessian: analytic (gas autograd + admitted solvent Hessian) or numerical
    # ------------------------------------------------------------------
    def require_analytic_gas_hessian(self) -> None:
        """Raise unless this predictor's energy can be differentiated twice by MAPLE."""
        unit = self._predictor_unit
        settings = unit.inference_settings
        if not _analytic_second_derivatives_validated(settings):
            raise NotImplementedError(
                "Analytic UMA Hessians are validated only for inference=default or "
                "fast (eager FP32 on FAIR-Chem's general backend; no compile, TF32 or "
                "Triton umas_fast_* kernels); use hessian=numerical with inference=turbo "
                "or compile."
            )
        if unit.direct_forces:
            raise NotImplementedError(
                "This UMA checkpoint predicts forces directly; their Jacobian is not the "
                "Hessian of its energy head. Use hessian=numerical."
            )
        if not self._auto_task and self.task_name in PERIODIC_UMA_TASKS:
            raise NotImplementedError(
                f"Analytic UMA Hessians are validated for molecular task='omol' only; "
                f"task='{self.task_name}' needs hessian=numerical."
            )

    def prepare_analytic_derivatives(self) -> None:
        """SetCalculator hook before an analytic implicit-solvent composition."""
        self.require_analytic_gas_hessian()

    def get_hessian(self, atoms: Atoms, delta: float | None = None) -> np.ndarray:
        """Cartesian Hessian of the complete reported potential in Hartree/Å².

        `hessian="analytic"` differentiates the UMA energy twice by autograd and,
        when a solvent correction is attached and admitted, adds that
        correction's analytic Hessian of the same additive scalar.
        `hessian="numerical"` central-differences the complete gas-plus-solvent
        force. Both zero the rows and columns of FixAtoms-constrained atoms.
        """
        self.last_numerical_hessian_diagnostics = None
        self.last_analytic_hessian_provenance = None
        if self.hessian == "numerical":
            return self._numerical_hessian(atoms, delta)
        if self.hessian != "analytic":
            raise ValueError(f"Unknown hessian mode: {self.hessian!r}")
        correction = getattr(self, "solvent_correction", None)
        if correction is not None and self.analytic_implicit_derivatives_admitted is not True:
            raise NotImplementedError(
                IMPLICIT_SOLVENT_FORCE_ERROR
                + " UMA analytic composition with this solvent correction was not "
                "admitted; use hessian=numerical for the complete composed-force path."
            )
        try:
            gas_hessian = self._analytic_hessian(atoms)
        except Exception as error:
            if not _oom(error):
                raise
        else:
            return self._compose_analytic_hessian(atoms, gas_hessian)
        # Out of memory in the forward pass or with a one-row block. Leaving the
        # handler first drops the traceback that pins the failed graph; central
        # differences of the complete force then need one force call at a time.
        self._release_memory()
        warnings.warn(
            "UMA analytic Hessian ran out of memory (forward pass or one-row block); "
            "using numerical central differences of the complete force for this structure.",
            RuntimeWarning,
            stacklevel=2,
        )
        self.hessian_fallbacks += 1  # reported with the numerical diagnostics
        return self._numerical_hessian(atoms, delta)

    def _compose_analytic_hessian(self, atoms: Atoms, gas_hessian) -> np.ndarray:
        hessian = np.asarray(gas_hessian, dtype=np.float64)
        expected_shape = (3 * len(atoms),) * 2
        if hessian.shape != expected_shape or not np.isfinite(hessian).all():
            raise ValueError("The analytic gas Hessian must be a finite (3N, 3N) array.")
        correction = getattr(self, "solvent_correction", None)
        if correction is None:
            self.last_analytic_hessian_provenance = {
                "composition": "gas-analytic",
                "gas_backend": type(self).__name__,
            }
            return hessian
        solvent_hessian_fn = getattr(correction, "get_hessian", None)
        if not callable(solvent_hessian_fn):
            raise NotImplementedError(
                IMPLICIT_SOLVENT_FORCE_ERROR
                + " The attached correction has no admitted analytic solvent Hessian; "
                "use hessian=numerical for the complete composed-force fallback."
            )
        solvent_hessian = np.asarray(solvent_hessian_fn(atoms), dtype=np.float64)
        if solvent_hessian.shape != expected_shape or not np.isfinite(solvent_hessian).all():
            raise ValueError("The analytic solvent Hessian must be a finite (3N, 3N) array.")
        hessian = hessian + solvent_hessian
        self._zero_fixed_rows(atoms, hessian)
        solvent_provenance = dict(getattr(correction, "last_derivative_provenance", {}) or {})
        solvent_provider = str(solvent_provenance.get("provider", "solvent"))
        self.last_analytic_hessian_provenance = {
            "composition": f"gas-analytic+{solvent_provider}-analytic",
            "gas_backend": type(self).__name__,
            "qualification": self.analytic_composition_qualification,
            "solvent": solvent_provenance,
        }
        return hessian

    def _numerical_hessian(self, atoms: Atoms, delta: float | None) -> np.ndarray:
        """Numerical Hessian of the complete gas-plus-solvent force."""
        correction = getattr(self, "solvent_correction", None)
        if correction is not None and "forces" not in set(
            getattr(correction, "supported_properties", {"energy"})
        ):
            raise NotImplementedError(IMPLICIT_SOLVENT_FORCE_ERROR)

        prepare = getattr(self, "prepare_numerical_derivatives", None)
        backend_hint = prepare() if callable(prepare) else None
        resolve_outer_step = getattr(
            correction, "resolve_outer_curvature_step", None
        )
        if callable(resolve_outer_step):
            numerical_solvent = getattr(correction, "force_mode", None) == "numerical"
            delta = resolve_outer_step(
                task_delta=None if numerical_solvent else delta,
                backend_hint=backend_hint,
                task=getattr(correction, "task", "freq"),
            )
            preflight = getattr(
                correction, "preflight_cartesian_outer_displacements", None
            )
            if callable(preflight):
                preflight(atoms, delta)
        elif delta is None:
            delta = 0.002 if backend_hint is None else backend_hint

        reserve_operation = getattr(
            getattr(correction, "provider", None),
            "reserve_force_operation",
            None,
        )
        operation_context = (
            reserve_operation(
                atom_count=len(atoms),
                force_call_count=6 * len(atoms),
                operation=(
                    "frequency"
                    if getattr(correction, "task", "freq") == "freq"
                    else "prfo-hessian"
                ),
            )
            if callable(reserve_operation)
            else nullcontext()
        )
        with operation_context:
            hessian, diagnostics = numerical_hessian_from_atoms(
                self, atoms, delta, return_diagnostics=True
            )
        if not np.isfinite(hessian).all():
            raise ValueError("Numerical Hessian contains non-finite values.")
        self.last_numerical_hessian_diagnostics = dict(diagnostics)
        if self.hessian == "analytic":
            self.last_numerical_hessian_diagnostics["analytic_oom_fallbacks"] = self.hessian_fallbacks
        if correction is not None and hasattr(
            correction, "last_outer_curvature_resolution"
        ):
            self.last_numerical_hessian_diagnostics["outer_step_resolution"] = dict(
                correction.last_outer_curvature_resolution
            )
        return hessian

    @staticmethod
    def _zero_fixed_rows(atoms: Atoms, hessian: np.ndarray) -> None:
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                for index in constraint.get_indices():
                    hessian[3 * index:3 * index + 3] = 0.0
                    hessian[:, 3 * index:3 * index + 3] = 0.0

    # ------------------------------------------------------------------
    # Batched energies and forces (MAPLE calculate_many contract)
    # ------------------------------------------------------------------
    def _batch_key(self, atoms: Atoms):
        # One FAIR-Chem batch holds members with the same periodicity, charge
        # and multiplicity, matching the single-structure input contract.
        return (
            bool(np.any(atoms.pbc)),
            self._integer_info(atoms, "charge", 0),
            self._integer_info(atoms, "mult", 1),
        )

    def _member_atoms(self, atoms: Atoms) -> Atoms:
        """Validated copy carrying FAIR-Chem's charge/spin keys, as calculate() builds it."""
        self._set_task_from_atoms(atoms)
        self._validate_task_atoms_compatibility(atoms)
        charge, mult = self._validate_charge_spin_task_compatibility(atoms)
        member = atoms.copy()
        member.info["spin"] = mult
        member.info["charge"] = charge
        self._check_atoms_pbc(member)
        self.predictor.validate_atoms_data(member, self.task_name)
        return member

    def _graph_units(self, atoms: Atoms) -> int:
        """Atoms plus directed neighbour pairs inside the model cutoff.

        Activation memory of the message-passing graph scales with this count,
        so learned memory coefficients transfer between system sizes better
        than per-atom ones (edges per atom grow with molecular size).
        """
        backbone = self._predictor_unit.model.module.backbone
        cutoff = float(getattr(backbone, "cutoff", 6.0))
        if not np.any(atoms.pbc) and len(atoms) <= 1000:
            positions = atoms.positions
            distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
            neighbours = ((distances < cutoff).sum(axis=1) - 1).astype(int)
        else:
            from ase.neighborlist import neighbor_list

            neighbours = np.bincount(neighbor_list("i", atoms, cutoff), minlength=len(atoms))
        max_neighbors = getattr(backbone, "max_neighbors", None)
        if max_neighbors:
            neighbours = np.minimum(neighbours, int(max_neighbors))
        return len(atoms) + int(neighbours.sum())

    @staticmethod
    def _isolated_atom(atoms: Atoms) -> bool:
        # FAIR-Chem predicts non-periodic single atoms through a separate path
        # that requires them to be batched alone.
        return len(atoms) == 1 and not np.any(atoms.pbc)

    def calculate_many(
        self,
        atoms_list,
        properties=("energy", "forces"),
    ) -> BatchResult:
        """Gas energies/forces of many structures per UMA forward pass.

        Members go through the same `a2g` conversion and `predict()` call as
        calculate(); FAIR-Chem concatenates them into one graph with no
        inter-member edges, so each result is independent of its batch
        neighbours up to float32 summation order (~1e-6 relative). An attached
        solvent correction is added to every member exactly once, as in
        calculate(). Merged-MOLE (turbo) inference keeps per-structure calls.
        """
        _, want_energy, want_forces, request = normalize_energy_forces_request(properties)
        if not request:
            return BatchResult()
        atoms_list = list(atoms_list)
        if not atoms_list:
            return empty_batch_result(want_energy, want_forces)
        reject_implicit_solvent_derivatives(self, request)
        if self._predictor_unit.inference_settings.merge_mole:
            # Merged MOLE experts accept one system of the merged composition
            # per prediction; keep the validated single-structure path.
            return sequential_calculate_many(self, atoms_list, request, want_energy, want_forces)

        energies = np.empty(len(atoms_list), dtype=np.float64)
        forces: list = [None] * len(atoms_list)
        groups: dict = {}
        for index, atoms in enumerate(atoms_list):
            groups.setdefault(self._batch_key(atoms), []).append(index)
        for indices in groups.values():
            group_energies, group_forces = self._gas_batch([atoms_list[i] for i in indices])
            for position, index in enumerate(indices):
                energies[index] = group_energies[position]
                forces[index] = group_forces[position]

        correction = getattr(self, "solvent_correction", None)
        if correction is not None:
            add_solvent_batch(
                self,
                correction,
                atoms_list,
                energies,
                forces,
                want_energy=True,
                want_forces=want_forces,
                force_error_message=IMPLICIT_SOLVENT_FORCE_ERROR,
            )
        return BatchResult(
            energies=energies if want_energy else None,
            forces=forces if want_forces else None,
        )

    def _gas_batch(self, atoms_list):
        """Gas energies (Hartree) and forces (Hartree/Å), sub-batched by measured memory use."""
        members = [self._member_atoms(atoms) for atoms in atoms_list]
        units = [self._graph_units(member) for member in members]
        energies, forces = [None] * len(members), [None] * len(members)
        start, cap = 0, len(members)
        while start < len(members):
            size = self._members_per_pass(members, units, start, cap)
            out_of_memory = False
            try:
                chunk_energies, chunk_forces = self._predict_members(
                    members[start:start + size], units[start:start + size])
            except Exception as error:
                if not _oom(error) or size == 1:
                    raise
                out_of_memory = True
            if out_of_memory:
                # Released only after the handler, when the traceback no longer
                # pins the failed pass's activations.
                self._release_memory()
                if self.device.type == "cuda":
                    failed = sum(units[start:start + size])
                    self._bytes_per_unit = max(self._bytes_per_unit or 0.0, self._gpu_budget() / failed)
                cap = max(1, size // 2)
                continue
            energies[start:start + size] = chunk_energies
            forces[start:start + size] = chunk_forces
            start += size
        return energies, forces

    def _members_per_pass(self, members, units, start: int, cap: int) -> int:
        """Members for the next forward pass: unit budget on CPU, learned bytes/unit on CUDA."""
        if self._isolated_atom(members[start]):
            return 1
        if self.device.type == "cuda":
            if not self._bytes_per_unit or units[start] > 1.2 * self._max_units_seen:
                return 1  # probe pass for an unseen system size
            limit = self._gpu_budget() / self._bytes_per_unit
        else:
            limit = UMA_CPU_MAX_BATCH_UNITS
        size, used = 0, 0
        for index in range(start, min(start + cap, len(members))):
            if size and (
                used + units[index] > limit
                or self._isolated_atom(members[index])
                or (self.device.type == "cuda" and units[index] > 1.2 * self._max_units_seen)
            ):
                break
            size += 1
            used += units[index]
        return max(size, 1)

    def _predict_members(self, members, units):
        """One FAIR-Chem predict() over a batch; returns Hartree energies and forces."""
        batch = atomicdata_list_to_batch([self.a2g(member) for member in members])
        # FAIR-Chem moves the weights to the device on its first prediction; a
        # peak measured across that call is not activation memory.
        cuda = self.device.type == "cuda" and self._predictor_unit.lazy_model_intialized
        if cuda:
            torch.cuda.reset_peak_memory_stats(self._cuda_index)
            baseline = torch.cuda.memory_allocated(self._cuda_index)
        prediction = self.predictor.predict(batch)
        energies = prediction["energy"].detach().cpu().numpy().astype(np.float64) * EV2HARTREE
        forces = prediction["forces"].detach().cpu().numpy().astype(np.float64) * EV2HARTREE
        del prediction
        if cuda:
            peak = max(torch.cuda.max_memory_allocated(self._cuda_index) - baseline, 1)
            self._bytes_per_unit = max(self._bytes_per_unit or 0.0, peak / sum(units))
            self._max_units_seen = max(self._max_units_seen, max(units))
        offsets = np.cumsum([0] + [len(member) for member in members])
        return (
            [float(energy) for energy in energies],
            [forces[offsets[i]:offsets[i + 1]].copy() for i in range(len(members))],
        )

    # ------------------------------------------------------------------
    # Analytic gas Hessian
    # ------------------------------------------------------------------
    def _analytic_hessian(self, atoms: Atoms) -> np.ndarray:
        """H_ij = ∂²E_UMA/∂x_i∂x_j (Hartree/Å²) by double autograd of the UMA energy.

        H is the Jacobian of the same energy gradient MAPLE uses as forces, so the
        analytic and numerical modes differ only by the truncation and float32
        rounding error of finite differences. Rows are evaluated in blocks: one
        reverse pass per unit vector e_r, vectorised with torch.vmap
        (`autograd.grad(..., is_grads_batched=True)`). Block sizes follow measured
        memory use and halve on out-of-memory; see `_hessian_rows`. The result is
        symmetrised, like the finite-difference Hessian, before FixAtoms rows and
        columns are zeroed. The solvent term is added by `get_hessian`.
        """
        self.require_analytic_gas_hessian()
        member = self._member_atoms(atoms)
        n_coord = 3 * len(member)
        fixed = {
            int(index)
            for constraint in atoms.constraints
            if isinstance(constraint, FixAtoms)
            for index in constraint.get_indices()
        }
        if len(member) == 1:
            # An isolated atom's energy does not depend on its position.
            hessian = np.zeros((3, 3))
        else:
            rows = [3 * i + k for i in range(len(member)) if i not in fixed for k in range(3)]
            gradient = positions = None
            try:
                _energy, gradient, positions = self._energy_gradient_graph(member)
                del _energy
                hessian = self._hessian_rows(gradient, positions, n_coord, self._graph_units(member), rows)
            finally:
                del gradient, positions
                self._release_memory()
            hessian = 0.5 * (hessian + hessian.T) * EV2HARTREE
        for index in fixed:
            hessian[3 * index:3 * index + 3] = 0.0
            hessian[:, 3 * index:3 * index + 3] = 0.0
        return hessian

    def _energy_gradient_graph(self, member: Atoms):
        """(E [eV], ∂E/∂x [eV/Å]) with the gradient's graph retained for second derivatives.

        E is assembled exactly as MLIPPredictUnit.predict() does: the energy head's
        normalized output is de-normalized and the element reference energies are
        added back. FAIR-Chem's own force head differentiates with
        create_graph=False in eval mode, so for this one forward its force/stress
        regression is switched off and MAPLE differentiates the energy itself.
        """
        unit = self._predictor_unit
        data = self.a2g(member)
        if not unit.lazy_model_intialized:  # FAIR-Chem attribute name
            unit.predict(data)  # one-time MOLE/device/dtype preparation via the public path
        device_data = data.to(unit.device).clone()
        dtype = unit.inference_settings.base_precision_dtype
        for key, value in device_data:
            if torch.is_tensor(value) and value.is_floating_point():
                device_data[key] = value.to(dtype)
        positions = device_data.pos.detach().requires_grad_(True)
        device_data.pos = positions
        unit.model.module.on_predict_check(device_data)

        # Every distinct regress_config, not only the backbone's: merged MOLE
        # (inference=fast) works on a deep copy of the backbone while the energy
        # head keeps the original config, which would still differentiate
        # forces and stress itself (w.r.t. a cell that does not require grad).
        configs = {}
        for module in unit.model.modules():
            config = getattr(module, "regress_config", None)
            if config is not None:
                configs[id(config)] = config
        saved = {key: (config.forces, config.stress, config.hessian) for key, config in configs.items()}
        # Activation checkpointing only trades memory for recomputation; the
        # graph kept for second derivatives is cheaper without it (measured on
        # UMA-S-1.1: 13 % faster, 13 % less memory per Hessian row, |ΔH| < 1e-6
        # Hartree/Å²). The blocks expose it as `activation_checkpoint_chunk_size`.
        checkpointed = [
            (module, module.activation_checkpoint_chunk_size)
            for module in unit.model.modules()
            if getattr(module, "activation_checkpoint_chunk_size", None) is not None
        ]
        for config in configs.values():
            config.forces = config.stress = config.hessian = False
        for module, _chunk in checkpointed:
            module.activation_checkpoint_chunk_size = None
        try:
            with torch.enable_grad():
                output = unit.model(device_data)
        finally:
            for key, config in configs.items():
                config.forces, config.stress, config.hessian = saved[key]
            for module, chunk in checkpointed:
                module.activation_checkpoint_chunk_size = chunk

        task = next(t for t in unit.dataset_to_tasks[self.task_name] if t.property == "energy")
        energy = task.normalizer.denorm(output[task.name][task.property])
        if task.element_references is not None:
            energy = task.element_references.undo_refs(device_data, energy)
        (gradient,) = torch.autograd.grad(energy.sum(), positions, create_graph=True)
        return energy.sum(), gradient.reshape(-1), positions

    def get_hvp(self, atoms: Atoms, n: np.ndarray):
        """(Hn [Hartree/Å²], forces [Hartree/Å], energy [Hartree]) of the complete potential.

        The gas term is one extra reverse pass through the UMA energy gradient
        (no dense Hessian). An attached solvent contributes its admitted
        directional derivatives of the same additive scalar.
        """
        correction = getattr(self, "solvent_correction", None)
        if correction is not None and self.analytic_implicit_derivatives_admitted is not True:
            raise NotImplementedError(
                IMPLICIT_SOLVENT_FORCE_ERROR
                + " UMA analytic implicit-solvent derivatives were not admitted."
            )
        self.require_analytic_gas_hessian()
        member = self._member_atoms(atoms)
        direction = np.asarray(n, dtype=np.float64).reshape(-1)
        if direction.shape != (3 * len(member),):
            raise ValueError("UMA HVP direction must have 3N components.")
        energy = gradient = positions = None
        try:
            energy, gradient, positions = self._energy_gradient_graph(member)
            vector = torch.as_tensor(direction, dtype=gradient.dtype, device=gradient.device)
            (hvp,) = torch.autograd.grad(gradient @ vector, positions)
            hvp = hvp.reshape(-1).detach().cpu().numpy().astype(np.float64) * EV2HARTREE
            forces = -gradient.detach().cpu().numpy().astype(np.float64) * EV2HARTREE
            total_energy = float(energy.detach().cpu()) * EV2HARTREE
        finally:
            del energy, gradient, positions
            self._release_memory()
        self.last_hvp_provenance = {"composition": "uma-gas-analytic"}
        if correction is not None:
            directional_fn = getattr(correction, "get_directional_derivatives", None)
            if not callable(directional_fn):
                raise NotImplementedError(
                    "The attached solvent correction has no admitted directional "
                    "derivative backend; use Dimer use_hvp=false."
                )
            solvent = directional_fn(atoms, direction)
            hvp = hvp + np.asarray(solvent.hvp_hartree_per_angstrom2, dtype=np.float64).reshape(-1)
            forces = forces + np.asarray(
                solvent.forces_hartree_per_angstrom, dtype=np.float64
            ).reshape(-1)
            total_energy += float(solvent.energy_hartree)
            self.last_hvp_provenance = {
                "composition": "uma-gas-analytic+torch-obc2-directional",
                "qualification": self.analytic_composition_qualification,
                "solvent": dict(solvent.provenance),
            }
        return hvp, forces, total_energy

    def _hessian_rows(self, gradient, positions, n_coord: int, units: int, rows) -> np.ndarray:
        """Rows `rows` of ∂(∂E/∂x)/∂x in eV/Å² (other rows zero), in memory-bounded vmap blocks."""
        hessian = np.zeros((n_coord, n_coord))
        cuda = self.device.type == "cuda"
        vmapped = True
        done = 0
        block = self._hessian_block_size(len(rows), units)
        while done < len(rows):
            size = min(block, len(rows) - done)
            index = rows[done:done + size]
            failure = None
            try:
                if cuda:
                    torch.cuda.reset_peak_memory_stats(self._cuda_index)
                    baseline = torch.cuda.memory_allocated(self._cuda_index)
                values = self._hessian_block(gradient, positions, index, vmapped)
            except Exception as error:
                if _oom(error):
                    if size == 1:
                        raise
                    failure = "out of memory"
                elif vmapped and isinstance(error, RuntimeError):
                    failure = f"{type(error).__name__}: {error}"
                else:
                    raise
            if failure == "out of memory":
                # After the handler, so the failed block's buffers are unpinned.
                self._release_memory()
                block = max(1, size // 2)
                if self._hessian_chunk is not None:
                    warnings.warn(
                        f"UMA hessian_chunk={self._hessian_chunk} does not fit in memory; using {block}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._hessian_chunk = block
                elif cuda:
                    # Never plan this many rows again for a graph this large.
                    self._bytes_per_row_unit = max(
                        self._bytes_per_row_unit or 0.0, self._gpu_budget() / ((size - 1) * units))
                continue
            if failure is not None:
                # An operator without a vmap rule: one reverse pass per row.
                warnings.warn(
                    f"UMA analytic Hessian falls back to row-by-row autograd: {failure}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                vmapped, block = False, 1
                continue
            hessian[index] = values
            done += size
            if cuda and vmapped and self._hessian_chunk is None:
                peak = max(torch.cuda.max_memory_allocated(self._cuda_index) - baseline, 1)
                self._bytes_per_row_unit = max(self._bytes_per_row_unit or 0.0, peak / (size * units))
                self._max_hessian_units = max(self._max_hessian_units, units)
                block = self._hessian_block_size(len(rows), units)
        return hessian

    def _hessian_block_size(self, n_rows: int, units: int) -> int:
        if self._hessian_chunk is not None:
            return min(self._hessian_chunk, n_rows)
        if self.device.type != "cuda":
            return min(UMA_CPU_HESSIAN_ROWS, n_rows)
        if not self._bytes_per_row_unit or units > 1.2 * self._max_hessian_units:
            return min(UMA_GPU_PROBE_ROWS, n_rows)  # probe block for an unseen graph size
        return int(min(n_rows, max(1, self._gpu_budget() // (self._bytes_per_row_unit * units))))

    @staticmethod
    def _hessian_block(gradient, positions, index, vmapped: bool) -> np.ndarray:
        """Hessian rows `index` (eV/Å²) as float64, one vmapped reverse pass or one row."""
        size = len(index)
        if vmapped:
            basis = torch.zeros((size, gradient.numel()), dtype=gradient.dtype, device=gradient.device)
            basis[torch.arange(size), torch.as_tensor(index)] = 1.0
            (values,) = torch.autograd.grad(
                gradient, positions, grad_outputs=basis, retain_graph=True, is_grads_batched=True)
        else:
            (values,) = torch.autograd.grad(gradient[index[0]], positions, retain_graph=True)
        return values.reshape(size, -1).detach().cpu().numpy().astype(np.float64)

    def _gpu_budget(self) -> float:
        """Bytes one chunk may use now: a fraction of device memory free to all processes."""
        free, _total = torch.cuda.mem_get_info(self._cuda_index)
        cached = torch.cuda.memory_reserved(self._cuda_index) - torch.cuda.memory_allocated(self._cuda_index)
        budget = UMA_GPU_FREE_MEMORY_FRACTION * (free + cached) - UMA_GPU_RESERVE_BYTES
        if self._max_gpu_bytes is not None:
            budget = min(
                budget,
                self._max_gpu_bytes - torch.cuda.memory_allocated(self._cuda_index) - UMA_GPU_RESERVE_BYTES,
            )
        return max(float(budget), 1.0)

    def _release_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Single structure
    # ------------------------------------------------------------------
    def _checkpointed_modules(self) -> list:
        """Message blocks that currently recompute activations in the backward pass."""
        unit = self._predictor_unit
        # The first prediction merges/compiles the model; leave it to FAIR-Chem
        # so that a merged copy never inherits a temporarily switched-off block.
        if not getattr(unit, "lazy_model_intialized", False):  # FAIR-Chem attribute name
            return []
        cached = getattr(self, "_checkpoint_blocks", None)
        if cached is None or cached[0] is not unit.model:
            blocks = [m for m in unit.model.modules() if hasattr(m, "activation_checkpoint_chunk_size")]
            cached = self._checkpoint_blocks = (unit.model, blocks)
        return [block for block in cached[1] if block.activation_checkpoint_chunk_size is not None]

    def _fits_without_checkpointing(self, units: int) -> bool:
        cap = getattr(self, "_no_checkpoint_max_units", None)
        if cap is not None and units > cap:
            return False
        if self.device.type == "cuda":
            needed = UMA_NO_CHECKPOINT_BASE_BYTES + UMA_NO_CHECKPOINT_BYTES_PER_UNIT * units
            return needed <= self._gpu_budget()
        return units <= UMA_CPU_NO_CHECKPOINT_MAX_UNITS

    def _skip_checkpointing(self, atoms: Atoms) -> bool:
        if not self._checkpointed_modules():
            return False
        if not np.any(atoms.pbc):
            # All pairs bound the graph of a molecule without periodic images and
            # avoid the O(N²) neighbour count; periodic images can exceed it.
            n = len(atoms)
            backbone = self._predictor_unit.model.module.backbone
            max_neighbors = int(getattr(backbone, "max_neighbors", None) or n)
            if self._fits_without_checkpointing(n + n * min(n - 1, max_neighbors)):
                return True
        return self._fits_without_checkpointing(self._graph_units(atoms))

    def _model_calculate(self, atoms, properties, system_changes) -> None:
        """FAIR-Chem's calculate, without activation checkpointing when it fits."""
        if self._skip_checkpointing(atoms):
            modules = self._checkpointed_modules()
            chunks = [module.activation_checkpoint_chunk_size for module in modules]
            out_of_memory = False
            try:
                for module in modules:
                    module.activation_checkpoint_chunk_size = None
                super().calculate(atoms, properties, system_changes)
                return
            except Exception as error:
                if not _oom(error):
                    raise
                out_of_memory = True
            finally:
                for module, chunk in zip(modules, chunks):
                    module.activation_checkpoint_chunk_size = chunk
            if out_of_memory:
                # Released only after the handler; this size keeps checkpointing.
                units = self._graph_units(atoms) - 1
                cap = getattr(self, "_no_checkpoint_max_units", None)
                self._no_checkpoint_max_units = units if cap is None else min(cap, units)
                self._release_memory()
        super().calculate(atoms, properties, system_changes)

    def calculate(self, atoms=None, properties=None, system_changes=None):
        properties = reject_implicit_solvent_derivatives(self, properties)
        system_changes = all_changes if system_changes is None else system_changes

        if atoms is None:
            atoms = getattr(self, "atoms", None)
        if atoms is None:
            raise ValueError("UMACalculator.calculate requires an Atoms object.")

        requested = {str(prop).lower() for prop in properties}
        if requested & {"stress", "stresses", "virial", "virials"}:
            raise NotImplementedError(
                "UMA stress/virial output is not unit-converted by MAPLE yet; "
                "request energy/forces only until stress units are validated."
            )

        self._set_task_from_atoms(atoms)
        self._validate_task_atoms_compatibility(atoms)
        charge, mult = self._validate_charge_spin_task_compatibility(atoms)

        calc_atoms = atoms.copy()
        calc_atoms.info["spin"] = mult
        calc_atoms.info["charge"] = charge

        self._model_calculate(calc_atoms, properties, system_changes)

        # FAIR-Chem returns eV and eV/Å. CalcABC's single result writer converts
        # to Hartree, adds an attached solvent correction exactly once (energy
        # and, when present, forces) and records structured solvation and
        # execution provenance, as for every CalcABC backend.
        gas_forces = self.results.get("forces")
        correction = getattr(self, "solvent_correction", None)
        if correction is not None and "forces" not in set(
            getattr(correction, "supported_properties", {"energy"})
        ):
            # FAIR-Chem always returns forces. An energy-only solvent (CHA-GB)
            # has no consistent force, and gas-only forces must never be
            # reported beside a solvated energy; forces were not requested
            # (reject_implicit_solvent_derivatives above).
            gas_forces = None
        try:
            CalcABC._finalize_results(
                self,
                calc_atoms,
                energy=float(self.results["energy"]),
                forces=None if gas_forces is None else np.asarray(gas_forces, dtype=np.float64),
                unit=self.MODEL_ENERGY_UNIT,
            )
        except BaseException:
            # Never leave FAIR-Chem's raw eV results behind a failed composition.
            self.results = {}
            raise

        # FAIR-Chem's check_state treats any atoms.info difference as a change.
        # The copy stored by super().calculate carries the added "spin"/"charge"
        # keys, so every later get_* call reran the model (E then F = two full
        # evaluations per optimizer step). Store the caller's state instead; a
        # real change of the caller's charge/mult info still recalculates.
        self.atoms = atoms.copy()
        return self.results
