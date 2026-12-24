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
from typing import Literal

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.constraints import FixAtoms

try:
    from fairchem.core import __version__ as FAIRCHEM_VERSION
    from fairchem.core import pretrained_mlip
    from fairchem.core._config import CACHE_DIR
    from fairchem.core.calculate.ase_calculator import AtomicData, FAIRChemCalculator, UMATask
    from fairchem.core.common.distutils import CURRENT_DEVICE_TYPE_STR
    from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
    from fairchem.core.units.mlip_unit import load_predict_unit
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings as FairChemInferenceSettings
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
except ImportError:
    raise ImportError("fairchem-core is not installed. Please install it first.")

from ...device import checked_cuda_name
from .._batch import _oom
from ..calculator_base import (
    EV2HARTREE,
    init_implicit_solvent,
    numerical_hessian_from_atoms,
    reject_implicit_solvent_derivatives,
    register_calculator,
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
SUPPORTED_UMA_INFERENCE = {"default", "turbo", "fp32_fast", "fp32_gpu", "fp32_turbo"}
CUDA_ONLY_UMA_INFERENCE = {"turbo", "fp32_gpu", "fp32_turbo"}
_FAIRCHEM_DEVICE_BINDING_LOCK = threading.RLock()

# GPU default and CPU fallback for FAIR Chemistry's inference path. "default"
# is the general-purpose backend; "turbo" speeds up fixed-composition workloads
# (NEB / TS / freq) on CUDA but routes through Triton kernels unavailable on
# CPU. Users override via `model=uma(...,inference=turbo)`; CPU coerces to
# default regardless.
UMA_INFERENCE_SETTINGS = "default"
UMA_CPU_INFERENCE_SETTINGS = "default"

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
# Without an explicit max_gpu_memory, a process never grows beyond this fraction
# of the device memory that was free when its calculator was built.
UMA_GPU_DEFAULT_CAP_FRACTION = 0.9
UMA_CPU_MAX_BATCH_UNITS = 32768
UMA_CPU_HESSIAN_ROWS = 16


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
    capability attrs + calculate + get_hessian + get_hvp where required).

    Explicit `task=` is respected. When `task` is omitted, MAPLE only infers
    `omol` for non-periodic systems; periodic UMA requires an explicit FAIR-Chem
    task because `pbc -> omat` is too broad for production use.
    """

    MODEL_NAMES = ("uma",)
    MODEL_ENERGY_UNIT = "eV"
    # "analytic": second derivatives of the UMA energy by double autograd
    # (default). "numerical": central differences of UMA forces.
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    SUPPORTS_CHARGE_MULT = True
    SUPPORTS_PBC = True
    CHECKPOINT_FILENAME = None
    REQUIRES_LOCAL_MODEL_FILE = False
    OPTION_KEYS = (
        'task',
        'size',
        'checkpoint_path',
        'inference',
        'overrides',
        'hessian_chunk',
        'max_gpu_memory',
    )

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
    def _normalize_device(device):
        device_name = str(device).strip().lower()
        if device_name == "cpu":
            return device_name
        return checked_cuda_name(device_name)

    @staticmethod
    def _resolve_inference_settings(inference_settings, device: str):
        """Translate MAPLE inference mode names into FAIR-Chem presets or strict-FP32 InferenceSettings."""
        if device == "cpu":
            if inference_settings in CUDA_ONLY_UMA_INFERENCE:
                warnings.warn(
                    f"UMA '{inference_settings}' inference requires CUDA; falling back to 'default' on CPU.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return UMA_CPU_INFERENCE_SETTINGS
            if inference_settings is None:
                return UMA_CPU_INFERENCE_SETTINGS
        elif inference_settings is None:
            return UMA_INFERENCE_SETTINGS

        if inference_settings == "fp32_fast":
            return FairChemInferenceSettings(
                tf32=False,
                activation_checkpointing=False,
                merge_mole=False,
                compile=False,
                use_quaternion_wigner=True,
                base_precision_dtype=torch.float32,
            )
        if inference_settings == "fp32_gpu":
            return FairChemInferenceSettings(
                tf32=False,
                activation_checkpointing=False,
                merge_mole=True,
                compile=False,
                execution_mode="umas_fast_gpu",
                use_quaternion_wigner=True,
                base_precision_dtype=torch.float32,
            )
        if inference_settings == "fp32_turbo":
            return FairChemInferenceSettings(
                tf32=False,
                activation_checkpointing=False,
                merge_mole=True,
                compile=True,
                execution_mode="umas_fast_gpu",
                use_quaternion_wigner=True,
                base_precision_dtype=torch.float32,
            )
        return inference_settings

    @staticmethod
    def _build_predictor(
        checkpoint: str,
        overrides,
        device: str,
        checkpoint_path=None,
        inference_settings=None,
    ):
        device = UMACalculator._normalize_device(device)
        inference_settings = UMACalculator._resolve_inference_settings(inference_settings, device)

        # FAIR-Chem accepts a backend type and resolves the ordinal from the
        # current CUDA context. Its device-type override is process-wide.
        requested = torch.device(device)

        def construct(loader, *args, **kwargs):
            with _FAIRCHEM_DEVICE_BINDING_LOCK:
                previous = os.environ.get(CURRENT_DEVICE_TYPE_STR)
                try:
                    os.environ[CURRENT_DEVICE_TYPE_STR] = requested.type
                    context = torch.cuda.device(requested.index) if requested.type == "cuda" else nullcontext()
                    with context:
                        predictor = loader(
                            *args, device=requested.type, inference_settings=inference_settings,
                            overrides=overrides, **kwargs,
                        )
                        actual = torch.device(str(predictor.device))
                finally:
                    if previous is None:
                        os.environ.pop(CURRENT_DEVICE_TYPE_STR, None)
                    else:
                        os.environ[CURRENT_DEVICE_TYPE_STR] = previous
            if actual != requested:
                raise RuntimeError(
                    f"FAIR-Chem did not honor the requested UMA device: requested {requested}, constructed {actual}."
                )
            return predictor

        if checkpoint_path and os.path.isfile(checkpoint_path):
            return construct(UMACalculator._load_checkpoint_file, checkpoint, checkpoint_path)

        if checkpoint in pretrained_mlip.available_models:
            return construct(pretrained_mlip.get_predict_unit, checkpoint)

        if os.path.isfile(checkpoint):
            return construct(UMACalculator._load_checkpoint_file, Path(checkpoint).stem, checkpoint)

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
                UMACalculator._load_checkpoint_file, checkpoint, checkpoint_file,
                atom_refs=atom_refs, form_elem_refs=form_elem_refs,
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
        except Exception as error:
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

        if inference_settings in {"turbo", "fp32_turbo"}:
            cache_dir = Path(os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "maple" / "torchinductor")))
            cache_dir.mkdir(parents=True, exist_ok=True)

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

        # Learned peak-memory coefficients (bytes per graph unit, see
        # _graph_units) and the largest graphs they were measured on.
        self._bytes_per_unit = None
        self._max_units_seen = 0
        self._bytes_per_row_unit = None
        self._max_hessian_units = 0
        self._max_gpu_bytes = None
        self._cuda_index = self.device.index if self.device.type == "cuda" else None
        if self._cuda_index is not None and not gpu_cap_off:
            total = torch.cuda.get_device_properties(self._cuda_index).total_memory
            if max_gpu_memory is None:
                free, _total = torch.cuda.mem_get_info(self._cuda_index)
                own_reserved = torch.cuda.memory_reserved(self._cuda_index)
                cap = self._resolve_default_gpu_cap_bytes(free, total, own_reserved)
            else:
                cap = min(float(max_gpu_memory) * 2**30, float(total))
            # Hard per-process cap (process-wide; excludes the CUDA context):
            # this process raises OOM instead of growing into memory that
            # concurrent GPU jobs need. Set max_gpu_memory=<GiB> for shared GPUs.
            self._max_gpu_bytes = cap
            torch.cuda.set_per_process_memory_fraction(cap / total, self._cuda_index)
        elif self._cuda_index is None and max_gpu_memory is not None:
            warnings.warn("UMA option max_gpu_memory applies to CUDA only; ignored on CPU.",
                          RuntimeWarning, stacklevel=2)

        # Shared helper sets self.solvent_correction (and self.chargecalc when
        # applicable); identical contract to CalcABC.implicit_solv_init.
        init_implicit_solvent(self, implicit, solvent, self.device)

    @staticmethod
    def _resolve_default_gpu_cap_bytes(free_bytes: int, total_bytes: int, own_reserved_bytes: int = 0) -> float:
        """Compute default per-process CUDA cap without shrinking below this process's own reservations."""
        own = max(0, int(own_reserved_bytes))
        free = max(0, int(free_bytes))
        return min(float(total_bytes), float(own) + UMA_GPU_DEFAULT_CAP_FRACTION * float(free))

    @staticmethod
    def _default_hessian_mode(settings, direct_forces: bool, task) -> str:
        """Analytic second derivatives are validated for conservative-force UMA
        with default inference on molecules (task omol). Compiled/TF32/merged-MOLE
        inference, direct-force checkpoints and explicitly periodic tasks keep
        central differences unless hessian= is set explicitly."""
        if settings.compile or settings.tf32 or settings.merge_mole or direct_forces:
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

    # _calculate_batch adds a bound additive correction itself (see _batch.py).
    ADDITIVE_BATCH_COMPOSES = True
    # _calculate_batch handles multi-structure analytic Hessians in a single block-diagonal graph.
    BATCH_HESSIAN = True
    additive_correction = None
    # Analytic Hessians that ran out of memory and used central differences.
    hessian_fallbacks = 0

    def bind_additive_correction(self, correction) -> None:
        """Add an E/F/H correction (e.g. AnySolv) to every result of this calculator."""
        self.additive_correction = correction
        self.results = {}

    def get_hessian(self, atoms: Atoms, delta: float = 0.002) -> np.ndarray:
        """Cartesian Hessian of the UMA energy in Hartree/Å².

        `hessian="analytic"` differentiates the energy twice by autograd (default
        for molecular, conservative-force UMA with default inference);
        `hessian="numerical"` uses central differences of UMA forces with step
        `delta` (Å), evaluated through the batched force path. Both modes zero
        the rows and columns of FixAtoms-constrained atoms.
        """
        if self.hessian == "numerical":
            return numerical_hessian_from_atoms(self, atoms, delta)
        if self.hessian != "analytic":
            raise ValueError(f"Unknown hessian mode: {self.hessian!r}")
        try:
            hessian = self._analytic_hessian(atoms)
        except Exception as error:
            if not _oom(error):
                raise
        else:
            correction = self.additive_correction
            if correction is not None:
                hessian = np.asarray(hessian, dtype=np.float64) + correction.evaluate_hessian(atoms)
                for constraint in atoms.constraints:
                    if isinstance(constraint, FixAtoms):
                        for index in constraint.get_indices():
                            hessian[3 * index:3 * index + 3] = 0.0
                            hessian[:, 3 * index:3 * index + 3] = 0.0
            return hessian
        # Out of memory in the forward pass or with a one-row block. Leaving the
        # handler first drops the traceback that pins the failed graph; central
        # differences then need only one batched force evaluation at a time.
        self._release_memory()
        warnings.warn(
            "UMA analytic Hessian ran out of memory (forward pass or one-row block); "
            f"using numerical central differences (delta={delta} Å) for this structure.",
            RuntimeWarning,
            stacklevel=2,
        )
        self.hessian_fallbacks += 1  # reported in frequency output labels
        return numerical_hessian_from_atoms(self, atoms, delta)

    # ------------------------------------------------------------------
    # Batched energies and forces (MAPLE batch protocol, calculator/_batch.py)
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
            positions = np.asarray(atoms.positions, dtype=np.float64)
            r2 = np.einsum("ij,ij->i", positions, positions)
            d2 = np.maximum(0.0, r2[:, None] + r2[None, :] - 2.0 * (positions @ positions.T))
            neighbours = ((d2 < cutoff * cutoff).sum(axis=1) - 1).astype(int)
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

    def _calculate_batch(self, atoms_list, properties):
        """Energies (Hartree), forces (Hartree/Å), and block-diagonal analytic Hessians (Hartree/Å²).

        Members go through the same `a2g` conversion and `predict()` call as
        calculate(); FAIR-Chem concatenates them into one graph with no
        inter-member edges, so each result is independent of its batch
        neighbours up to float32 summation order (~1e-6 relative). Sub-batch
        sizes follow measured memory use; see `_members_per_pass`.
        """
        requested = set(properties)
        if requested - {"energy", "free_energy", "forces", "hessian"} or self.solvent_correction is not None:
            return NotImplemented
        if self._predictor_unit.inference_settings.merge_mole:
            # Merged MOLE experts (inference=turbo) accept one system of the
            # merged composition per prediction; keep per-structure evaluation.
            return NotImplemented
        if "hessian" in requested:
            return self._calculate_batch_hessian(atoms_list, requested)
        members = [self._member_atoms(atoms) for atoms in atoms_list]
        units = [self._graph_units(member) for member in members]
        need_forces = "forces" in requested
        energies, forces = [None] * len(members), [None] * len(members)
        start, cap = 0, len(members)
        prev_need_forces = getattr(self, "_batch_need_forces", True)
        self._batch_need_forces = need_forces
        try:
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
        finally:
            self._batch_need_forces = prev_need_forces
        if self.additive_correction is not None:
            corr = self.additive_correction
            if hasattr(corr, "evaluate_batch"):
                delta_es, delta_fs = corr.evaluate_batch(atoms_list, need_forces=need_forces)
                for index, (delta_e, delta_f) in enumerate(zip(delta_es, delta_fs)):
                    energies[index] = float(energies[index]) + delta_e
                    if need_forces:
                        forces[index] = np.asarray(forces[index], dtype=np.float64) + delta_f
            else:
                for index, atoms in enumerate(atoms_list):
                    delta_e, delta_f = corr.evaluate(atoms, need_forces=need_forces)
                    energies[index] = float(energies[index]) + delta_e
                    if need_forces:
                        forces[index] = np.asarray(forces[index], dtype=np.float64) + delta_f
        result = {}
        if "energy" in requested:
            result["energy"] = energies
        if "free_energy" in requested:
            result["free_energy"] = list(energies)
        if "forces" in requested:
            result["forces"] = forces
        return result

    def _members_per_pass(self, members, units, start: int, cap: int) -> int:
        """Members for the next forward pass: unit budget on CPU, learned bytes/unit on CUDA."""
        if self._isolated_atom(members[start]):
            return 1
        if self.device.type == "cuda":
            if self._bytes_per_unit is None or units[start] > 1.2 * self._max_units_seen:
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
        need_forces = getattr(self, "_batch_need_forces", True)
        batch = atomicdata_list_to_batch([self.a2g(member) for member in members])
        unit = self._predictor_unit
        # FAIR-Chem moves the weights to the device on its first prediction; a
        # peak measured across that call is not activation memory.
        cuda = self.device.type == "cuda" and unit.lazy_model_intialized
        if cuda:
            torch.cuda.reset_peak_memory_stats(self._cuda_index)
            baseline = torch.cuda.memory_allocated(self._cuda_index)
        if not need_forces and unit.lazy_model_intialized and not unit.direct_forces:
            # Skip conservative force autograd on energy-only SP batches.
            dd = batch.to(unit.device)
            dtype = unit.inference_settings.base_precision_dtype
            for key, value in dd:
                if torch.is_tensor(value) and value.is_floating_point():
                    dd[key] = value.to(dtype)
            unit.model.module.on_predict_check(dd)
            cfg = unit.model.module.backbone.regress_config
            saved = (cfg.forces, cfg.stress, cfg.hessian)
            cfg.forces = cfg.stress = cfg.hessian = False
            try:
                with torch.inference_mode():
                    output = unit.model(dd)
                    task = next(t for t in unit.dataset_to_tasks[self.task_name] if t.property == "energy")
                    energy_t = task.normalizer.denorm(output[task.name][task.property])
                    if task.element_references is not None:
                        energy_t = task.element_references.undo_refs(dd, energy_t)
                    energies = energy_t.detach().cpu().numpy().astype(np.float64) * EV2HARTREE
            finally:
                cfg.forces, cfg.stress, cfg.hessian = saved
            del dd, output, energy_t
            if cuda:
                peak = torch.cuda.max_memory_allocated(self._cuda_index) - baseline
                self._bytes_per_unit = max(self._bytes_per_unit or 0.0, peak / sum(units))
                self._max_units_seen = max(self._max_units_seen, max(units))
            return [float(energy) for energy in energies], [None] * len(members)
        prediction = self.predictor.predict(batch)
        energies = prediction["energy"].detach().cpu().numpy().astype(np.float64) * EV2HARTREE
        forces = prediction["forces"].detach().cpu().numpy().astype(np.float64) * EV2HARTREE
        del prediction
        if cuda:
            peak = torch.cuda.max_memory_allocated(self._cuda_index) - baseline
            self._bytes_per_unit = max(self._bytes_per_unit or 0.0, peak / sum(units))
            self._max_units_seen = max(self._max_units_seen, max(units))
        offsets = np.cumsum([0] + [len(member) for member in members])
        return (
            [float(energy) for energy in energies],
            [forces[offsets[i]:offsets[i + 1]].copy() for i in range(len(members))],
        )

    # ------------------------------------------------------------------
    # Analytic Hessian
    # ------------------------------------------------------------------
    def _analytic_hessian(self, atoms: Atoms) -> np.ndarray:
        """H_ij = ∂²E/∂x_i∂x_j (Hartree/Å²) by double autograd of the UMA energy.

        H is the Jacobian of the same energy gradient MAPLE uses as forces, so the
        analytic and numerical modes differ only by the truncation and float32
        rounding error of finite differences. Rows are evaluated in blocks: one
        reverse pass per unit vector e_r, vectorised with torch.vmap
        (`autograd.grad(..., is_grads_batched=True)`). Block sizes follow measured
        memory use and halve on out-of-memory; see `_hessian_rows`. The result is
        symmetrised, like the finite-difference Hessian, before FixAtoms rows and
        columns are zeroed.
        """
        reject_implicit_solvent_derivatives(self, ["hessian"])
        unit = self._predictor_unit
        settings = unit.inference_settings
        if settings.compile or settings.tf32 or settings.merge_mole:
            raise NotImplementedError(
                "Analytic UMA Hessians are validated only for inference=default "
                "(no compile, TF32 or merged MOLE experts); use hessian=numerical "
                "with inference=turbo."
            )
        if unit.direct_forces:
            raise NotImplementedError(
                "This UMA checkpoint predicts forces directly; their Jacobian is not the "
                "Hessian of its energy head. Use hessian=numerical."
            )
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
            use_acoustic_sum_rule = not fixed and len(member) >= 2
            if use_acoustic_sum_rule:
                rows = list(range(n_coord - 3))
            else:
                rows = [3 * i + k for i in range(len(member)) if i not in fixed for k in range(3)]
            gradient = positions = None
            failed = False
            try:
                gradient, positions = self._energy_gradient_graph(member)
                hessian = self._hessian_rows(gradient, positions, n_coord, self._graph_units(member), rows)
            except Exception:
                failed = True
                raise
            finally:
                del gradient, positions
                if failed:
                    self._release_memory()
            if use_acoustic_sum_rule:
                hessian[n_coord - 3:] = -hessian[:n_coord - 3].reshape(len(member) - 1, 3, n_coord).sum(axis=0)
            hessian = 0.5 * (hessian + hessian.T) * EV2HARTREE
        for index in fixed:
            # Same convention as the finite-difference helper in _batch.py.
            hessian[3 * index:3 * index + 3] = 0.0
            hessian[:, 3 * index:3 * index + 3] = 0.0
        return hessian

    def _energy_gradient_graph(self, member: Atoms):
        """∂E/∂x (eV/Å) with its autograd graph retained for second derivatives.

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

        config = unit.model.module.backbone.regress_config
        saved = (config.forces, config.stress, config.hessian)
        # Activation checkpointing only trades memory for recomputation; the
        # graph kept for second derivatives is cheaper without it (measured on
        # UMA-S-1.1: 13 % faster, 13 % less memory per Hessian row, |ΔH| < 1e-6
        # Hartree/Å²). The blocks expose it as `activation_checkpoint_chunk_size`.
        checkpointed = [
            (module, module.activation_checkpoint_chunk_size)
            for module in unit.model.modules()
            if getattr(module, "activation_checkpoint_chunk_size", None) is not None
        ]
        config.forces = config.stress = config.hessian = False
        for module, _chunk in checkpointed:
            module.activation_checkpoint_chunk_size = None
        try:
            with torch.enable_grad():
                output = unit.model(device_data)
        finally:
            config.forces, config.stress, config.hessian = saved
            for module, chunk in checkpointed:
                module.activation_checkpoint_chunk_size = chunk

        task = next(t for t in unit.dataset_to_tasks[self.task_name] if t.property == "energy")
        energy = task.normalizer.denorm(output[task.name][task.property])
        if task.element_references is not None:
            energy = task.element_references.undo_refs(device_data, energy)
        (gradient,) = torch.autograd.grad(energy.sum(), positions, create_graph=True)
        return gradient.reshape(-1), positions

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
                peak = torch.cuda.max_memory_allocated(self._cuda_index) - baseline
                self._bytes_per_row_unit = max(self._bytes_per_row_unit or 0.0, peak / (size * units))
                self._max_hessian_units = max(self._max_hessian_units, units)
                block = self._hessian_block_size(len(rows), units)
        return hessian

    def _hessian_block_size(self, n_rows: int, units: int) -> int:
        if self._hessian_chunk is not None:
            return min(self._hessian_chunk, n_rows)
        if self.device.type != "cuda":
            return min(UMA_CPU_HESSIAN_ROWS, n_rows)
        if self._bytes_per_row_unit is None or units > 1.2 * self._max_hessian_units:
            return min(UMA_GPU_PROBE_ROWS, n_rows)  # probe block for an unseen graph size
        return int(min(n_rows, max(1, self._gpu_budget() // (self._bytes_per_row_unit * units))))

    def _hessian_members_per_pass(self, members, units, start: int, cap: int) -> int:
        """Select a memory-safe sub-batch of conformers for block-diagonal analytic Hessian."""
        if self._isolated_atom(members[start]):
            return 1
        max_k = min(cap, 16)
        if self.device.type == "cuda":
            if self._bytes_per_row_unit is not None:
                # Keep enough headroom for at least 4 vmapped rows in addition to the forward graph.
                unit_limit = max(
                    float(units[start]),
                    min(2400.0, self._gpu_budget() / (4.0 * self._bytes_per_row_unit)),
                )
            else:
                unit_limit = 1600.0
        else:
            unit_limit = 1600.0
        size, used = 0, 0
        for idx in range(start, min(start + max_k, len(members))):
            if size and (used + units[idx] > unit_limit or self._isolated_atom(members[idx])):
                break
            size += 1
            used += units[idx]
        return max(size, 1)

    def _energy_gradient_graph_batch(self, members: list[Atoms]):
        """Batched (energy_eV, flat_gradient_eV_per_A, positions) with retained autograd graph."""
        unit = self._predictor_unit
        data = atomicdata_list_to_batch([self.a2g(member) for member in members])
        if not unit.lazy_model_intialized:  # FAIR-Chem attribute name
            unit.predict(self.a2g(members[0]))
        device_data = data.to(unit.device).clone()
        dtype = unit.inference_settings.base_precision_dtype
        for key, value in device_data:
            if torch.is_tensor(value) and value.is_floating_point():
                device_data[key] = value.to(dtype)
        positions = device_data.pos.detach().requires_grad_(True)
        device_data.pos = positions
        unit.model.module.on_predict_check(device_data)

        config = unit.model.module.backbone.regress_config
        saved = (config.forces, config.stress, config.hessian)
        checkpointed = [
            (module, module.activation_checkpoint_chunk_size)
            for module in unit.model.modules()
            if getattr(module, "activation_checkpoint_chunk_size", None) is not None
        ]
        config.forces = config.stress = config.hessian = False
        for module, _chunk in checkpointed:
            module.activation_checkpoint_chunk_size = None
        try:
            with torch.enable_grad():
                output = unit.model(device_data)
        finally:
            config.forces, config.stress, config.hessian = saved
            for module, chunk in checkpointed:
                module.activation_checkpoint_chunk_size = chunk

        task = next(t for t in unit.dataset_to_tasks[self.task_name] if t.property == "energy")
        energy = task.normalizer.denorm(output[task.name][task.property])
        if task.element_references is not None:
            energy = task.element_references.undo_refs(device_data, energy)
        (gradient,) = torch.autograd.grad(energy.sum(), positions, create_graph=True)
        return energy, gradient.reshape(-1), positions

    def _hessian_rows_batch(self, gradient, positions, total_units: int, specs) -> list[np.ndarray]:
        """Block-diagonal batched analytic Hessian rows (eV/Å²) for K disjoint structures.

        Each spec is (offset_coord, n_coord, local_rows). Because disjoint molecules in one
        batched graph satisfy d^2 E / (dX_m dX_m') == 0 for m != m', differentiating the sum
        of row r across all K conformers extracts row r of every conformer simultaneously.
        """
        hessians = [np.zeros((n_c, n_c), dtype=np.float64) for _, n_c, _ in specs]
        max_rows = max((len(lr) for _, _, lr in specs), default=0)
        if max_rows == 0:
            return hessians
        cuda = self.device.type == "cuda"
        vmapped = True
        done = 0
        block = self._hessian_block_size(max_rows, total_units)
        total_coords = int(gradient.numel())
        while done < max_rows:
            size = min(block, max_rows - done)
            failure = None
            try:
                if cuda:
                    torch.cuda.reset_peak_memory_stats(self._cuda_index)
                    baseline = torch.cuda.memory_allocated(self._cuda_index)
                if vmapped:
                    r_idx, c_idx = [], []
                    for slot in range(size):
                        r = done + slot
                        for off_c, _, lrows in specs:
                            if r < len(lrows):
                                r_idx.append(slot)
                                c_idx.append(off_c + lrows[r])
                    basis = torch.zeros((size, total_coords), dtype=gradient.dtype, device=gradient.device)
                    basis[
                        torch.as_tensor(r_idx, dtype=torch.long, device=gradient.device),
                        torch.as_tensor(c_idx, dtype=torch.long, device=gradient.device),
                    ] = 1.0
                    (values_t,) = torch.autograd.grad(
                        gradient, positions, grad_outputs=basis, retain_graph=True, is_grads_batched=True
                    )
                else:
                    r = done
                    acc = None
                    for off_c, _, lrows in specs:
                        if r < len(lrows):
                            term = gradient[off_c + lrows[r]]
                            acc = term if acc is None else (acc + term)
                    (values_t,) = torch.autograd.grad(acc, positions, retain_graph=True)
                values = values_t.reshape(size, total_coords).detach().cpu().numpy().astype(np.float64)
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
                    self._bytes_per_row_unit = max(
                        self._bytes_per_row_unit or 0.0, self._gpu_budget() / ((size - 1) * total_units)
                    )
                continue
            if failure is not None:
                warnings.warn(
                    f"UMA analytic Hessian falls back to row-by-row autograd: {failure}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                vmapped, block = False, 1
                continue
            for slot in range(size):
                r = done + slot
                vrow = values[slot]
                for m_idx, (off_c, n_c, lrows) in enumerate(specs):
                    if r < len(lrows):
                        hessians[m_idx][lrows[r]] = vrow[off_c:off_c + n_c]
            done += size
            if cuda and vmapped and self._hessian_chunk is None:
                peak = torch.cuda.max_memory_allocated(self._cuda_index) - baseline
                self._bytes_per_row_unit = max(self._bytes_per_row_unit or 0.0, peak / (size * total_units))
                self._max_hessian_units = max(self._max_hessian_units, total_units)
                block = self._hessian_block_size(max_rows, total_units)
        return hessians

    def _calculate_batch_hessian(self, atoms_list, requested: set):
        """Exact block-diagonal batched analytic Hessian (+ optional E/F from the same forward)."""
        unit = self._predictor_unit
        settings = unit.inference_settings
        if (
            self.hessian != "analytic"
            or settings.compile
            or settings.tf32
            or settings.merge_mole
            or unit.direct_forces
        ):
            return NotImplemented
        members = [self._member_atoms(atoms) for atoms in atoms_list]
        units = [self._graph_units(member) for member in members]
        need_energy = bool(requested & {"energy", "free_energy"})
        need_forces = "forces" in requested
        n_total = len(members)
        energies = [None] * n_total
        forces = [None] * n_total
        hessians = [None] * n_total

        start, cap = 0, n_total
        while start < n_total:
            size = self._hessian_members_per_pass(members, units, start, cap)
            chunk_atoms = atoms_list[start:start + size]
            chunk_members = members[start:start + size]
            chunk_units = units[start:start + size]

            if size == 1 and len(chunk_members[0]) == 1:
                # Isolated single atom: exact zero Hessian; evaluate E/F only if requested.
                hessians[start] = np.zeros((3, 3), dtype=np.float64)
                if need_energy or need_forces:
                    prev_nf = getattr(self, "_batch_need_forces", True)
                    self._batch_need_forces = need_forces
                    try:
                        ce, cf = self._predict_members(chunk_members, chunk_units)
                    finally:
                        self._batch_need_forces = prev_nf
                    energies[start], forces[start] = ce[0], cf[0]
                start += 1
                continue

            out_of_memory = False
            energy_t = gradient = positions = None
            failed = False
            try:
                energy_t, gradient, positions = self._energy_gradient_graph_batch(chunk_members)
                if need_energy:
                    e_arr = energy_t.detach().cpu().numpy().astype(np.float64) * EV2HARTREE
                if need_forces:
                    f_all = -gradient.detach().cpu().numpy().astype(np.float64).reshape(-1, 3) * EV2HARTREE
                specs = []
                meta = []
                off_c = 0
                for at, mem in zip(chunk_atoms, chunk_members):
                    n_at = len(mem)
                    n_c = 3 * n_at
                    fixed = {
                        int(index)
                        for constraint in at.constraints
                        if isinstance(constraint, FixAtoms)
                        for index in constraint.get_indices()
                    }
                    use_asr = (not fixed) and n_at >= 2
                    if use_asr:
                        lrows = list(range(n_c - 3))
                    else:
                        lrows = [3 * i + k for i in range(n_at) if i not in fixed for k in range(3)]
                    specs.append((off_c, n_c, lrows))
                    meta.append((n_at, n_c, fixed, use_asr))
                    off_c += n_c
                raw_hs = self._hessian_rows_batch(gradient, positions, sum(chunk_units), specs)
            except Exception as error:
                failed = True
                if not _oom(error):
                    raise
                out_of_memory = True
            finally:
                del energy_t, gradient, positions
                if failed:
                    self._release_memory()

            if out_of_memory:
                if size > 1:
                    cap = max(1, size // 2)
                    continue
                # Single-structure OOM: delegate to get_hessian (numerical FD fallback + warning).
                at = chunk_atoms[0]
                if need_energy or need_forces:
                    prev_nf = getattr(self, "_batch_need_forces", True)
                    self._batch_need_forces = need_forces
                    try:
                        ce, cf = self._predict_members(chunk_members, chunk_units)
                    finally:
                        self._batch_need_forces = prev_nf
                    energies[start], forces[start] = ce[0], cf[0]
                # Compute UMA-only numerical fallback here so additive correction is added once below.
                warnings.warn(
                    "UMA analytic Hessian ran out of memory (forward pass or one-row block); "
                    "using numerical central differences (delta=0.002 Å) for this structure.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.hessian_fallbacks += 1
                saved_corr = self.additive_correction
                self.additive_correction = None
                try:
                    hessians[start] = numerical_hessian_from_atoms(self, at, 0.002)
                finally:
                    self.additive_correction = saved_corr
                start += 1
                continue

            atom_off = 0
            for slot, ((n_at, n_c, fixed, use_asr), h_ev) in enumerate(zip(meta, raw_hs)):
                if use_asr:
                    h_ev[n_c - 3:] = -h_ev[:n_c - 3].reshape(n_at - 1, 3, n_c).sum(axis=0)
                h_ha = 0.5 * (h_ev + h_ev.T) * EV2HARTREE
                for index in fixed:
                    h_ha[3 * index:3 * index + 3] = 0.0
                    h_ha[:, 3 * index:3 * index + 3] = 0.0
                hessians[start + slot] = h_ha
                if need_energy:
                    energies[start + slot] = float(e_arr[slot])
                if need_forces:
                    forces[start + slot] = f_all[atom_off:atom_off + n_at].copy()
                atom_off += n_at
            start += size

        if self.additive_correction is not None:
            corr = self.additive_correction
            if need_energy or need_forces:
                if hasattr(corr, "evaluate_batch"):
                    delta_es, delta_fs = corr.evaluate_batch(atoms_list, need_forces=need_forces)
                else:
                    pairs = [corr.evaluate(at, need_forces=need_forces) for at in atoms_list]
                    delta_es = [p[0] for p in pairs]
                    delta_fs = [p[1] for p in pairs]
                for idx in range(n_total):
                    if need_energy:
                        energies[idx] = float(energies[idx]) + delta_es[idx]
                    if need_forces:
                        forces[idx] = np.asarray(forces[idx], dtype=np.float64) + delta_fs[idx]
            if hasattr(corr, "evaluate_hessian_batch"):
                delta_hs = corr.evaluate_hessian_batch(atoms_list)
            else:
                delta_hs = [corr.evaluate_hessian(at) for at in atoms_list]
            for idx, (at, dh) in enumerate(zip(atoms_list, delta_hs)):
                h = np.asarray(hessians[idx], dtype=np.float64) + dh
                for constraint in at.constraints:
                    if isinstance(constraint, FixAtoms):
                        for fi in constraint.get_indices():
                            h[3 * fi:3 * fi + 3] = 0.0
                            h[:, 3 * fi:3 * fi + 3] = 0.0
                hessians[idx] = h

        result = {"hessian": hessians}
        if "energy" in requested:
            result["energy"] = energies
        if "free_energy" in requested:
            result["free_energy"] = list(energies)
        if "forces" in requested:
            result["forces"] = forces
        return result

    @staticmethod
    def _hessian_block(gradient, positions, index, vmapped: bool) -> np.ndarray:
        """Hessian rows `index` (eV/Å²) as float64, one vmapped reverse pass or one row."""
        size = len(index)
        if vmapped:
            basis = torch.zeros((size, gradient.numel()), dtype=gradient.dtype, device=gradient.device)
            basis[
                torch.arange(size, device=gradient.device),
                torch.as_tensor(index, dtype=torch.long, device=gradient.device),
            ] = 1.0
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

    def calculate(self, atoms, properties=None, system_changes=None):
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

        super().calculate(calc_atoms, properties, system_changes)

        # eV → Hartree: UMA's MODEL_ENERGY_UNIT is 'eV'; equivalent to the
        # _finalize_results unit step but inlined because UMA does not inherit
        # CalcABC.
        if "energy" in self.results:
            self.results["energy"] *= EV2HARTREE
        if "free_energy" in self.results:
            self.results["free_energy"] *= EV2HARTREE
        if "forces" in self.results:
            self.results["forces"] *= EV2HARTREE

        # Experimental implicit solvation is energy-only. Derivative requests
        # have already failed via reject_implicit_solvent_derivatives().
        if self.solvent_correction is not None:
            calc_atoms.atomic_charges = self.chargecalc(calc_atoms, total_charge=float(charge))
            solvent_energy, _ = self.solvent_correction.get_energy(calc_atoms)
            if "energy" in self.results:
                self.results["energy"] += solvent_energy.item()
            if "free_energy" in self.results:
                self.results["free_energy"] += solvent_energy.item()

        if self.additive_correction is not None:
            # Additive correction (E_gas + dE, F_gas + dF), summed in float64.
            delta_e, delta_f = self.additive_correction.evaluate(
                atoms, need_forces="forces" in self.results
            )
            for key in ("energy", "free_energy"):
                if key in self.results:
                    self.results[key] = float(self.results[key]) + delta_e
            if "forces" in self.results:
                self.results["forces"] = (
                    np.asarray(self.results["forces"], dtype=np.float64) + delta_f
                )

        # FAIR-Chem's check_state treats any atoms.info difference as a change.
        # The copy stored by super().calculate carries the added "spin"/"charge"
        # keys, so every later get_* call reran the model (E then F = two full
        # evaluations per optimizer step). Store the caller's state instead; a
        # real change of the caller's charge/mult info still recalculates.
        self.atoms = atoms.copy()
        return self.results
