from __future__ import annotations

import gc
import importlib
import inspect
import os
import shutil
import sys
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import ase
from ase import Atoms

from ..device import canonical_device_name as _normalize_cache_device
from .calculator_base import (
    atoms_has_pbc,
    get_registered_calculator,
    import_calculator_plugin,
    load_calculator_plugins_from_env,
    normalize_none_option,
    validate_implicit_solvent_choice,
)

HF_REPO_ID = "Wayne7815/MAPLE_models"
HF_MODEL_REVISION = "d5d8eb902246fb3f0e3b24e0d4bbcdc12f12e816"
_COMMON_MODEL_OPTION_KEYS = {"module", "hessian"}

MODEL_ALIASES = {
    "aimnet2nse": "aimnet2-nse", "maceoff23s": "mace-off-23s", "maceoff23m": "mace-off-23m",
    "maceoff23l": "mace-off-23l", "egret": "egret-1s", "maceomol": "mace-omol-0",
    "macepols": "mace-polar-1s", "macepolm": "mace-polar-1m", "macepoll": "mace-polar-1l",
    "fennix-bio1s": "fennix-bio-1s", "fennix-bio1m": "fennix-bio-1m",
    "so3lr-t-s": "so3lr-tauri-s", "so3lr-t-m": "so3lr-tauri-m", "so3lr-t-l": "so3lr-tauri-l",
}

_BUILTIN_GROUPS = (
    ("ani._ani_calculator", ("ani1x", "ani1ccx", "ani2x", "ani1xnr", "ani2xr", "ani2dr", "snn-ani2xr", "ani-mbis")),
    ("aimnet._aimnet2_calculator", ("aimnet2", "aimnet2-nse", "aimnet2-rxn", "aimnet2-pd", "aimnet2-b973c", "aimnet2-2025")),
    ("mace._mace_calculator", ("mace-off-23s", "mace-off-23m", "mace-off-23l", "mace-off-23bm", "mace-off-24m", "mace-les-off", "egret-1", "egret-1e", "egret-1m", "egret-1s", "egret-1t")),
    ("mace._mace_general_calculator", ("mace-omol-0",)),
    ("mace._macepol_calculator", ("mace-polar-1s", "mace-polar-1m", "mace-polar-1l")),
    ("fennol._fennol_calculator", ("fennix-bio-1s", "fennix-bio-1m")),
    ("grace._grace_calculator", ("grace-off-1s", "grace-off-1m", "grace-off-1l", "grace-off-2s", "grace-off-2m", "grace-off-2l")),
    ("so3lr._so3lr_calculator", ("so3lr", "so3lr-tauri-s", "so3lr-tauri-m", "so3lr-tauri-l")),
    ("nequip._nequip_calculator", ("allegro-fm-256", "allegro-fm-512", "nequip-t3-cosmo", "nequip-t123-cosmo", "nequip-t3-gas")),
    ("uma._uma_calculator", ("uma",)),
)
_BUILTIN_NAME_TO_MODULE = {n: f"maple.function.calculator.{mod}" for mod, names in _BUILTIN_GROUPS for n in names}
_plugins_loaded_from_env = False

_CACHE_LOCK = threading.Lock()
_CALCULATOR_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_CACHE_MAX_SIZE = 4
_CACHE_STATS = {"hits": 0, "misses": 0}


def _env_cache_enabled() -> bool:
    return os.environ.get("MAPLE_CACHE_CALCULATOR", "").strip().lower() in ("1", "true", "yes", "on")


def _freeze_value(value):
    if isinstance(value, dict):
        return tuple((str(k), _freeze_value(v)) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_value(v) for v in value))
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    return value


def _reset_cached_calculator(calc) -> None:
    """Clear mutable per-job ASE/calculator state before reusing a cached model."""
    calc.results = {}
    calc.atoms = None
    if hasattr(calc, "hessian_fallbacks"):
        calc.hessian_fallbacks = 0
    correction = getattr(calc, "additive_correction", None)
    if correction is not None and hasattr(correction, "reset_job_state"):
        correction.reset_job_state()
    if hasattr(calc, "_static_cache"):
        calc._static_cache = None
    if hasattr(calc, "_last_lr_cfg"):
        calc._last_lr_cfg = None


def set_calculator_cache_size(max_size: int) -> None:
    global _CACHE_MAX_SIZE
    max_size = max(1, int(max_size))
    with _CACHE_LOCK:
        _CACHE_MAX_SIZE = max_size
        while len(_CALCULATOR_CACHE) > _CACHE_MAX_SIZE:
            _CALCULATOR_CACHE.popitem(last=False)


def clear_calculator_cache() -> None:
    """Drop all cached calculators and release GPU memory."""
    with _CACHE_LOCK:
        _CALCULATOR_CACHE.clear()
        _CACHE_STATS["hits"] = 0
        _CACHE_STATS["misses"] = 0
    # Do not import an unused optional backend just to evict its cache.
    anysolv = sys.modules.get(f"{__package__}.extra_correction.anysolv")
    if anysolv is not None:
        anysolv.clear_model_cache()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_calculator_cache_stats() -> dict:
    with _CACHE_LOCK:
        return {
            "size": len(_CALCULATOR_CACHE),
            "max_size": _CACHE_MAX_SIZE,
            "hits": _CACHE_STATS["hits"],
            "misses": _CACHE_STATS["misses"],
        }


def _compact_model_name(name: str) -> str:
    return str(name).strip().lower().translate(str.maketrans("", "", "-_ ()"))


_BUILTIN_ALIAS_TO_NAME = {
    **{_compact_model_name(n): n for n in _BUILTIN_NAME_TO_MODULE},
    **{_compact_model_name(a): n for a, n in MODEL_ALIASES.items()},
}


def _builtin_canonical_name(name: str) -> Optional[str]:
    return _BUILTIN_ALIAS_TO_NAME.get(_compact_model_name(name))


def _model_download_url(filename: str) -> str:
    rev = os.environ.get("MAPLE_MODEL_REVISION", HF_MODEL_REVISION).strip() or HF_MODEL_REVISION
    return f"https://huggingface.co/{HF_REPO_ID}/resolve/{rev}/{filename}"


def _normalize_model_options(model_options: Optional[dict]) -> dict:
    out = {}
    for rk, rv in (model_options or {}).items():
        k = str(rk).strip().lower()
        if rv is None:
            v = None
        elif k in {"hessian", "lr", "dtype", "inference", "task", "size"}:
            v = str(rv).strip().lower()
        elif k in {"module", "model_path", "checkpoint_path"} or isinstance(rv, str):
            v = str(rv).strip()
        else:
            v = rv
        out[k] = v
    return out


class SetCalculator:
    def __init__(self, device, model: str, output: str, atoms: Optional[Atoms] = None, d4: bool = False,
                 implicit: str = "None", solvent: str = "None", model_options: Optional[dict] = None,
                 solvation_options: Optional[dict] = None, reuse_cache: Optional[bool] = None) -> None:
        self.output, self.model, self.d4, self.device, self.atoms = output, str(model).strip().lower(), d4, device, atoms
        self.implicit, self.solvent = normalize_none_option(implicit), normalize_none_option(solvent)
        self.model_options = _normalize_model_options(model_options)
        self.solvation_options = solvation_options or {}
        self.reuse_cache = _env_cache_enabled() if reuse_cache is None else bool(reuse_cache)
        self._model_error_logged = False

    def set_calculator(self) -> ase.calculators.calculator.Calculator:
        try:
            return self._build_calculator()
        except Exception as exc:
            if not self._model_error_logged:
                self._log_model_error(f"Failed to initialize model '{self.model}'.\n"
                                      f"       MAPLE model directory: {self._model_dir_description()}\n"
                                      f"       Error: {type(exc).__name__}: {exc}")
            raise

    def _build_calculator(self) -> ase.calculators.calculator.Calculator:
        self._validate_solvent_config()
        cls = self._discover_calculator_class(self.model)
        name = self.model
        self._validate_model_options(cls)
        self._validate_against_class(cls)
        options = {**self.model_options}
        options.setdefault("d4", self.d4)
        resolved = self._resolve_model_path(cls, name)
        device = self.device

        if cls.__name__ == "UMACalculator":
            from .uma._uma_calculator import UMACalculator, UMA_DEFAULT_SIZE, UMA_FALLBACK_HF_MODELS
            device = UMACalculator._normalize_device(_normalize_cache_device(device))
            options["inference"] = self._coerce_uma_inference_for_device(options.get("inference"), device)
            cp = options.get("checkpoint_path")
            if cp:
                p = Path(str(cp)).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"Explicit checkpoint_path for '{self.model}' does not exist or is not a file: {p}")
                cp = str(p)
            elif resolved is not None:
                cp = str(resolved)
            sz = str(options.get("size")).lower() if options.get("size") else UMA_DEFAULT_SIZE
            if cp is None and sz in UMA_FALLBACK_HF_MODELS:
                lc = self._local_model_file(f"{sz}.pt")
                if lc is not None:
                    cp = str(lc)
            options["checkpoint_path"] = cp

        rstr = str(resolved) if resolved is not None else None
        kwargs = cls.build_kwargs_from_options(name, options, resolved_model_path=rstr)
        anysolv = self.implicit == "anysolv"
        gas_path = options.get("checkpoint_path") or rstr

        cache_key = self._make_cache_key(cls, name, options, kwargs, anysolv) if self.reuse_cache else None
        if cache_key is not None:
            with _CACHE_LOCK:
                entry = _CALCULATOR_CACHE.get(cache_key)
                if entry is not None:
                    _CALCULATOR_CACHE.move_to_end(cache_key)
                    _CACHE_STATS["hits"] += 1
            if entry is not None:
                calc, cached_corr = entry
                _reset_cached_calculator(calc)
                self._apply_hessian_mode(calc)
                if anysolv and cached_corr is not None:
                    self._log_anysolv_provenance(cached_corr, gas_path)
                return calc

        calc = cls(device=device, model=name, implicit="none" if anysolv else self.implicit,
                   solvent="none" if anysolv else self.solvent, **kwargs)
        self._apply_hessian_mode(calc)
        corr = None
        if anysolv:
            corr = self._bind_anysolv(calc, gas_path)

        if cache_key is not None:
            with _CACHE_LOCK:
                _CACHE_STATS["misses"] += 1
                _CALCULATOR_CACHE[cache_key] = (calc, corr)
                _CALCULATOR_CACHE.move_to_end(cache_key)
                while len(_CALCULATOR_CACHE) > _CACHE_MAX_SIZE:
                    _CALCULATOR_CACHE.popitem(last=False)
        return calc

    def _make_cache_key(self, cls, name: str, options: dict, kwargs: dict, anysolv: bool):
        """Return a collision-free cache key, or None if the model cannot be safely reused."""
        # Composition-locked (merged MoLE / MoE) inference modes cannot be shared across different molecules.
        uma_inf = str(options.get("inference") or "").lower()
        anysolv_mode = str(self.solvation_options.get("execution_mode") or "general").lower()
        comp_locked = (
            (cls.__name__ == "UMACalculator" and uma_inf in {"turbo", "fp32_turbo", "fp32_gpu"})
            or (anysolv and (anysolv_mode in {"umas_fast_gpu", "umas_fast_pytorch", "fast_gpu_fp32", "fast_pt_fp32"}
                             or bool(self.solvation_options.get("merge_mole", False))))
        )
        comp_sig = None
        if comp_locked:
            if self.atoms is None:
                return None
            from ._inputs import _state
            charge, mult = _state(self.atoms)
            comp_sig = (self.atoms.numbers.tobytes(), float(charge), int(mult))

        # Normalize device aliases ("cuda", "gpu", "gpu0", "cuda:0" -> "cuda:0") for cache reuse.
        dev_str = _normalize_cache_device(self.device)
        anysolv_sig = None
        if anysolv:
            sr = str(Path(self.solvation_options["source_root"]).expanduser().resolve())
            mp = self.solvation_options.get("model_path")
            mp_s = str(Path(mp).expanduser().resolve()) if mp else None
            from .extra_correction.anysolv import _sha256

            gas_path = kwargs.get("checkpoint_path") or options.get("checkpoint_path")
            anysolv_sig = (
                self.solvent,
                _sha256(Path(gas_path).expanduser()) if gas_path else None,
                sr,
                mp_s,
                self.solvation_options.get("hessian_chunk"),
                bool(self.solvation_options.get("tf32", False)),
                anysolv_mode,
                bool(self.solvation_options.get("merge_mole", False)),
                bool(self.solvation_options.get("compile", False)),
            )
        return (
            cls.__module__,
            cls.__name__,
            name,
            dev_str,
            bool(self.d4),
            self.implicit,
            self.solvent,
            _freeze_value(kwargs),
            _freeze_value(options.get("hessian")),
            anysolv_sig,
            comp_sig,
        )

    def _log_anysolv_provenance(self, corr, gas_path: Optional[str]) -> None:
        from .extra_correction.anysolv import ANYSOLV_SOURCE_SHA256, _sha256

        gf = Path(gas_path) if gas_path else None
        gid = (
            f"{gf} (SHA256 {_sha256(gf)})"
            if (gf and gf.is_file())
            else f"{gas_path or 'resolved by the backend'}; model options {self.model_options or {}}"
        )
        info = corr.provenance
        exec_mode = info.get("execution_mode", "general")
        mode_note = f", mode={exec_mode}" if exec_mode != "general" else ""
        self.log_info([
            "\n [EXPERIMENTAL] Implicit solvation: gas model + AnySolv (additive)\n",
            f'   E/F/H = gas({self.model}) + AnySolv({info["solvent"]}); sum in float64\n',
            f"   Gas checkpoint     : {gid}\n",
            f'   AnySolv checkpoint : {info["anysolv_checkpoint"]} (SHA256 {info["anysolv_checkpoint_sha256"]})\n',
            f'   AnySolv source     : {info["anysolv_source_root"]} (revision {info["anysolv_source_revision"]}, {len(ANYSOLV_SOURCE_SHA256)} files SHA256-checked)\n',
            f'   AnySolv device     : {info["device"]}, {info["model_dtype"]}{mode_note}\n',
            f'   AnySolv Hessian    : {info["hessian_rows"]} (analytic Hessian mode only)\n',
            "   Status             : not validated by MAPLE for this gas model; energies are on the gas + AnySolv surface\n",
        ])

    def _bind_anysolv(self, calculator, gas_path: Optional[str]):
        bind = getattr(calculator, "bind_additive_correction", None)
        if bind is None:
            raise ValueError(f"Model '{self.model}' cannot carry an additive solvation correction; method=anysolv needs a CalcABC backend or UMA.")
        if (check := getattr(calculator, "check_additive_correction_support", None)) is not None:
            check()
        from .extra_correction.anysolv import AnySolvCorrection
        try:
            corr_kwargs = dict(
                solvent=self.solvent, source_root=self.solvation_options["source_root"],
                model_path=self.solvation_options.get("model_path"),
                device=str(getattr(calculator, "device", self.device)),
                hessian_chunk=self.solvation_options.get("hessian_chunk"),
                tf32=self.solvation_options.get("tf32", False),
            )
            if "execution_mode" in self.solvation_options:
                corr_kwargs["execution_mode"] = self.solvation_options["execution_mode"]
            corr = AnySolvCorrection(**corr_kwargs)
        except Exception as exc:
            raise RuntimeError(f"AnySolv correction for solvent {self.solvent!r} could not be loaded: {type(exc).__name__}: {exc}") from exc
        bind(corr)
        self._log_anysolv_provenance(corr, gas_path)
        return corr

    def _discover_calculator_class(self, name: str):
        global _plugins_loaded_from_env
        if not _plugins_loaded_from_env:
            load_calculator_plugins_from_env()
            _plugins_loaded_from_env = True
        norm = name.lower()
        mod_ovr = self.model_options.get("module")
        if mod_ovr:
            import_calculator_plugin(str(mod_ovr))
        else:
            bm = _BUILTIN_NAME_TO_MODULE.get(_builtin_canonical_name(norm))
            if bm is not None:
                importlib.import_module(bm)
        try:
            cls = get_registered_calculator(norm)
            self.model = norm
            return cls
        except KeyError:
            pass
        bn = _builtin_canonical_name(norm)
        if bn is not None and bn != norm:
            importlib.import_module(_BUILTIN_NAME_TO_MODULE[bn])
            cls = get_registered_calculator(bn)
            self.model = bn
            return cls
        raise ValueError(f"Unsupported model: '{name}'.")

    def _validate_solvent_config(self) -> None:
        self.implicit, self.solvent = validate_implicit_solvent_choice(self.implicit, self.solvent)
        if self.implicit == "none":
            return
        if self.implicit == "anysolv":
            if self.solvent == "none":
                raise ValueError("implicit='anysolv' requires a solvent name such as 'water'.")
            if self.solvation_options.get("experimental") is not True:
                raise ValueError("AnySolv implicit solvation is experimental; add experimental=true in #solv(...) to request it explicitly.")
            if not str(self.solvation_options.get("source_root") or "").strip():
                raise ValueError("method=anysolv requires source_root=<path to the pinned AnySolv source checkout>.")
            if self.atoms is not None and atoms_has_pbc(self.atoms):
                raise ValueError("AnySolv implicit solvation is non-periodic; remove #pbc.")
            return
        if self.implicit != "gbsa":
            raise ValueError(f"Unsupported implicit solvation method: '{self.implicit}'. Supported experimental methods: gbsa, anysolv.")
        if self.solvation_options.get("experimental") is not True:
            raise ValueError("Implicit GB-polar/QEq solvation is experimental and disabled by default. Add experimental=true in #solv(...) to request energy-only use.")
        if self.model_options.get("hessian") is not None:
            raise ValueError("Experimental implicit GB-polar solvation does not support Hessian/HVP workflows.")
        if self.atoms is not None and atoms_has_pbc(self.atoms):
            raise ValueError("Experimental implicit GB-polar solvation is non-periodic only; remove #pbc or use a periodic solvent backend.")

    def _validate_model_options(self, cls) -> None:
        if "model_path" in self.model_options:
            raise ValueError("model_path has been removed; select a registered model name. UMA retains its checkpoint_path option.")
        opt_keys = getattr(cls, "OPTION_KEYS", None)
        if opt_keys is None:
            return
        allowed = _COMMON_MODEL_OPTION_KEYS | set(opt_keys)
        unknown = sorted(k for k in self.model_options if k not in allowed)
        if unknown:
            raise ValueError(f"Unsupported model option(s) for '{self.model}': {', '.join(unknown)}. Supported options: {', '.join(sorted(allowed)) or '(none)'}")

    def _validate_against_class(self, cls) -> None:
        if self.atoms is not None and atoms_has_pbc(self.atoms) and not getattr(cls, "SUPPORTS_PBC", False):
            raise NotImplementedError(f"Model '{self.model}' is a no-PBC molecular wrapper. Use UMA or a backend-native PBC calculator for periodic systems.")
        mode = self.model_options.get("hessian")
        if mode is not None and mode not in cls.SUPPORTED_HESSIAN_MODES:
            raise ValueError(f"Model '{self.model}' does not support hessian='{mode}'. Supported modes: {', '.join(sorted(cls.SUPPORTED_HESSIAN_MODES))}")
        if self.atoms is not None and (self.atoms.info.get("charge", 0) != 0 or self.atoms.info.get("mult", 1) != 1) and not cls.SUPPORTS_CHARGE_MULT:
            raise ValueError(f"Model '{self.model}' has no charge/multiplicity conditioning; use charge=0 and mult=1.")
        if self.d4 and "d4" not in inspect.signature(cls.__init__).parameters:
            self.log_info([f"\n [WARNING] D4 is not supported for model '{self.model}'. D4 will be ignored.\n"])

    def _apply_hessian_mode(self, calculator) -> None:
        mode = self.model_options.get("hessian")
        if mode is None:
            return
        sup = type(calculator).SUPPORTED_HESSIAN_MODES
        if mode not in sup:
            raise ValueError(f"Model '{self.model}' does not support hessian='{mode}'. Supported modes: {', '.join(sorted(sup))}")
        if not hasattr(calculator, "hessian"):
            raise ValueError(f"Model '{self.model}' does not expose configurable Hessian modes.")
        calculator.hessian = mode

    def _coerce_uma_inference_for_device(self, inference, device_name: str):
        if inference in {"turbo", "fp32_gpu", "fp32_turbo"} and device_name == "cpu":
            self.log_info([f"\n [WARNING] UMA inference='{inference}' requires CUDA; falling back to 'default' on CPU.\n"])
            return "default"
        return inference

    def _resolve_model_path(self, cls, name: str) -> Optional[Path]:
        lf = getattr(cls, "LOCAL_MODEL_FILENAMES", None)
        if lf and name in lf:
            return self._require_local_model_file(name, lf[name])
        if cls.CHECKPOINT_FILENAME and name in cls.CHECKPOINT_FILENAME:
            return self._ensure_model_file(cls.CHECKPOINT_FILENAME[name], name)
        if cls.REQUIRES_LOCAL_MODEL_FILE:
            return self._require_local_model_file(name)
        return None

    def _ensure_model_file(self, filename: str, model_name: str) -> Path:
        mdir = self._model_dir()
        mdir.mkdir(parents=True, exist_ok=True)
        mp = mdir / filename
        if mp.exists():
            return mp
        if os.environ.get("MAPLE_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
            msg = f"Model file '{filename}' for '{model_name}' is missing and MAPLE_OFFLINE is set, so auto-download is disabled.\n       MAPLE model directory searched: {self._model_dir_description()}"
            self._log_model_error(msg); raise FileNotFoundError(msg)
        url = _model_download_url(filename)
        self.log_info([f" [INFO] Model file '{filename}' not found locally.\n", f" [INFO] Downloading from: {url}\n"])
        timeout = float(os.environ.get("MAPLE_DOWNLOAD_TIMEOUT", "60"))
        tmp = mp.with_suffix(f".{os.getpid()}.tmp")
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                sz = resp.headers.get("Content-Length")
                exp = int(sz) if sz else None
                if exp is not None:
                    self.log_info([f" [INFO] File size: {exp / 1024 / 1024:.1f} MB\n"])
                with open(tmp, "wb") as h:
                    shutil.copyfileobj(resp, h)
            got = tmp.stat().st_size
            if exp is not None and got != exp:
                tmp.unlink(missing_ok=True)
                msg = f"Incomplete download for model '{model_name}': received {got} bytes, expected {exp} (Content-Length)."
                self._log_model_error(msg); raise RuntimeError(msg)
            tmp.replace(mp)
            self.log_info([f" [INFO] Download complete: {mp}\n"])
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            self._log_model_error(f"Download failed for model '{model_name}' (HTTP {exc.code}): {url}\n       MAPLE model directory: {self._model_dir_description()}")
            raise RuntimeError(f"Failed to download model '{model_name}': HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            tmp.unlink(missing_ok=True)
            reason = getattr(exc, "reason", exc)
            self._log_model_error(f"Network error while downloading model '{model_name}': {reason}\n       MAPLE model directory: {self._model_dir_description()}")
            raise RuntimeError(f"Failed to download model '{model_name}': {reason}") from exc
        return mp

    def _require_local_model_file(self, model_name: str, filename: Optional[str] = None) -> Path:
        fn = filename or f"{model_name}.pt"
        mp = self._model_dir() / fn
        if mp.exists():
            return mp
        msg = (f"Model file '{fn}' for '{model_name}' was not found locally.\n"
               f"       MAPLE model directory searched: {self._model_dir_description()}\n"
               f"       Expected file path: {mp}\n"
               f"This model is not available from {HF_REPO_ID}; install the backend-specific model file under its registered filename.")
        self._log_model_error(msg); raise FileNotFoundError(msg)

    def _local_model_file(self, filename: str) -> Optional[Path]:
        mp = self._model_dir() / filename
        return mp if mp.exists() else None

    def _model_dir(self) -> Path:
        return Path(__file__).parent / "model"

    def _model_dir_description(self) -> str:
        md = self._model_dir()
        rd = md.resolve()
        return f"{md} (resolved: {rd})" if rd != md else str(md)

    def _log_model_error(self, message: str) -> None:
        self._model_error_logged = True
        self.log_error(message)

    def log_error(self, error_message: str) -> None:
        with open(self.output, "a") as h:
            h.write(f"ERROR: {error_message.rstrip()}\n")

    def log_info(self, info_message: list) -> None:
        with open(self.output, "a") as h:
            h.writelines(info_message)


SetClaculator = SetCalculator
