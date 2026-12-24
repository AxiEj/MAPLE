import math
import re
from difflib import get_close_matches
from typing import Any, Dict, List, Optional


class CommandControl:
    """Parse and validate input # commands (one task: sp/opt/ts/scan/freq/irc/md/parmfit)."""

    SUPPORTED_MODELS = {
        "ani1x", "ani1ccx", "ani2x", "ani1xnr", "ani2xr", "ani2dr", "snn-ani2xr", "ani-mbis",
        "aimnet2", "aimnet2-nse", "aimnet2-rxn", "aimnet2-pd", "aimnet2-b973c", "aimnet2-2025",
        "mace-off-23s", "mace-off-23m", "mace-off-23l", "mace-off-23bm", "mace-off-24m", "mace-les-off",
        "egret-1", "egret-1e", "egret-1m", "egret-1s", "egret-1t",
        "mace-omol-0", "mace-polar-1s", "mace-polar-1m", "mace-polar-1l",
        "fennix-bio-1s", "fennix-bio-1m",
        "grace-off-1s", "grace-off-1m", "grace-off-1l", "grace-off-2s", "grace-off-2m", "grace-off-2l",
        "so3lr", "so3lr-tauri-s", "so3lr-tauri-m", "so3lr-tauri-l",
        "allegro-fm-256", "allegro-fm-512", "nequip-t3-cosmo", "nequip-t123-cosmo", "nequip-t3-gas",
        "uma",
    }
    SUPPORTED_TASKS = {"sp", "opt", "ts", "scan", "freq", "irc", "md", "screen", "parmfit"}
    SUPPORTED_UMA_TASKS = {"omol", "omat", "oc20", "odac", "omc", "oc22", "oc25"}
    SUPPORTED_UMA_SIZES = {"uma-s-1p1", "uma-s-1p2", "uma-m-1p1"}
    SUPPORTED_UMA_INFERENCE = {"default", "turbo", "fp32_fast", "fp32_gpu", "fp32_turbo"}
    SUPPORTED_ANYSOLV_EXECUTION_MODES = {"general", "fast_pt_fp32", "fast_gpu_fp32"}
    UMA_DEFAULT_SIZE = "uma-s-1p1"
    SUPPORTED_HESSIAN_MODES = {"analytic", "numerical"}

    DEFAULTS = {
        "model": None, "device": None, "d4": False,
        "sp": {}, "opt": {}, "ts": {}, "irc": {"method": "gs"}, "scan": {}, "screen": {}, "parmfit": {},
        "freq": {
            "method": "mw", "temperature": 298.15, "pressure_kpa": 101.325,
            "ilowfreq": 2, "verbosity": 1, "treat_imag_as_real": False, "device": "cpu",
        },
        "md": {
            "ensemble": "nve", "timestep": 0.25, "steps": 400000, "temperature": 300.0,
            "traj_every": 100, "log_every": 100, "init_velocities": True, "restart": False,
            "load_state": False, "rst_file": "", "rst_every": 1000, "remove_com": True,
            "remove_com_every": 100, "remove_rotation": False, "remove_angular": False,
            "remove_angular_every": 0, "random_seed": None, "thermostat": "langevin",
            "friction": 0.001, "tau_t": 100.0, "barostat": "c-rescale", "pressure": 1.0,
            "tau_p": 2000.0, "compressibility": 4.5e-5, "mdp": None, "traj_format": "xyz", "debug": False,
        },
    }
    IMPLEMENTATION_MAP = {
        "opt": {"lbfgs", "rfo", "sd", "cg", "sdcg", "tric", "dlc", ""},
        "scan": {"lbfgs", "rfo", "sd", "cg", "sdcg"},
        "ts": {"prfo", "string", "neb", "dimer", "autoneb", "dmf"},
        "freq": {"mw", "nonmw", "both"},
        "sp": set(),
        "irc": {"gs", "hpc", "eulerpc", "lqa"},
        "md": {"nve", "nvt", "npt"},
        "screen": {"lbfgs", "tric", "dlc", ""},
        "parmfit": {"refinement", "ncaa", "metalaa"},
    }
    GLOBAL_PARAMS = {"model", "model_options", "device", "gpuid", "d4", "pbc", "solv", "level"}
    LBFGS_PARAMS = {"memory", "curvature", "max_step", "max_iter", "verbose", "log_final_paths"}
    RFO_PARAMS = {
        "max_iter", "trust_radius_init", "trust_radius_min", "trust_radius_max",
        "eta_shrink", "eta_expand", "evals_eps", "mu_margin", "max_bisect_it",
        "hessian_update", "hessian_recalc", "verbose", "log_final_paths",
    }
    SDCG_PARAMS = {
        "max_step", "max_iter", "verbose", "sd_enabled", "cg_enabled", "sd_max_iter",
        "cg_switch_fmax", "cg_restart_threshold", "cg_beta_method", "diis_enabled",
        "diis_store_every", "diis_min_snapshots", "diis_memory", "log_final_paths",
    }
    TRIC_PARAMS = {
        "max_iter", "trust_radius_init", "trust_radius_min", "trust_radius_max",
        "max_step", "bond_scale", "linear_angle_deg", "svd_tol",
        "backtransform_tol", "backtransform_max_iter", "hessian_update",
        "verbose", "log_final_paths",
    }
    OPT_METHOD_PARAMS = {
        "lbfgs": LBFGS_PARAMS, "rfo": RFO_PARAMS,
        "sd": SDCG_PARAMS, "cg": SDCG_PARAMS, "sdcg": SDCG_PARAMS,
        "tric": TRIC_PARAMS, "dlc": TRIC_PARAMS,
    }
    SCAN_PARAMS = {"method", "mode"}
    SCREEN_PARAMS = {
        "method", "opt_method", "window", "energy_window_kcal", "rmsd", "rmsd_tol",
        "energy_tol", "energy_tol_kcal", "heavy_only", "min_keep",
        "coarse_opt", "coarse_max_iter", "stage1_max_iter", "stage1_f_max_th", "stage1_f_rms_th",
        "max_iter", "stage3_max_iter", "stage3_f_max_th", "stage3_f_rms_th",
        "stage3_dp_max_th", "stage3_dp_rms_th",
        "freq", "run_freq", "freq_window", "freq_window_kcal",
        "temp", "temperature", "ilowfreq", "batch_size", "verbose",
    }
    _EXPLICIT_ONLY_SOLV = {
        "radius", "padding", "shape", "box_size", "density", "density_scale", "number",
        "clash_method", "tolerance", "vdw_scale", "vdw_fallback_radius", "seed", "randomize",
        "write_shell", "shell_cutoff", "solvent_pdb", "clash_cutoff", "write_cell",
    }
    SOLV_PARAMS = _EXPLICIT_ONLY_SOLV | {
        "method", "implicit", "explicit", "solvent", "experimental",
        "source_root", "model_path", "hessian_chunk", "tf32", "execution_mode",
    }
    SOLV_REMOVED_PARAMS = {
        "fix_dis": (
            "Explicit solvent 'fix_dis' has been removed: clusters are now non-periodic and "
            "no atom constraints are written. Use write_shell=true with shell_cutoff=<Å> to "
            "export a solute-centred shell instead."
        ),
    }
    VALIDATED_TASK_PARAMS = {"opt", "scan", "md", "screen"}
    TS_REFINE_MAP = {"neb": {"cineb", "nebts"}, "string": {"cistring", "stringts"}, "dmf": {"prfo", "dimer"}}
    SOLVENT_NAME_KEYS = {"implicit", "explicit", "solvent"}
    _LOCANT_END = re.compile(r"(?:^|[-,])(?:\d+|[A-Za-z])$")
    _LOCANT_START = re.compile(r"(?:\d|[A-Za-z]-)")

    def __init__(self, params: Dict[str, Any], task: str, output_path: Optional[str] = None):
        self.params, self.task, self.output_path = params, task, output_path

    @classmethod
    def _fail(cls, output_path: Optional[str], msg: str, log_msg: Optional[str] = None) -> None:
        cls._log_error(output_path, log_msg if log_msg is not None else msg)
        raise ValueError(msg)

    @classmethod
    def from_settings(cls, settings_lines: List[str], output_path: Optional[str] = None) -> "CommandControl":
        params: Dict[str, Any] = {}
        task: Optional[str] = None
        seen_keys: set[str] = set()
        log_lines = ["Parsing # commands...\n"]

        for raw in settings_lines:
            line = raw.strip()
            if not line.startswith("#"):
                continue
            m = re.match(r"#\s*([A-Za-z0-9_]+)\s*(?:=\s*([^()\s]+))?\s*(?:\((.*)\))?", line)
            if not m:
                continue
            key, assign_val, paren_val = m.group(1).strip().lower(), m.group(2), m.group(3)

            if key in cls.SUPPORTED_TASKS:
                if task and task != key:
                    cls._fail(output_path, f"Multiple tasks defined: '{task}' and '{key}'.")
                task = key
                params.update({k: v for k, v in cls.DEFAULTS.get(key, {}).items() if k not in seen_keys})
                log_lines.append(f"Task set to '{task}'\n")
                inline_md_keys: set[str] = set()
                if paren_val:
                    cls._parse_nested(params, paren_val)
                    if task == "md":
                        inline_md_keys = {kv.split("=", 1)[0].strip().lower() for kv in paren_val.split(",") if "=" in kv}
                if task == "md" and params.get("mdp"):
                    cls._load_mdp(params, inline_md_keys, output_path)
                continue

            if key in seen_keys:
                cls._fail(output_path, f"Duplicate parameter: '{key}'.")
            seen_keys.add(key)

            if paren_val is not None and assign_val is not None:
                sub: Dict[str, Any] = {}
                cls._parse_nested(sub, paren_val)
                params[key] = cls._auto_cast(assign_val.strip(), key)
                params[f"{key}_options"] = sub
                log_lines.append(f"Global parameter: {key} = {params[key]} with options {sub}\n")
            elif paren_val:
                if key == "pbc":
                    params["pbc"] = cls._parse_pbc(paren_val, output_path)
                    log_lines.append(f"Global parameter: pbc = {params['pbc']}\n")
                else:
                    sub = {}
                    cls._parse_nested(sub, paren_val)
                    params[key] = sub
                    log_lines.append(f"Global nested parameter: {key} = {sub}\n")
            elif assign_val:
                params[key] = cls._auto_cast(assign_val.strip(), key)
                log_lines.append(f"Global parameter: {key} = {params[key]}\n")
            else:
                params[key] = True
                log_lines.append(f"Global flag: {key} = True\n")

        if not task:
            task = "sp"
            params.update(cls.DEFAULTS.get("sp", {}))
            log_lines.append("No task specified. Defaulting to 'sp'.\n")

        cls._normalize_params(params)
        if "batch_size" in params:
            sz = params["batch_size"]
            if isinstance(sz, bool) or not isinstance(sz, int) or sz < 1:
                raise ValueError("batch_size must be a positive integer")
        cls._normalize_method_flags(params, task, output_path)
        cls._validate(params, task, output_path)
        cls._log_info(output_path, log_lines)
        return cls(params, task, output_path)

    @staticmethod
    def _normalize_key(key: str) -> str:
        return key.strip().replace("\ufeff", "").lower()

    @staticmethod
    def _split_nested(inner: str) -> List[str]:
        items: List[str] = []
        for kv in inner.split(","):
            if items and "=" not in kv and "=" in items[-1]:
                k, v = items[-1].split("=", 1)
                if (CommandControl._normalize_key(k) in CommandControl.SOLVENT_NAME_KEYS
                        and CommandControl._LOCANT_END.search(v.strip())
                        and CommandControl._LOCANT_START.match(kv.strip())):
                    items[-1] = f"{items[-1].rstrip()},{kv.strip()}"
                    continue
            items.append(kv)
        return items

    @staticmethod
    def _parse_nested(target: Dict[str, Any], inner: str) -> None:
        for kv in CommandControl._split_nested(inner):
            kv = kv.strip()
            if "=" in kv:
                k, v = kv.split("=", 1)
                nk = CommandControl._normalize_key(k)
                target[nk] = CommandControl._auto_cast(v.strip(), nk)
            else:
                target[CommandControl._normalize_key(kv)] = True

    @classmethod
    def _parse_pbc(cls, inner: str, output_path: Optional[str]) -> List[float]:
        try:
            vals = [float(x.strip()) for x in inner.lstrip("=").strip().split(",")]
        except ValueError as exc:
            cls._log_error(output_path, f"Invalid PBC values: {inner} - {exc}")
            raise ValueError(f"Invalid PBC values: {inner}") from exc
        if len(vals) == 2:
            return [vals[0], vals[1], 1000.0, 90.0, 90.0, 90.0]
        if len(vals) == 3:
            return [vals[0], vals[1], vals[2], 90.0, 90.0, 90.0]
        if len(vals) == 6:
            return vals
        cls._fail(output_path,
                  f"PBC requires 2, 3, or 6 values (a,b[,c][,alpha,beta,gamma]), got {len(vals)}.",
                  f"PBC requires 2, 3, or 6 values, got {len(vals)}.")

    @staticmethod
    def _auto_cast(value: str, key: str = "") -> Any:
        lo = value.lower()
        if lo in {"true", "false"}:
            return lo == "true"
        if key == "ion_ff":
            return value
        for fn in (int, float):
            try:
                return fn(value)
            except Exception:
                pass
        return value

    @classmethod
    def _load_mdp(cls, params: Dict[str, Any], inline_keys: set[str], output_path: Optional[str] = None) -> None:
        from ..dispatcher.md.mdp_reader import parse_mdp
        mdp_path = params["mdp"]
        try:
            mdp_params = parse_mdp(mdp_path)
        except FileNotFoundError:
            cls._log_error(output_path, f"MDP file not found: {mdp_path!r}"); raise
        except ValueError as exc:
            cls._log_error(output_path, str(exc)); raise
        defaults = cls.DEFAULTS.get("md", {})
        for k, v in mdp_params.items():
            if k in defaults and k not in inline_keys:
                params[k] = v
        if "remove_rotation" in mdp_params and "remove_angular" not in mdp_params:
            params["remove_angular"] = params["remove_rotation"]

    @classmethod
    def _normalize_params(cls, params: Dict[str, Any]) -> None:
        if "remove_angular" not in params and "remove_rotation" in params:
            params["remove_angular"] = params["remove_rotation"]
        if params.get("remove_angular"):
            params["remove_com"] = True
        if params.get("model") is not None:
            params["model"] = str(params["model"]).strip().lower()
        if isinstance(params.get("model_options"), dict):
            for k in ("task", "size", "hessian", "inference"):
                if isinstance(params["model_options"].get(k), str):
                    params["model_options"][k] = params["model_options"][k].lower()
        if isinstance(params.get("solv"), dict):
            sv = params["solv"]
            for k in ("shape", "explicit", "method", "implicit", "solvent", "clash_method", "execution_mode"):
                if isinstance(sv.get(k), str):
                    sv[k] = sv[k].lower()
            if sv.get("shape") == "box":
                sv["shape"] = "cube"
        if isinstance(params.get("ensemble"), str):
            params["ensemble"] = params["ensemble"].lower()

    @classmethod
    def _normalize_method_flags(cls, params: Dict[str, Any], task: str, output_path: Optional[str]) -> None:
        allowed = {m for m in cls.IMPLEMENTATION_MAP.get(task, set()) if m}
        flags = sorted(m for m in allowed if params.get(m) is True)
        if not flags:
            return
        if len(flags) > 1:
            cls._fail(output_path, f"Multiple method flags for task '{task}': {flags}")
        method, cur = flags[0], params.get("method")
        if cur is not None and cur != method:
            cls._fail(output_path, f"Conflicting method settings for task '{task}': '{cur}' and '{method}'")
        params["method"] = method
        del params[method]

    @classmethod
    def _raise_unknown_param(cls, output_path: Optional[str], context: str, key: str, allowed: set[str]) -> None:
        msg = f"Unknown {context} parameter: '{key}'."
        match = get_close_matches(key, sorted(allowed), n=1, cutoff=0.72)
        if match:
            msg += f" Did you mean '{match[0]}'?"
        cls._fail(output_path, msg)

    @classmethod
    def _allowed_task_params(cls, task: str, params: Dict[str, Any]) -> Optional[set[str]]:
        if task not in cls.VALIDATED_TASK_PARAMS:
            return None
        allowed = set(cls.GLOBAL_PARAMS)
        if task == "md":
            return allowed | set(cls.DEFAULTS["md"])
        if task == "screen":
            return allowed | cls.SCREEN_PARAMS
        method = str(params.get("method") or "lbfgs").lower()
        mp = cls.OPT_METHOD_PARAMS.get(method) or set().union(*cls.OPT_METHOD_PARAMS.values())
        allowed |= {"method", "batch_size"} | mp
        if task == "scan":
            allowed |= cls.SCAN_PARAMS
        return allowed

    @classmethod
    def _validate_unknown_params(cls, params: Dict[str, Any], task: str, output_path: Optional[str]) -> None:
        allowed = cls._allowed_task_params(task, params)
        if allowed is not None:
            for k in params:
                if k not in allowed:
                    cls._raise_unknown_param(output_path, task.upper(), k, allowed)
        if "solv" in params:
            sv = params["solv"]
            if not isinstance(sv, dict):
                cls._fail(output_path, "Solvation settings must use '#solv(key=value,...)' syntax.")
            for k in sv:
                if k in cls.SOLV_REMOVED_PARAMS:
                    cls._fail(output_path, cls.SOLV_REMOVED_PARAMS[k])
                if k not in cls.SOLV_PARAMS:
                    cls._raise_unknown_param(output_path, "solvation", k, cls.SOLV_PARAMS)

    @classmethod
    def _validate_solvation(cls, params: Dict[str, Any], task: str, output_path: Optional[str]) -> None:
        sv = params.get("solv")
        if not isinstance(sv, dict):
            return
        alias = sv.pop("solvent", None)
        if alias is not None:
            exp, imp = sv.get("explicit"), sv.get("implicit")
            if exp is None and imp is None:
                sv["implicit" if sv.get("method") else "explicit"] = alias
            elif alias not in {exp, imp}:
                cls._fail(output_path, "Conflicting solvation alias 'solvent': use explicit=<name> and/or implicit=<name> directly when they differ.")
        for k in ("randomize", "write_shell", "experimental"):
            if k in sv and not isinstance(sv[k], bool):
                cls._fail(output_path, f"Solvation {k} must be 'true' or 'false'.")

        method, explicit, implicit = sv.get("method"), sv.get("explicit"), sv.get("implicit")
        if method is not None:
            method = str(method).lower()
            sv["method"] = method
            if method not in {"gbsa", "anysolv"}:
                cls._fail(output_path, "Implicit solvation method must be 'gbsa' or 'anysolv'.")
        anysolv_keys = sorted(k for k in ("source_root", "model_path", "hessian_chunk", "tf32", "execution_mode") if k in sv)
        if anysolv_keys and method != "anysolv":
            cls._fail(output_path, f"{', '.join(anysolv_keys)} is only valid with method=anysolv.")
        if explicit is not None and implicit is not None:
            cls._fail(output_path, "Use either explicit=<solvent> or implicit=<solvent>, not both.")

        if implicit is not None:
            if method not in {"gbsa", "anysolv"}:
                cls._fail(output_path, "Implicit solvation requires method=gbsa or method=anysolv.")
            if str(implicit).lower() in {"", "none"}:
                cls._fail(output_path, "Implicit solvation requires a real solvent name, not 'none'.")
            conflicts = sorted(k for k in cls._EXPLICIT_ONLY_SOLV if k in sv)
            if method == "anysolv":
                if sv.get("experimental") is not True:
                    cls._fail(output_path, "AnySolv implicit solvation adds an unvalidated gas-model + AnySolv combination; add experimental=true in #solv(...) to request it explicitly.")
                if not str(sv.get("source_root") or "").strip():
                    cls._fail(output_path, "method=anysolv requires source_root=<path to the pinned AnySolv source checkout>.")
                ch = sv.get("hessian_chunk")
                if ch is not None and (isinstance(ch, bool) or not isinstance(ch, int) or ch < 1):
                    cls._fail(output_path, "hessian_chunk must be a positive integer (Hessian rows per pass).")
                if "tf32" in sv and not isinstance(sv["tf32"], bool):
                    cls._fail(output_path, "Solvation tf32 must be 'true' or 'false'.")
                em = sv.get("execution_mode")
                if em is not None and str(em).lower() not in cls.SUPPORTED_ANYSOLV_EXECUTION_MODES:
                    cls._fail(
                        output_path,
                        f"Unsupported AnySolv execution_mode: '{em}'. Supported: {sorted(cls.SUPPORTED_ANYSOLV_EXECUTION_MODES)}",
                    )
                if "pbc" in params:
                    cls._fail(output_path, "AnySolv implicit solvation is non-periodic; remove #pbc.")
                if conflicts:
                    cls._fail(output_path, f"Explicit-solvent options cannot be combined with implicit AnySolv solvation: {', '.join(conflicts)}.")
                return
            if sv.get("experimental") is not True:
                cls._fail(output_path, "Implicit GB-polar/QEq solvation is experimental and energy-only; add experimental=true in #solv(...) to request it explicitly.")
            if task != "sp":
                cls._fail(output_path, "Implicit GB-polar/QEq solvation is currently energy-only and may be used only with task 'sp'.")
            if params.get("verbose", 0) >= 1:
                cls._fail(output_path, "Implicit GB-polar/QEq solvation is energy-only and supports only #sp(verbose=0); verbose=1 requests gradients/forces.")
            if "pbc" in params:
                cls._fail(output_path, "Implicit GB-polar/QEq solvation is non-periodic; remove #pbc.")
            if conflicts:
                cls._fail(output_path, f"Explicit-solvent options cannot be combined with implicit GB-polar solvation: {', '.join(conflicts)}.")
            return

        if method is not None:
            cls._fail(output_path, f"method={method} requires implicit=<solvent>; omit method for explicit solvent.")
        if "experimental" in sv:
            cls._fail(output_path, "experimental=true is only valid with method=gbsa or method=anysolv, implicit=<solvent>.")
        if explicit is None:
            if sv:
                cls._fail(output_path, "Solvation requires either explicit=<solvent> or implicit=<solvent>.")
            return
        if "pbc" in params:
            cls._fail(output_path, "Explicit solvent clusters are non-periodic coordinate-only clusters; remove #pbc or use a periodic solvent backend.")
        if "write_cell" in sv:
            cls._fail(output_path, "Explicit solvent clusters are non-periodic; write_cell/PBC output is not supported.")

        shape = str(sv.get("shape", "sphere")).lower()
        sv["shape"] = "cube" if shape == "box" else shape
        shape = sv["shape"]
        if shape not in {"sphere", "cube"}:
            cls._fail(output_path, "Explicit solvent shape must be 'sphere' or 'cube'.")
        if "seed" in sv and type(sv["seed"]) is not int:
            cls._fail(output_path, "Explicit solvent seed must be an integer; use seed=-1 for non-reproducible sampling.")
        if "number" in sv and (type(sv["number"]) is not int or sv["number"] < 0):
            cls._fail(output_path, "Explicit solvent number must be an integer >= 0.")
        for k in ("radius", "padding", "box_size", "density", "density_scale",
                  "tolerance", "vdw_scale", "vdw_fallback_radius", "shell_cutoff", "clash_cutoff"):
            if k in sv and (isinstance(sv[k], bool) or not isinstance(sv[k], (int, float))):
                cls._fail(output_path, f"Explicit solvent {k} must be numeric.")
        if "solvent_pdb" in sv and (not isinstance(sv["solvent_pdb"], str) or not sv["solvent_pdb"].strip()):
            cls._fail(output_path, "Explicit solvent solvent_pdb must be a non-empty path string.")
        if "clash_method" not in sv:
            sv["clash_method"] = "distance" if ("tolerance" in sv or "clash_cutoff" in sv) else "vdw"
        if sv["clash_method"] not in {"vdw", "distance"}:
            cls._fail(output_path, "Explicit solvent clash_method must be 'vdw' or 'distance'.")
        if "padding" in sv and sv["padding"] <= 0:
            cls._fail(output_path, "Explicit solvent padding must be > 0.")

        if shape == "sphere":
            if "padding" in sv and "radius" in sv:
                cls._fail(output_path, "Explicit solvent padding derives the sphere radius from the solute envelope; do not combine padding with radius.")
            rad = sv.get("radius", 10.0)
            if rad <= 0:
                cls._fail(output_path, "Explicit solvent radius must be > 0 for shape=sphere.")
            if "padding" not in sv:
                sv.setdefault("radius", rad)
            if "box_size" in sv:
                cls._fail(output_path, "Explicit solvent box_size is only valid for shape=cube.")
        else:
            if "radius" in sv:
                cls._fail(output_path, "Explicit solvent radius is only valid for shape=sphere.")
            if "padding" in sv and "box_size" in sv:
                cls._fail(output_path, "Explicit solvent padding derives the cube box_size from the solute envelope; do not combine padding with box_size.")
            if "padding" not in sv and "box_size" not in sv:
                cls._fail(output_path, "Explicit solvent shape=cube requires box_size.")
            if "box_size" in sv and sv["box_size"] <= 0:
                cls._fail(output_path, "Explicit solvent box_size must be > 0.")

        for k in ("density", "density_scale"):
            if k in sv and sv[k] <= 0:
                cls._fail(output_path, f"Explicit solvent {k} must be > 0.")
        if sv["clash_method"] == "vdw":
            if "tolerance" in sv or "clash_cutoff" in sv:
                cls._fail(output_path, "Explicit solvent tolerance/clash_cutoff are only valid with clash_method=distance.")
            for k in ("vdw_scale", "vdw_fallback_radius"):
                if k in sv and sv[k] <= 0:
                    cls._fail(output_path, f"Explicit solvent {k} must be > 0.")
        else:
            if "tolerance" in sv and sv["tolerance"] <= 0:
                cls._fail(output_path, "Explicit solvent tolerance must be > 0.")
            if "vdw_scale" in sv or "vdw_fallback_radius" in sv:
                cls._fail(output_path, "Explicit solvent vdw_scale/vdw_fallback_radius are only valid with clash_method=vdw.")
            if "clash_cutoff" in sv and sv["clash_cutoff"] <= 0:
                cls._fail(output_path, "Explicit solvent clash_cutoff must be > 0.")
        if sv.get("write_shell", False):
            if "shell_cutoff" not in sv:
                cls._fail(output_path, "Explicit solvent write_shell=true requires shell_cutoff.")
            if sv["shell_cutoff"] <= 0:
                cls._fail(output_path, "Explicit solvent shell_cutoff must be > 0.")

    @classmethod
    def _validate(cls, params: Dict[str, Any], task: str, output_path: Optional[str]) -> None:
        model = params.get("model")
        cls._validate_unknown_params(params, task, output_path)
        cls._validate_solvation(params, task, output_path)
        if params.get("gpuid") is not None and not isinstance(params["gpuid"], int):
            cls._fail(output_path, "GPU ID must be an integer.")
        if "d4" in params and not isinstance(params["d4"], bool):
            cls._fail(output_path, "D4 must be 'true' or 'false'.")
        if task == "sp":
            if "verbosity" in params:
                cls._fail(output_path, "SP uses 'verbose', not 'verbosity'.")
            if "verbose" in params and (type(params["verbose"]) is not int or params["verbose"] not in {0, 1}):
                cls._fail(output_path, "SP verbose must be 0 or 1.")
        if "method" in params:
            if task == "md":
                cls._fail(output_path, "'method' is not valid for MD tasks. Use 'ensemble=' to choose nve/nvt/npt.",
                          "'method' is not valid for MD tasks; use 'ensemble=' instead.")
            allowed = cls.IMPLEMENTATION_MAP.get(task, set())
            if allowed and params["method"] not in allowed:
                cls._fail(output_path, f"Method '{params['method']}' not implemented for task '{task}'.")
        if task == "ts" and "refine" in params:
            method = params.get("method")
            allowed_ref = cls.TS_REFINE_MAP.get(method)
            if allowed_ref is None:
                cls._fail(output_path, f"'refine' is not valid for TS method '{method}'.")
            if params["refine"] not in allowed_ref:
                cls._fail(output_path, f"Refine '{params['refine']}' not implemented for TS method '{method}'.")
        if task == "md":
            ens, allowed = params.get("ensemble", "nve"), cls.IMPLEMENTATION_MAP["md"]
            if ens not in allowed:
                cls._fail(output_path, f"MD ensemble '{ens}' not supported. Choose from: {sorted(allowed)}",
                          f"MD ensemble '{ens}' not supported.")
            cls._validate_md_domains(params, ens, output_path)
        elif "ensemble" in params:
            cls._fail(output_path, f"'ensemble' is only valid for MD tasks, not '{task}'.")
        if task == "screen":
            cls._validate_screen_domains(params, output_path)
        if "pbc" in params:
            pv = params["pbc"]
            if not isinstance(pv, list) or len(pv) != 6:
                cls._fail(output_path, "PBC must be a list of 6 values.",
                          "PBC must be a list of 6 values [a, b, c, alpha, beta, gamma].")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in pv):
                cls._fail(output_path, "PBC parameters must be finite numbers.")
            if any(pv[i] <= 0 for i in range(3)):
                cls._fail(output_path, "PBC lattice parameters must be positive.",
                          "PBC lattice parameters (a, b, c) must be positive.")
            if any(pv[i] <= 0 or pv[i] >= 180 for i in range(3, 6)):
                cls._fail(output_path, "PBC angles must be in range (0, 180).",
                          "PBC angles (alpha, beta, gamma) must be in range (0, 180).")
            alpha, beta, gamma = float(pv[3]), float(pv[4]), float(pv[5])
            ca, cb, cg = math.cos(math.radians(alpha)), math.cos(math.radians(beta)), math.cos(math.radians(gamma))
            gram_det = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
            if (
                alpha + beta + gamma >= 360.0
                or alpha + beta <= gamma
                or beta + gamma <= alpha
                or gamma + alpha <= beta
                or gram_det <= 1e-12
            ):
                cls._fail(
                    output_path,
                    f"Invalid PBC angles ({alpha}, {beta}, {gamma}): must satisfy alpha+beta+gamma < 360 "
                    "and spherical triangle inequalities for positive triclinic cell volume.",
                )

        mo = params.get("model_options", {})
        if model == "uma":
            for opt, valid, label in (
                ("task", cls.SUPPORTED_UMA_TASKS, "UMA task"),
                ("size", cls.SUPPORTED_UMA_SIZES, "UMA size"),
                ("inference", cls.SUPPORTED_UMA_INFERENCE, "UMA inference mode"),
            ):
                val = mo.get(opt)
                if val is not None and val not in valid:
                    cls._fail(output_path, f"Unsupported {label}: '{val}'. Supported: {sorted(valid)}")
            if mo.get("size") is None:
                mo.setdefault("size", cls.UMA_DEFAULT_SIZE)
                params["model_options"] = mo
            if "pbc" in params and mo.get("task") == "omol":
                cls._fail(output_path, "PBC is incompatible with UMA task='omol'.")
        hm = mo.get("hessian")
        if hm is not None and hm not in cls.SUPPORTED_HESSIAN_MODES:
            cls._fail(output_path, f"Unsupported Hessian mode: '{hm}'. Supported: {sorted(cls.SUPPORTED_HESSIAN_MODES)}")

    @classmethod
    def _validate_md_domains(cls, params: Dict[str, Any], ensemble: str, output_path: Optional[str]) -> None:
        def _is_num(v) -> bool:
            return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)

        def _is_int(v) -> bool:
            return not isinstance(v, bool) and isinstance(v, int)

        for k in ("timestep", "tau_t", "tau_p", "compressibility"):
            if k in params and (not _is_num(params[k]) or params[k] <= 0):
                cls._fail(output_path, f"MD {k} must be finite and > 0; got {params[k]!r}.")
        if "friction" in params and (not _is_num(params["friction"]) or params["friction"] < 0):
            cls._fail(output_path, f"MD friction must be finite and >= 0; got {params['friction']!r}.")
        if "temperature" in params:
            t = params["temperature"]
            min_t_ok = _is_num(t) and (t > 0 if ensemble in {"nvt", "npt"} else t >= 0)
            if not min_t_ok:
                op = "> 0" if ensemble in {"nvt", "npt"} else ">= 0"
                cls._fail(output_path, f"MD temperature must be finite and {op}; got {t!r}.")
        if "pressure" in params and not _is_num(params["pressure"]):
            cls._fail(output_path, f"MD pressure must be a finite number; got {params['pressure']!r}.")
        for k in ("steps", "traj_every", "log_every", "rst_every", "remove_com_every", "remove_angular_every"):
            if k in params and (not _is_int(params[k]) or params[k] < 0):
                cls._fail(output_path, f"MD {k} must be an integer >= 0; got {params[k]!r}.")

    @classmethod
    def _validate_screen_domains(cls, params: Dict[str, Any], output_path: Optional[str]) -> None:
        def _is_num(v) -> bool:
            return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)

        def _is_int(v) -> bool:
            return not isinstance(v, bool) and isinstance(v, int)

        for k in ("temp", "temperature", "stage1_f_max_th", "stage1_f_rms_th",
                  "stage3_f_max_th", "stage3_f_rms_th", "stage3_dp_max_th", "stage3_dp_rms_th"):
            if k in params and params[k] is not None and (not _is_num(params[k]) or params[k] <= 0):
                cls._fail(output_path, f"Screen {k} must be finite and > 0; got {params[k]!r}.")
        for k in ("window", "energy_window_kcal", "rmsd", "rmsd_tol",
                  "energy_tol", "energy_tol_kcal", "freq_window", "freq_window_kcal"):
            if k in params and params[k] is not None and (not _is_num(params[k]) or params[k] < 0):
                cls._fail(output_path, f"Screen {k} must be finite and >= 0; got {params[k]!r}.")
        if "min_keep" in params and (not _is_int(params["min_keep"]) or params["min_keep"] < 1):
            cls._fail(output_path, f"Screen min_keep must be an integer >= 1; got {params['min_keep']!r}.")
        for k in ("coarse_max_iter", "stage1_max_iter"):
            if k in params and (not _is_int(params[k]) or params[k] < 0):
                cls._fail(output_path, f"Screen {k} must be an integer >= 0; got {params[k]!r}.")
        for k in ("max_iter", "stage3_max_iter"):
            if k in params and (not _is_int(params[k]) or params[k] < 1):
                cls._fail(output_path, f"Screen {k} must be an integer >= 1; got {params[k]!r}.")
        if "ilowfreq" in params and (not _is_int(params["ilowfreq"]) or params["ilowfreq"] not in {0, 1, 2, 3}):
            cls._fail(output_path, f"Screen ilowfreq must be one of 0, 1, 2, 3; got {params['ilowfreq']!r}.")

    @staticmethod
    def _log_info(output_path: Optional[str], lines: List[str]) -> None:
        if output_path:
            with open(output_path, "a") as h:
                h.writelines(lines)

    @staticmethod
    def _log_error(output_path: Optional[str], message: str) -> None:
        if output_path:
            with open(output_path, "a") as h:
                h.write(f"ERROR: {message}\n")

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        return self.params.get(key, default)

    def as_dict(self) -> Dict[str, Any]:
        return {**self.params, "task": self.task}

    def summary(self) -> str:
        lines = ["Parsed configuration:\n", "-" * 40 + "\n", f"Task: {self.task}\n"]
        mo = self.params.get("model_options") or {}
        for k, v in self.params.items():
            if k == "model_options":
                continue
            if k == "model" and isinstance(v, str) and mo:
                v = f"{v}({','.join(f'{ok}={ov}' for ok, ov in mo.items())})"
            lines.append(f"{k:<15}: {v}\n")
        return "".join(lines)

    def __repr__(self) -> str:
        return f"CommandControl(task={self.task}, params={self.params})"
