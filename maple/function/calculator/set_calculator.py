from __future__ import annotations

import importlib
import inspect
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Protocol

import ase
from ase import Atoms

from ..route2_smd_profiles import (
    pure_macepolar_allows_charged,
    route2_max_molecular_mass_da,
    resolve_route2_smd_profile,
    route2_smd_profile_spec,
    route2_smd_profiles_for_provider,
    validate_route2_smd_profile,
    validate_route2_smd_response_mode,
)
from ..route2_solvents import normalize_route2_solvent_name
from ..route2_model_contracts import (
    route2_model_family_label,
    validate_route2_input_model_family,
)
from .calculator_base import (
    _IMPLICIT_SOLVENT_FACTORY_TOKEN,
    atoms_has_pbc,
    get_registered_calculator,
    import_calculator_plugin,
    load_calculator_plugins_from_env,
    normalize_none_option,
    validate_implicit_solvent_choice,
)


HF_REPO_ID = 'Wayne7815/MAPLE_models'
HF_MODEL_REVISION = 'd5d8eb902246fb3f0e3b24e0d4bbcdc12f12e816'
_COMMON_MODEL_OPTION_KEYS = {'module', 'model_path', 'hessian'}


class TextLogSink(Protocol):
    def __call__(self, text: str) -> None: ...


# Static seed map: builtin name → module that registers the calculator class.
# External users add backends via input-header `module=` or the
# MAPLE_CALCULATOR_PLUGINS env var; this dict is for shipped backends only.
_BUILTIN_NAME_TO_MODULE = {
    'ani2x': 'maple.function.calculator.ani._ani_calculator',
    'ani1x': 'maple.function.calculator.ani._ani_calculator',
    'ani1ccx': 'maple.function.calculator.ani._ani_calculator',
    'ani1xnr': 'maple.function.calculator.ani._ani_calculator',
    'aimnet2': 'maple.function.calculator.aimnet._aimnet2_calculator',
    'aimnet2nse': 'maple.function.calculator.aimnet._aimnet2_calculator',
    'maceoff23s': 'maple.function.calculator.mace._mace_calculator',
    'maceoff23m': 'maple.function.calculator.mace._mace_calculator',
    'maceoff23l': 'maple.function.calculator.mace._mace_calculator',
    'egret': 'maple.function.calculator.mace._mace_calculator',
    'maceomol': 'maple.function.calculator.mace._mace_general_calculator',
    'macepols': 'maple.function.calculator.mace._macepol_calculator',
    'macepolm': 'maple.function.calculator.mace._macepol_calculator',
    'macepoll': 'maple.function.calculator.mace._macepol_calculator',
    'uma': 'maple.function.calculator.uma._uma_calculator',
}


_plugins_loaded_from_env = False


def _compact_model_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace('_', '')
        .replace('-', '')
        .replace(' ', '')
        .replace('(', '')
        .replace(')', '')
    )


_BUILTIN_ALIAS_TO_NAME = {
    _compact_model_name(name): name for name in _BUILTIN_NAME_TO_MODULE
}


def _builtin_canonical_name(name: str) -> Optional[str]:
    return _BUILTIN_ALIAS_TO_NAME.get(_compact_model_name(name))


def _model_download_url(filename: str) -> str:
    import os

    revision = os.environ.get('MAPLE_MODEL_REVISION', HF_MODEL_REVISION).strip() or HF_MODEL_REVISION
    return f'https://huggingface.co/{HF_REPO_ID}/resolve/{revision}/{filename}'


def _normalize_model_options(model_options: Optional[dict]) -> dict:
    """Normalize option keys and enum-like values without touching path values."""
    options = {}
    for raw_key, raw_value in (model_options or {}).items():
        key = str(raw_key).strip().lower()
        if raw_value is None:
            value = None
        elif key in {'hessian', 'coulomb_method', 'inference', 'task', 'size'}:
            value = str(raw_value).strip().lower()
        elif key in {'module', 'model_path', 'checkpoint_path'}:
            value = str(raw_value).strip()
        elif isinstance(raw_value, str):
            value = raw_value.strip()
        else:
            value = raw_value
        options[key] = value
    return options


class SetCalculator:
    def __init__(
        self,
        device,
        model: str,
        output: str,
        atoms: Optional[Atoms] = None,
        d4: bool = False,
        implicit: str = 'None',
        solvent: str = 'None',
        model_options: Optional[dict] = None,
        solvation_options: Optional[dict] = None,
        charge_options: Optional[dict] = None,
        log_sink: TextLogSink | None = None,
    ) -> None:
        if log_sink is not None and not callable(log_sink):
            raise TypeError('log_sink must be callable or None.')
        self.output = output
        self._log_sink = log_sink
        self._log_sink_error: BaseException | None = None
        self.model = str(model).strip().lower()
        self.d4 = d4
        self.device = device
        self.atoms = atoms
        self.implicit = normalize_none_option(implicit)
        self.solvent = normalize_none_option(solvent)
        self.model_options = _normalize_model_options(model_options)
        atom_info = getattr(atoms, 'info', {}) if atoms is not None else {}
        if solvation_options is None:
            solvation_options = atom_info.get('_maple_solvation_options', {})
        if charge_options is None:
            charge_options = atom_info.get('_maple_charge_options', {})
        self.solvation_options = dict(solvation_options)
        self.charge_options = dict(charge_options)
        self._model_error_logged = False

    def _model_dir(self) -> Path:
        return Path(__file__).parent / 'model'

    def _model_dir_description(self) -> str:
        model_dir = self._model_dir()
        resolved_dir = model_dir.resolve()
        if resolved_dir != model_dir:
            return f'{model_dir} (resolved: {resolved_dir})'
        return str(model_dir)

    def _log_model_error(self, message: str) -> None:
        self._model_error_logged = True
        self.log_error(message)

    def _validate_solvent_config(self) -> None:
        self.implicit, self.solvent = validate_implicit_solvent_choice(
            self.implicit,
            self.solvent,
        )
        if self.implicit == 'none':
            return

        configured_method = str(
            self.solvation_options.get('method', '')
        ).strip().lower()
        if configured_method != self.implicit:
            raise ValueError(
                "Implicit-solvent selector mismatch: "
                f"implicit={self.implicit!r}, solv.method={configured_method!r}."
            )
        if self.solvation_options.get('experimental') is not True:
            raise ValueError(
                "Implicit solvation is an uncertified research path; "
                "set experimental=true explicitly."
            )
        if self.atoms is not None and atoms_has_pbc(self.atoms):
            raise ValueError(
                "Implicit solvation is non-periodic only; "
                "remove #pbc or use a periodic solvent backend."
            )

        if self.implicit == 'gbsa':
            configured_solvent = normalize_none_option(
                self.solvation_options.get('implicit', self.solvent)
            )
            if configured_solvent != self.solvent:
                raise ValueError(
                    "Implicit-solvent selector mismatch: "
                    f"solvent={self.solvent!r}, "
                    f"solv.implicit={configured_solvent!r}."
                )
            provider = normalize_none_option(
                self.solvation_options.get('provider')
            )
            if provider not in {'none', 'maple'}:
                raise ValueError(
                    "method=gbsa uses MAPLE's built-in experimental provider; "
                    "omit provider or use provider=maple."
                )
            if self.model_options.get('hessian') is not None:
                raise ValueError(
                    "Experimental implicit GB-polar solvation does not support "
                    "Hessian/HVP workflows."
                )
            return

        if self.implicit != 'smd':
            raise ValueError(
                "Unsupported implicit solvation method: "
                f"{self.implicit!r}; expected 'gbsa' or 'smd'."
            )
        self.solvent = normalize_route2_solvent_name(self.solvent)
        configured_solvent = normalize_route2_solvent_name(
            self.solvation_options.get('implicit', self.solvent)
        )
        if configured_solvent != self.solvent:
            raise ValueError(
                "Implicit-solvent selector mismatch: "
                f"solvent={self.solvent!r}, "
                f"solv.implicit={configured_solvent!r}."
            )
        self.solvation_options['implicit'] = configured_solvent
        if self.atoms is None:
            raise ValueError("Implicit solvation requires one molecule.")
        if self.implicit == 'smd':
            from .extra_correction.implicit.route2_domain import (
                validate_route2_domain,
            )

            if self.d4:
                raise ValueError("Route 2 v1 does not compose D4.")
            if self.model_options.get('hessian') is not None:
                raise ValueError(
                    "Route 2 SMD does not provide a solution-phase Hessian."
                )
            if self.charge_options:
                raise ValueError(
                    "Route 2 obtains its electrostatic source from the selected "
                    "electronic-model adapter; remove #charge(...). MOL2 partial "
                    "charges are ignored."
                )
            provider = str(
                self.solvation_options.get('provider', 'pcmsolver')
            ).lower()
            if provider not in {'pcmsolver', 'pyddx', 'fc-aswig', 'torch'}:
                raise ValueError(
                    "Route 2 provider must be pcmsolver, pyddx, fc-aswig, or torch."
                )
            profile = resolve_route2_smd_profile(
                provider,
                self.solvation_options.get('profile'),
                device=self.device,
            )
            self.solvation_options['profile'] = profile
            supported_profiles = route2_smd_profiles_for_provider(provider)
            if profile not in supported_profiles:
                raise ValueError(
                    f"Route 2 provider={provider} does not support "
                    f"profile={profile}."
                )
            validate_route2_smd_profile(
                provider,
                profile,
                solvent=self.solvent,
            )
            profile_spec = route2_smd_profile_spec(profile)
            validate_route2_domain(
                self.atoms,
                allow_charged=pure_macepolar_allows_charged(profile_spec),
                max_molecular_mass_da=route2_max_molecular_mass_da(profile_spec),
            )
            validate_route2_input_model_family(
                self.model,
                expected_model_family=profile_spec.electronic_model_family,
            )
            if self.model_options:
                model_label = route2_model_family_label(
                    profile_spec.electronic_model_family
                )
                raise ValueError(
                    f"Route 2 uses the frozen unmodified {model_label} profile; "
                    "custom model options are disabled."
                )
            if (
                "mol2" not in self.atoms.info
                and profile_spec.uses_gaff2_carbonyl_oxygen
            ):
                raise ValueError(
                    "This Route-2 profile requires one MOL2 molecule with "
                    "explicit topology/atom types."
                )
            if provider == 'torch' and 'response' not in self.solvation_options:
                self.solvation_options['response'] = 'frozen'
            response = str(self.solvation_options.get('response', 'scf')).lower()
            validate_route2_smd_response_mode(profile_spec, response)
            if (
                provider in {'pyddx', 'fc-aswig', 'torch'}
                and 'cavity_policy' in self.solvation_options
            ):
                raise ValueError(
                    "Route 2 cavity_policy is specific to PCMSolver/GePol."
                )
            if (
                provider == 'pcmsolver'
                and profile_spec.uses_intrinsic_pcmsolver_cavity
                and 'cavity_policy' in self.solvation_options
            ):
                raise ValueError(
                    f"Route 2 profile={profile} owns its cavity generation "
                    "policy; remove cavity_policy."
                )
            if str(self.solvation_options.get('standard_state', '1m')).lower() != '1m':
                raise ValueError("Route 2 standard_state must be 1m.")

    def _discover_calculator_class(self, name: str):
        """Resolve `name` to a registered calculator class.

        Plug-in discovery layers:
        1. Explicit `module=` in model_options (run import_calculator_plugin).
        2. _BUILTIN_NAME_TO_MODULE seed for shipped backends.
        3. MAPLE_CALCULATOR_PLUGINS env var (loaded once per process).
        """
        global _plugins_loaded_from_env
        if not _plugins_loaded_from_env:
            load_calculator_plugins_from_env()
            _plugins_loaded_from_env = True

        normalized = name.lower()
        module_override = self.model_options.get('module')
        if module_override:
            import_calculator_plugin(str(module_override))
        else:
            builtin_name = _builtin_canonical_name(normalized)
            builtin_module = _BUILTIN_NAME_TO_MODULE.get(normalized)
            if builtin_module is None and builtin_name is not None:
                builtin_module = _BUILTIN_NAME_TO_MODULE.get(builtin_name)
            if builtin_module is not None:
                importlib.import_module(builtin_module)

        try:
            cls = get_registered_calculator(normalized)
            self.model = normalized
            return cls
        except KeyError:
            pass

        builtin_name = _builtin_canonical_name(normalized)
        if builtin_name is not None and builtin_name != normalized:
            builtin_module = _BUILTIN_NAME_TO_MODULE.get(builtin_name)
            if builtin_module is not None:
                importlib.import_module(builtin_module)
            try:
                cls = get_registered_calculator(builtin_name)
                self.model = builtin_name
                return cls
            except KeyError:
                pass

        raise ValueError(f"Unsupported model: '{name}'.")

    def _validate_against_class(self, cls) -> None:
        """Pre-instantiation gates: pbc, hessian mode, charge/mult, d4."""
        if self.atoms is not None and atoms_has_pbc(self.atoms) and not getattr(cls, 'SUPPORTS_PBC', False):
            raise NotImplementedError(
                f"Model '{self.model}' is a no-PBC molecular wrapper. "
                "Use UMA or a backend-native PBC calculator for periodic systems."
            )

        mode = self.model_options.get('hessian')
        if mode is not None:
            if mode not in cls.SUPPORTED_HESSIAN_MODES:
                supported_text = ', '.join(sorted(cls.SUPPORTED_HESSIAN_MODES))
                raise ValueError(
                    f"Model '{self.model}' does not support hessian='{mode}'. "
                    f'Supported modes: {supported_text}'
                )

        coulomb_method = self.model_options.get('coulomb_method')
        supported_coulomb = getattr(cls, 'SUPPORTED_COULOMB_METHODS', None)
        if coulomb_method is not None and supported_coulomb is not None:
            if coulomb_method not in supported_coulomb:
                supported_text = ', '.join(sorted(supported_coulomb))
                if coulomb_method == 'ewald':
                    raise NotImplementedError(
                        "AIMNet2 coulomb_method='ewald' requires validated PBC/cell/MIC support; "
                        f"use one of: {supported_text}."
                    )
                raise ValueError(
                    f"Model '{self.model}' does not support coulomb_method='{coulomb_method}'. "
                    f'Supported methods: {supported_text}'
                )

        if self.atoms is not None:
            has_charge = self.atoms.info.get('charge', 0) != 0
            has_mult = self.atoms.info.get('mult', 1) != 1
            if (has_charge or has_mult) and not cls.SUPPORTS_CHARGE_MULT:
                self.log_info(
                    [
                        f"\n [WARNING] Model '{self.model}' does not support charge/multiplicity.\n",
                        f"           charge={self.atoms.info.get('charge', 0)}, ",
                        f"mult={self.atoms.info.get('mult', 1)} will be IGNORED.\n",
                        '           Models with charge/mult support: aimnet2, aimnet2nse, uma, macepols/m/l\n',
                    ]
                )

        if self.d4:
            import inspect

            ctor_params = inspect.signature(cls.__init__).parameters
            if 'd4' not in ctor_params:
                self.log_info(
                    [f"\n [WARNING] D4 is not supported for model '{self.model}'. D4 will be ignored.\n"]
                )

    def _validate_model_options(self, cls) -> None:
        """Fail loudly on misspelled/unsupported model_options for shipped backends."""
        option_keys = getattr(cls, 'OPTION_KEYS', None)
        if option_keys is None:
            return
        allowed = set(_COMMON_MODEL_OPTION_KEYS)
        allowed.update(option_keys)
        unknown = sorted(key for key in self.model_options if key not in allowed)
        if unknown:
            allowed_text = ', '.join(sorted(allowed)) or '(none)'
            raise ValueError(
                f"Unsupported model option(s) for '{self.model}': {', '.join(unknown)}. "
                f"Supported options: {allowed_text}"
            )

    def _explicit_model_path_option(self, cls) -> Optional[str]:
        """Return the ctor kwarg that consumes model_path, or None if unsupported."""
        option = getattr(cls, 'MODEL_PATH_OPTION', None)
        if option:
            return str(option)

        # Compatibility for external plugins that have not adopted the class
        # attribute yet but expose the conventional constructor kwarg.
        try:
            ctor_params = inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            return None
        if 'model_path' in ctor_params:
            return 'model_path'
        if 'checkpoint_path' in ctor_params:
            return 'checkpoint_path'
        return None

    def _resolve_explicit_model_path(self, cls, options: dict) -> Path:
        """Validate an explicit user model_path and prevent silent ignore."""
        path_option = self._explicit_model_path_option(cls)
        if path_option is None:
            raise ValueError(
                f"Model '{self.model}' does not support model_path; remove the option "
                "or use a backend with an explicit model_path/checkpoint_path input."
            )

        if path_option == 'checkpoint_path' and options.get('checkpoint_path'):
            explicit_model_path = Path(str(options['model_path'])).expanduser().resolve()
            explicit_checkpoint_path = Path(str(options['checkpoint_path'])).expanduser().resolve()
            if explicit_model_path != explicit_checkpoint_path:
                raise ValueError(
                    "Specify only one of model_path or checkpoint_path for this backend; "
                    "the two paths differ."
                )

        resolved_model_path = Path(str(options['model_path'])).expanduser()
        if not resolved_model_path.is_file():
            raise FileNotFoundError(
                f"Explicit model_path for '{self.model}' does not exist or is not a file: "
                f"{resolved_model_path}"
            )
        return resolved_model_path

    def _resolve_model_path(self, cls, name: str) -> Optional[Path]:
        """Resolve checkpoint path per class attrs.

        - If `cls.CHECKPOINT_FILENAME` maps the name → ensure (download or local).
        - Else if `cls.REQUIRES_LOCAL_MODEL_FILE` is True → require local.
        - Else → no path (backend looks up its own default).
        """
        if cls.CHECKPOINT_FILENAME and name in cls.CHECKPOINT_FILENAME:
            filename = cls.CHECKPOINT_FILENAME[name]
            return self._ensure_model_file(filename, name)
        if cls.REQUIRES_LOCAL_MODEL_FILE:
            return self._require_local_model_file(name)
        return None

    def _coerce_uma_inference_for_device(self, inference, device_name: str):
        if inference == 'turbo' and device_name == 'cpu':
            self.log_info(
                [
                    "\n [WARNING] UMA inference='turbo' requires CUDA; "
                    "falling back to 'default' on CPU.\n"
                ]
            )
            return 'default'
        return inference

    def _ensure_model_file(self, filename: str, model_name: str) -> Path:
        """Ensure a HF-hosted checkpoint is on disk; download if missing.

        Production safeguards: a pinned HuggingFace revision (override with
        MAPLE_MODEL_REVISION only when intentionally refreshing model assets),
        an offline switch (MAPLE_OFFLINE), a socket timeout
        (MAPLE_DOWNLOAD_TIMEOUT, default 60s), a process-unique temp file so
        concurrent runs never clobber each other's partial download, and a
        byte-count check against Content-Length before the atomic replace so a
        truncated stream cannot land as the final model file.
        Checksum pinning is intentionally omitted: it needs an upstream
        hash manifest, which this repo does not publish — do not fake one.
        """
        import os

        model_dir = self._model_dir()
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / filename
        if model_path.exists():
            return model_path

        if os.environ.get('MAPLE_OFFLINE', '').strip().lower() in ('1', 'true', 'yes', 'on'):
            message = (
                f"Model file '{filename}' for '{model_name}' is missing and MAPLE_OFFLINE "
                'is set, so auto-download is disabled.\n'
                f'       MAPLE model directory searched: {self._model_dir_description()}'
            )
            self._log_model_error(message)
            raise FileNotFoundError(message)

        url = _model_download_url(filename)
        self.log_info(
            [
                f" [INFO] Model file '{filename}' not found locally.\n",
                f' [INFO] Downloading from: {url}\n',
            ]
        )

        timeout = float(os.environ.get('MAPLE_DOWNLOAD_TIMEOUT', '60'))
        temp_path = model_path.with_suffix(f'.{os.getpid()}.tmp')
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                size = response.headers.get('Content-Length')
                expected = int(size) if size else None
                if expected is not None:
                    self.log_info([f' [INFO] File size: {expected / 1024 / 1024:.1f} MB\n'])
                with open(temp_path, 'wb') as handle:
                    shutil.copyfileobj(response, handle)
            downloaded = temp_path.stat().st_size
            if expected is not None and downloaded != expected:
                temp_path.unlink(missing_ok=True)
                message = (
                    f"Incomplete download for model '{model_name}': received {downloaded} bytes, "
                    f'expected {expected} (Content-Length).'
                )
                self._log_model_error(message)
                raise RuntimeError(message)
            temp_path.replace(model_path)
            self.log_info([f' [INFO] Download complete: {model_path}\n'])
        except urllib.error.HTTPError as exc:
            temp_path.unlink(missing_ok=True)
            self._log_model_error(
                f"Download failed for model '{model_name}' (HTTP {exc.code}): {url}\n"
                f'       MAPLE model directory: {self._model_dir_description()}'
            )
            raise RuntimeError(f"Failed to download model '{model_name}': HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            temp_path.unlink(missing_ok=True)
            reason = getattr(exc, 'reason', exc)
            self._log_model_error(
                f"Network error while downloading model '{model_name}': {reason}\n"
                f'       MAPLE model directory: {self._model_dir_description()}'
            )
            raise RuntimeError(f"Failed to download model '{model_name}': {reason}") from exc

        return model_path

    def _local_model_file(self, filename: str) -> Optional[Path]:
        model_path = self._model_dir() / filename
        return model_path if model_path.exists() else None

    def _require_local_model_file(self, model_name: str, filename: Optional[str] = None) -> Path:
        filename = filename or f'{model_name}.pt'
        model_path = self._model_dir() / filename
        if model_path.exists():
            return model_path

        message = (
            f"Model file '{filename}' for '{model_name}' was not found locally.\n"
            f'       MAPLE model directory searched: {self._model_dir_description()}\n'
            f'       Expected file path: {model_path}\n'
            f'This model is not available from {HF_REPO_ID}; install the backend-specific model '
            'file or pass an explicit model_path when supported.'
        )
        self._log_model_error(message)
        raise FileNotFoundError(message)

    def _build_calculator(self) -> ase.calculators.calculator.Calculator:
        requested_name = self.model
        self._validate_solvent_config()

        if self.implicit == 'smd':
            profile_spec = route2_smd_profile_spec(
                self.solvation_options['profile']
            )
            if profile_spec.execution_route == 'pure-torch-analytic-total-pes':
                from .route2 import PureMACEPolarTorchCalculator

                calculator = PureMACEPolarTorchCalculator(
                    atoms=self.atoms,
                    solvent=self.solvent,
                    device=self.device,
                    model=requested_name,
                    profile_spec=profile_spec,
                )
                torch_v5 = profile_spec.name.endswith('-v5')
                torch_v4 = profile_spec.name.endswith('-v4') or torch_v5
                torch_dtype = 'float32' if torch_v4 else 'float64'
                ddpcm_identity = (
                    'torch-dense-l5/n194/tol=100eps(float32)/eta0.1'
                    if torch_v4
                    else 'torch-dense-l15/n1202/tol1e-12/eta0.1'
                )
                if torch_v5:
                    ddpcm_identity += (
                        '/batched-assembly/guarded-lu-stability-estimate'
                        '/recompute-pair-chunks'
                    )
                cds_identity = (
                    f'torch-smooth-lebedev2702-w0.3-smd-cds-{torch_dtype}'
                    if torch_v5
                    else f'torch-legacy-smd-cds-{torch_dtype}'
                )
                reduction_note = (
                    " [INFO] Upstream precision-preserving reductions may use "
                    "explicit float64 intermediates.\n"
                    if torch_v4
                    else ""
                )
                self.log_info(
                    [
                        " [EXPERIMENTAL] Route 2 pure Torch analytic total-PES workflow.\n",
                        " [INFO] provider=torch\n",
                        f" [INFO] profile={profile_spec.name}\n",
                        f" [INFO] execution_route={profile_spec.execution_route}\n",
                        f" [INFO] scalar_contract_id={profile_spec.scalar_contract_id}\n",
                        f" [INFO] model=macepolm device={calculator.device} "
                        f"dtype={torch_dtype} response=frozen\n",
                        f" [INFO] ddPCM={ddpcm_identity}; "
                        f"CDS={cds_identity}\n",
                        reduction_note,
                        f" [INFO] Hessian policy: analytic torch.{torch_dtype} autograd only; "
                        "no coordinate finite differences or legacy fallback.\n",
                        " [WARNING] Experimental execution is not physical or release "
                        "certification.\n",
                    ]
                )
                return calculator
            if profile_spec.execution_route == 'pure-frozen-total-pes':
                from .route2 import PureMACEPolarDDXCalculator

                calculator = PureMACEPolarDDXCalculator(
                    atoms=self.atoms,
                    solvent=self.solvent,
                    device=self.device,
                    model=requested_name,
                    profile_spec=profile_spec,
                )
                self.log_info(
                    [
                        " [EXPERIMENTAL] Route 2 pure frozen total-PES workflow.\n",
                        f" [INFO] profile={profile_spec.name}\n",
                        f" [INFO] execution_route={profile_spec.execution_route}\n",
                        f" [INFO] scalar_contract_id={profile_spec.scalar_contract_id}\n",
                        f" [INFO] model=macepolm device="
                        f"{getattr(calculator, 'device', self.device)} "
                        "dtype=float64 response=frozen\n",
                        " [INFO] ddPCM=l15/n1202/tol1e-12/eta0.1/nproc1; CDS=PySCF-SMD\n",
                        " [INFO] Hessian policy: Richardson h=0.004 A, "
                        "component/antisymmetry=0.05 eV/A^2, work=0.003 eV/A.\n",
                        " [WARNING] Experimental task access is not physical or "
                        "release certification.\n",
                    ]
                )
                return calculator

        cls = self._discover_calculator_class(requested_name)
        name = self.model
        self._validate_model_options(cls)
        self._validate_against_class(cls)
        options = dict(self.model_options)
        options.setdefault('d4', self.d4)
        # Allow input header to override the auto-resolved model path.
        if options.get('model_path'):
            resolved_model_path = self._resolve_explicit_model_path(cls, options)
        else:
            resolved_model_path = self._resolve_model_path(cls, name)

        # UMA's `size`/`checkpoint_path` resolution is special: when no checkpoint
        # is given and the requested size has a known HF fallback, prefer a
        # locally-cached MAPLE copy if present. Handle the coercion here so that
        # UMACalculator only receives clean kwargs.
        if cls.__name__ == 'UMACalculator':
            from .uma._uma_calculator import UMACalculator, UMA_DEFAULT_SIZE, UMA_FALLBACK_HF_MODELS

            inference = options.get('inference')
            effective_device = UMACalculator._normalize_device(self.device)
            options['inference'] = self._coerce_uma_inference_for_device(inference, effective_device)

            checkpoint_path = options.get('checkpoint_path')
            if checkpoint_path:
                checkpoint_path = Path(str(checkpoint_path)).expanduser()
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(
                        f"Explicit checkpoint_path for '{self.model}' does not exist or is not a file: "
                        f"{checkpoint_path}"
                    )
                checkpoint_path = str(checkpoint_path)
            elif resolved_model_path is not None:
                checkpoint_path = str(resolved_model_path)
            effective_size = str(options.get('size')).lower() if options.get('size') else UMA_DEFAULT_SIZE
            if checkpoint_path is None and effective_size in UMA_FALLBACK_HF_MODELS:
                local_checkpoint = self._local_model_file(f'{effective_size}.pt')
                if local_checkpoint is not None:
                    checkpoint_path = str(local_checkpoint)
            options['checkpoint_path'] = checkpoint_path

        resolved_path_str = str(resolved_model_path) if resolved_model_path is not None else None
        kwargs = cls.build_kwargs_from_options(name, options, resolved_model_path=resolved_path_str)
        if self.implicit == 'smd':
            kwargs.update(
                cls.build_implicit_solvent_kwargs(
                    self.solvation_options,
                )
            )
            kwargs['_implicit_solvent_factory_token'] = (
                _IMPLICIT_SOLVENT_FACTORY_TOKEN
            )

        calculator = cls(
            device=self.device,
            model=name,
            implicit=self.implicit,
            solvent=self.solvent,
            **kwargs,
        )

        if self.implicit == 'smd':
            from .extra_correction.implicit import ImplicitSolvationCorrection

            calculator.solvent_correction = ImplicitSolvationCorrection(
                self.atoms,
                self.charge_options,
                self.solvation_options,
                output=self.output,
            )
            calculator.chargecalc = None

        self._apply_hessian_mode(calculator)
        return calculator

    def _apply_hessian_mode(self, calculator) -> None:
        mode = self.model_options.get('hessian')
        if mode is None:
            return

        supported = type(calculator).SUPPORTED_HESSIAN_MODES
        if mode not in supported:
            supported_text = ', '.join(sorted(supported))
            raise ValueError(
                f"Model '{self.model}' does not support hessian='{mode}'. "
                f'Supported modes: {supported_text}'
            )

        if not hasattr(calculator, 'hessian'):
            raise ValueError(f"Model '{self.model}' does not expose configurable Hessian modes.")

        calculator.hessian = mode

    def set_calculator(self) -> ase.calculators.calculator.Calculator:
        try:
            calculator = self._build_calculator()
            return calculator
        except Exception as exc:
            if not self._model_error_logged:
                self._log_model_error(
                    f"Failed to initialize model '{self.model}'.\n"
                    f'       MAPLE model directory: {self._model_dir_description()}\n'
                    f'       Error: {type(exc).__name__}: {exc}'
                )
            raise

    def log_error(self, error_message: str) -> None:
        self._emit_log(f'ERROR: {error_message.rstrip()}\n')

    def log_info(self, info_message: list) -> None:
        if self._log_sink is not None:
            self._emit_log(''.join(info_message))
            return
        with open(self.output, 'a') as handle:
            for line in info_message:
                handle.write(line)

    def _emit_log(self, text: str) -> None:
        if self._log_sink is not None:
            if self._log_sink_error is not None:
                raise self._log_sink_error
            try:
                self._log_sink(text)
            except BaseException as error:
                self._log_sink_error = error
                raise
            return
        with open(self.output, 'a') as handle:
            handle.write(text)


# Historical misspelling kept as an alias for one release.
SetClaculator = SetCalculator
