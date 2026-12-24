from __future__ import annotations

import importlib
from collections.abc import Iterable
from copy import deepcopy
import hashlib
import inspect
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import ase
from ase import Atoms

from .calculator_base import (
    atoms_has_pbc,
    calculator_execution,
    get_registered_calculator,
    import_calculator_plugin,
    load_calculator_plugins_from_env,
    normalize_none_option,
    parse_bool_option,
)


HF_REPO_ID = 'Wayne7815/MAPLE_models'
HF_MODEL_REVISION = 'd5d8eb902246fb3f0e3b24e0d4bbcdc12f12e816'
_COMMON_MODEL_OPTION_KEYS = {'module', 'model_path', 'hessian'}
_ANI2X_QUALIFIED_CHECKPOINT_SHA256 = (
    'c8c41e89d5ccbe7b5c9f46ce4a262b913ad0c428a3a3742cc6e83ac10d4d43aa'
)
_QUALIFICATION_GATE_COUNTS = {
    'sealed_oracle_1052_energy': (1052, 1052),
    'portable_oracle_48_energy_force': (48, 48),
    'analytic_hessian_16_fd': (16, 16),
    'direct_hvp_144': (144, 144),
    'no_openmm_candidate_runtime': (1, 1),
    'candidate_exact_cell_public_composition': (2, 2),
    'source_unchanged': (1, 1),
    'aimnet2025_native_gas_identity': (24, 24),
    'aimnet2025_composed_hessian': (48, 48),
    'aimnet2025_direct_hvp': (144, 144),
    'aimnet2025_cutoff_guard': (8, 8),
}
_QUALIFICATION_RECEIPT_FILENAME = 'independent_obc2_analytic_qualification.json'


def _is_sha256(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in '0123456789abcdef' for character in value)
    )


def _canonical_receipt_payload(receipt: dict) -> bytes:
    payload = dict(receipt)
    payload.pop('content_sha256', None)
    return json.dumps(
        payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False
    ).encode('utf-8')


def _qualification_digest(value: object) -> str:
    from .extra_correction.implicit.common import canonical_json_bytes

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _installed_runtime_source_inventory() -> dict[str, str]:
    """Hash the installed runtime inventory exactly once per admission attempt."""
    package_root = Path(__file__).resolve().parents[2]
    inventory_root = package_root.parent
    excluded = {
        'maple/function/calculator/_independent_obc2_qualified_cell.py',
        'maple/function/calculator/data/' + _QUALIFICATION_RECEIPT_FILENAME,
    }
    paths = list(package_root.rglob('*.py'))
    implicit_runtime = (
        package_root / 'function/calculator/extra_correction/implicit'
    )
    paths.extend(
        implicit_runtime / name
        for name in ('_obc2_cuda.cu', '_obc2_pair.h')
    )
    implicit_data = package_root / 'function/calculator/extra_correction/implicit/data'
    paths.extend(
        implicit_data / name
        for name in ('obc2_profile_manifest.json', 'OPENMM_CUSTOMGBFORCES_LICENSE.txt')
    )
    result = {}
    for path in sorted(set(paths)):
        if not path.is_file():
            raise FileNotFoundError(f'installed runtime source is missing: {path}')
        relative = path.relative_to(inventory_root).as_posix()
        if relative in excluded:
            continue
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _same_json(actual, expected) -> bool:
    """Compare sealed JSON identities without accepting bool-as-int or NaN."""
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False, allow_nan=False)
    return encode(actual) == encode(expected)


def _validate_aimnet2025_runtime_profile(identity, device_type) -> None:
    """Check portable pins only; never import an optional native dependency.

    The full configuration/state is also compared to the actual adapter getter
    at admission. These shape/pin checks cannot replace validated raw evidence.
    """
    from .aimnet._aimnet2025_identity import (
        CHECKPOINT_SHA256, MODEL_METADATA, PACKAGES, PROFILE_ID, REGISTRY_KEY,
        SOURCE_SHA256,
    )

    if not isinstance(identity, dict):
        raise ValueError('AIMNet2025 runtime profile is missing')
    pinned = {
        'model': 'aimnet2025', 'registry_key': REGISTRY_KEY, 'profile_id': PROFILE_ID,
        'checkpoint_sha256': CHECKPOINT_SHA256, 'effective_nn_dtype': 'float32',
        'effective_ad_class': 'N32', 'atomic_shift_dtype': 'float64',
        'energy_accumulation_dtype': 'float64', 'd4': False, 'source_energy_unit': 'eV',
        'external_runtime': {'packages': PACKAGES, 'source_sha256': SOURCE_SHA256},
    }
    if any(not _same_json(identity.get(key), value) for key, value in pinned.items()):
        raise ValueError('AIMNet2025 pinned runtime/precision/source identity mismatch')
    device = identity.get('device')
    if device_type == 'cpu':
        valid_device = device == 'cpu'
    else:
        suffix = device[5:] if isinstance(device, str) and device.startswith('cuda:') else ''
        valid_device = bool(suffix) and suffix.isascii() and suffix.isdigit() and str(int(suffix)) == suffix
    if not valid_device or not _is_sha256(identity.get('state_sha256')):
        raise ValueError('AIMNet2025 actual device/state fingerprint mismatch')
    config = identity.get('native_configuration')
    if not isinstance(config, dict):
        raise ValueError('AIMNet2025 complete potential configuration is missing')
    fixed = {
        'engine': 'official aimnet public scalar; forces=False,hessian=False; requires_grad leaf',
        'device': device, 'train': False, 'compiled': False, 'lr': True,
        'cutoff': 5.0, 'cutoff_lr': 'inf', 'coulomb_cutoff': 'inf',
        'coulomb_method': 'simple', 'd3_cutoff': 15.0,
        'd3': dict(MODEL_METADATA['d3_params'], smoothing_on=12.0,
                   smoothing_off=15.0, key_out='energy'),
    }
    if any(not _same_json(config.get(key), value) for key, value in fixed.items()):
        raise ValueError('AIMNet2025 complete potential configuration mismatch')
    metadata = config.get('metadata')
    if (not isinstance(metadata, dict)
            or any(not _same_json(metadata.get(k), v) for k, v in MODEL_METADATA.items())):
        raise ValueError('AIMNet2025 native metadata pins mismatch')
    for key in ('input_dtypes', 'model_flags', 'neighbor_cutoffs'):
        if not isinstance(config.get(key), dict) or not config[key]:
            raise ValueError(f'AIMNet2025 native {key} fingerprint missing')
    if (config['input_dtypes'].get('coord') != 'torch.float32'
            or not isinstance(config.get('model_input_dtypes'), list)
            or not config['model_input_dtypes']
            or config['model_input_dtypes'][0] != 'torch.float32'
            or type(config.get('nb_threshold')) is not int or config['nb_threshold'] <= 0):
        raise ValueError('AIMNet2025 native input/neighbor configuration mismatch')
    for term in ('coulomb', 'embedded_sr'):
        values = config.get(term)
        expected = {'rc': MODEL_METADATA['coulomb_sr_rc'], 'envelope': 'exp',
                    'key_in': 'charges', 'key_out': 'energy'}
        if (not isinstance(values, dict)
                or any(not _same_json(values.get(k), v) for k, v in expected.items())
                or type(values.get('factor')) is not float
                or not _same_json(values['factor'], config.get('coulomb', {}).get('factor'))):
            raise ValueError(f'AIMNet2025 {term} identity mismatch')
    if config['coulomb'].get('method') != 'simple' or config['coulomb'].get('subtract_sr') is not False:
        raise ValueError('AIMNet2025 requires full native simple Coulomb')


def _qualified_independent_obc2_cells(aimnet2025_runtime_profiles) -> list[dict]:
    """The sole six-cell schema, shared by runtime admission and the sealer.

    AIM profiles must come from the strictly validated raw candidate artifact,
    never synthesized from labels or package versions by a production caller.
    """
    from .extra_correction.implicit.obc2_profile import (
        OBC2_CANONICAL_PAYLOAD_SHA256, OBC2_FORMULA_MANIFEST_ID,
        OPENMM_CUSTOMGBFORCES_SHA256,
    )

    if (not isinstance(aimnet2025_runtime_profiles, dict)
            or set(aimnet2025_runtime_profiles) != {'cpu', 'cuda'}):
        raise ValueError('AIMNet2025 requires exact CPU/CUDA runtime profiles')
    gases = [{'model': 'ani2x', 'checkpoint_sha256': _ANI2X_QUALIFIED_CHECKPOINT_SHA256,
              'device': 'cpu', 'dtype': 'float64', 'd4': False}]
    for device in ('cpu', 'cuda'):
        identity = aimnet2025_runtime_profiles[device]
        _validate_aimnet2025_runtime_profile(identity, device)
        gases.append({'model': 'aimnet2025', 'checkpoint_sha256': identity['checkpoint_sha256'],
                      'device': identity['device'], 'dtype': 'float32', 'd4': False,
                      'runtime_profile': identity})
    return deepcopy([
        {'gas': gas, 'solvent': {
            'provider': 'torch', 'runtime_provider': 'torch-obc2', 'model': 'obc2',
            'profile': 'obc2-mbondi2', 'nonpolar': nonpolar,
            'formula_manifest_id': OBC2_FORMULA_MANIFEST_ID,
            'formula_source_sha256': OPENMM_CUSTOMGBFORCES_SHA256,
            'canonical_payload_sha256': OBC2_CANONICAL_PAYLOAD_SHA256,
            'parameter_profile': 'obc2-zero-salt-v1',
            'dtype': 'torch.float32' if gas['model'] == 'aimnet2025' else 'torch.float64',
        }} for gas in gases for nonpolar in ('ace', 'none')
    ])


def _admit_independent_obc2_analytic_cell(
    calculator, correction, *, model, device, d4
) -> None:
    """Admit only exact sealed ANI2x/F64 or official AIMNet2025/N32 cells."""
    calculator.analytic_implicit_derivatives_admitted = False
    correction._set_analytic_task_derivatives_admitted(False)
    try:
        from ._independent_obc2_qualified_cell import (
            QUALIFICATION_RECEIPT_FILENAME, QUALIFICATION_RECEIPT_SHA256,
        )

        requested_model = str(model).lower()
        is_aim = requested_model in {'aimnet2025', 'aimnet2-2025', 'aimnet2_2025'}
        if is_aim:
            from .aimnet._aimnet2025_calculator import AIMNet2025Calculator
            expected_class = AIMNet2025Calculator
        else:
            from .ani._ani_calculator import ANICalculator
            expected_class = ANICalculator
        if type(calculator) is not expected_class:
            raise ValueError(f'gas calculator implementation is not the exact shipped {expected_class.__name__}')
        if QUALIFICATION_RECEIPT_FILENAME != _QUALIFICATION_RECEIPT_FILENAME:
            raise ValueError('qualification receipt filename changed')
        if not _is_sha256(QUALIFICATION_RECEIPT_SHA256):
            raise ValueError('qualification receipt pointer is unsealed')
        receipt_path = Path(__file__).with_name('data') / _QUALIFICATION_RECEIPT_FILENAME
        receipt_bytes = receipt_path.read_bytes()
        if hashlib.sha256(receipt_bytes).hexdigest() != QUALIFICATION_RECEIPT_SHA256:
            raise ValueError('qualification receipt SHA256 mismatch')
        receipt = json.loads(receipt_bytes)
        if not isinstance(receipt, dict):
            raise ValueError('qualification receipt must be a JSON object')
        if (
            type(receipt.get('schema_version')) is not int
            or receipt['schema_version'] != 3
            or receipt.get('artifact_type') != 'maple-independent-obc2-analytic-certificate'
            or receipt.get('status') != 'qualified'
        ):
            raise ValueError('qualification receipt identity/status mismatch')
        content_sha = hashlib.sha256(_canonical_receipt_payload(receipt)).hexdigest()
        if receipt.get('content_sha256') != content_sha:
            raise ValueError('qualification receipt content seal mismatch')
        installed = _installed_runtime_source_inventory()
        if (not installed or type(receipt.get('installed_runtime_source_count')) is not int
                or receipt['installed_runtime_source_count'] != len(installed)
                or receipt.get('installed_runtime_source_aggregate_sha256') != _qualification_digest(installed)):
            raise ValueError('installed runtime source inventory mismatch')
        count = receipt.get('qualification_source_count')
        commit = receipt.get('candidate_git_sha')
        if (type(count) is not int or count < len(installed)
                or not isinstance(commit, str) or len(commit) != 40
                or any(c not in '0123456789abcdef' for c in commit)
                or not all(_is_sha256(receipt.get(k)) for k in (
                    'qualification_source_aggregate_sha256', 'full_report_sha256', 'full_report_content_sha256'))):
            raise ValueError('qualification report binding is malformed')
        gates = receipt.get('qualification_gates')
        if not isinstance(gates, dict) or set(gates) != set(_QUALIFICATION_GATE_COUNTS):
            raise ValueError('qualification gate set mismatch')
        for name, (expected, passed) in _QUALIFICATION_GATE_COUNTS.items():
            gate = gates[name]
            if (not isinstance(gate, dict)
                    or type(gate.get('expected_count')) is not int
                    or type(gate.get('passed_count')) is not int
                    or gate['expected_count'] != expected or gate['passed_count'] != passed
                    or gate.get('passed') is not True):
                raise ValueError(f'qualification gate {name!r} count/verdict mismatch')
        if gates['analytic_hessian_16_fd'].get('steps_angstrom') != [0.001, 0.0005, 0.00025]:
            raise ValueError('analytic Hessian step ladder mismatch')
        if gates['direct_hvp_144'].get('dense_hessian_forbidden') is not True:
            raise ValueError('direct HVP gate did not forbid dense Hessian construction')
        if gates['candidate_exact_cell_public_composition'].get('nonpolar') != ['ace', 'none']:
            raise ValueError('candidate exact-cell nonpolar set mismatch')
        expected_cells = _qualified_independent_obc2_cells(receipt.get('aimnet2025_runtime_profiles'))
        if (type(receipt.get('qualified_cell_count')) is not int
                or receipt['qualified_cell_count'] != len(expected_cells)
                or receipt.get('qualified_cells_sha256') != _qualification_digest(expected_cells)):
            raise ValueError('qualified analytic cells do not match the exact six-cell contract')
        provider = getattr(correction, 'underlying_provider', None)
        provenance = getattr(provider, 'provenance', None)
        if callable(provenance):
            provenance = provenance()
        if not isinstance(provenance, dict):
            raise ValueError('live solvent analytic cell identity is missing')
        live_solvent = {key: provenance.get(key) for key in (
            'runtime_provider', 'model', 'profile', 'nonpolar', 'formula_manifest_id',
            'formula_source_sha256', 'canonical_payload_sha256',
            'dtype',
        )}
        live_solvent.update(provider='torch', parameter_profile=provenance.get('equation_profile'))
        if is_aim:
            identity = getattr(calculator, 'analytic_cell_identity', None)
            runtime_profile = getattr(calculator, 'runtime_profile_identity', None)
            if not isinstance(identity, dict) or not _same_json(identity, runtime_profile):
                raise ValueError('live AIMNet2025 runtime profile getters disagree')
            actual_device = identity.get('device')
            if (str(calculator.device) != actual_device
                    or str(calculator.dtype) != 'torch.float32' or calculator.d4 is not False
                    or (str(device).lower() != actual_device and not (
                        str(device).lower() == 'cuda' and isinstance(actual_device, str)
                        and actual_device.startswith('cuda:')))):
                raise ValueError('live AIMNet2025 actual device/dtype/D4 mismatch')
            live_gas = {'model': 'aimnet2025', 'checkpoint_sha256': identity.get('checkpoint_sha256'),
                        'device': actual_device, 'dtype': 'float32', 'd4': d4,
                        'runtime_profile': identity}
        else:
            precision = getattr(calculator, 'inference_precision_provenance', None)
            if not isinstance(precision, dict):
                raise ValueError('live ANI precision identity is missing')
            live_gas = {'model': requested_model,
                        'checkpoint_sha256': precision.get('original_checkpoint_sha256'),
                        'device': str(device).split(':', 1)[0].lower(),
                        'dtype': precision.get('effective_dtype'), 'd4': d4}
        if not any(_same_json({'gas': live_gas, 'solvent': live_solvent}, cell)
                   for cell in expected_cells):
            raise ValueError('live gas/solvent analytic cell identity mismatch')
    except Exception as exc:
        raise RuntimeError(f'ANALYTIC_CELL_UNQUALIFIED: {exc}') from exc
    # Manifest update precedes both admitted flags; failure leaves both false.
    correction._set_analytic_task_derivatives_admitted(True)
    calculator.analytic_implicit_derivatives_admitted = True


UMA_OBC2_ANALYTIC_QUALIFICATION = 'capability-checked-unsealed'


def _admit_uma_obc2_analytic_composition(calculator, correction) -> None:
    """Admit UMA + independent Torch OBC-II analytic Hessians by capability.

    This is not the sealed ANI2x/AIMNet2025 exact-cell qualification and does
    not extend it. It checks that both additive terms can be differentiated
    twice: a conservative molecular UMA energy with default or fast inference, and the
    single-solute Torch OBC-II analytic derivative backend. Every composed
    Hessian records ``qualification=capability-checked-unsealed``.
    """
    calculator.analytic_implicit_derivatives_admitted = False
    correction._set_analytic_task_derivatives_admitted(False)
    try:
        from .uma._uma_calculator import UMACalculator

        if type(calculator) is not UMACalculator:
            raise ValueError('gas calculator implementation is not the shipped UMACalculator')
        calculator.require_analytic_gas_hessian()
        backend = correction._analytic_derivative_backend()
        if not callable(getattr(backend, 'hessian', None)):
            raise ValueError('solvent derivative backend has no analytic Hessian')
    except Exception as exc:
        raise RuntimeError(f'ANALYTIC_COMPOSITION_UNAVAILABLE: {exc}') from exc
    correction._set_analytic_task_derivatives_admitted(True)
    calculator.analytic_implicit_derivatives_admitted = True
    calculator.analytic_composition_qualification = UMA_OBC2_ANALYTIC_QUALIFICATION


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
    'aimnet2025': 'maple.function.calculator.aimnet._aimnet2025_calculator',
    'aimnet2-2025': 'maple.function.calculator.aimnet._aimnet2025_calculator',
    'aimnet2_2025': 'maple.function.calculator.aimnet._aimnet2025_calculator',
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
        charge_options: Optional[dict[str, Any]] = None,
        task_context: Optional[dict] = None,
    ) -> None:
        self.output = output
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
        self.charge_options: dict[str, Any] = dict(charge_options)
        self.task_context = dict(task_context or {})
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
        self.implicit = normalize_none_option(self.implicit)
        self.solvent = normalize_none_option(self.solvent)
        if self.implicit == 'none':
            return

        if self.implicit == 'gbsa':
            raise ValueError(
                "Legacy method=gbsa is not a production implicit model. Use method=gb or method=pb "
                "with explicit #charge(...), model, nonpolar, and profile selections."
            )
        if self.implicit not in {'gb', 'pb'}:
            raise ValueError(
                f"Unsupported implicit solvation method: {self.implicit!r}; choose gb or pb."
            )
        if self.solvent != 'water':
            raise ValueError("The first implicit-solvation release supports water only.")
        if self.solvation_options.get('experimental') is not True:
            raise ValueError(
                "Implicit-solvation providers have not passed MAPLE's public scientific benchmark gate; "
                "set experimental=true explicitly."
            )
        configured_method = str(self.solvation_options.get('method', '')).lower()
        if configured_method != self.implicit:
            raise ValueError(
                "Implicit-solvent selector mismatch: "
                f"implicit={self.implicit!r}, solv.method={configured_method!r}."
            )
        hessian_mode = self.model_options.get('hessian')
        if hessian_mode == 'analytic':
            method = str(self.solvation_options.get('method', '')).lower()
            from .extra_correction.implicit.selector import resolve_implicit_provider

            provider = resolve_implicit_provider(self.solvation_options)
            if self.model in {'aimnet2025', 'aimnet2-2025', 'aimnet2_2025'} and provider != 'torch':
                raise ValueError(
                    "AIMNet2025 analytic composition requires independent Torch OBC-II; "
                    "it does not inherit legacy OpenMM qualification."
                )
            model = str(self.solvation_options.get('model', 'obc2')).lower()
            nonpolar = str(self.solvation_options.get('nonpolar', 'ace')).lower()
            platform = str(self.solvation_options.get('platform', 'auto')).lower()
            inner = self.solvation_options.get('inner')
            if not (
                method == 'gb'
                and provider in {'torch', 'openmm'}
                and model == 'obc2'
                and nonpolar in {'ace', 'none'}
                and (provider == 'torch' or platform == 'reference')
                and inner is None
            ):
                raise ValueError(
                    "Implicit-solvent analytic derivatives support only the "
                    "single-solute independent Torch OBC-II profile, or explicit "
                    "OpenMM OBC-II with platform=Reference, with nonpolar=ace or "
                    "nonpolar=none. Use "
                    "hessian='numerical' for other force-capable profiles."
                )
        elif hessian_mode not in {None, 'numerical'}:
            raise ValueError(
                "Implicit PB/GB Hessian mode must be 'numerical' or an admitted "
                "'analytic' OBC-II derivative profile."
            )

        if self.atoms is not None and atoms_has_pbc(self.atoms):
            raise ValueError(
                "Implicit solvation is non-periodic only; "
                "remove #pbc or use a periodic solvent backend."
            )
        if self.atoms is None:
            raise ValueError("Implicit solvation requires one molecule.")
        if not self.charge_options:
            raise ValueError("Implicit PB/GB requires an explicit #charge(...) configuration.")
        if 'mol2' not in self.atoms.info:
            from maple.function.read.charge_options import normalize_charge_options

            charge = normalize_charge_options(self.charge_options)
            if charge['source'] == 'native':
                raise ValueError("#charge(source=native) requires a GAFF-typed MOL2 input.")
            if charge['source'] != 'maple':
                raise ValueError(
                    "#charge(source=mol2) requires a MOL2 molecule with explicit topology and charges; "
                    "use source=maple for AmberTools Cartesian preparation."
                )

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
        if self.implicit in {'gb', 'pb'} and not getattr(
            cls, 'SUPPORTS_IMPLICIT_SOLVATION', False
        ):
            raise NotImplementedError(
                f"Registered model '{self.model}' does not declare Route 1 "
                "composition support. Inherit CalcABC or explicitly set "
                "SUPPORTS_IMPLICIT_SOLVATION=True and implement the shared "
                "additive solvent energy/force contract."
            )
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
            if mode == 'analytic' and self.implicit in {'gb', 'pb'}:
                admitted_models = tuple(
                    getattr(cls, 'ANALYTIC_IMPLICIT_HESSIAN_MODELS', ())
                )
                if self.model not in admitted_models:
                    raise ValueError(
                        f"Model '{self.model}' has not passed the analytic "
                        "implicit-solvent Hessian/HVP workflow gate. Use "
                        "hessian='numerical' until that backend/device/dtype "
                        "cell is independently qualified."
                    )
                # Match the option precedence and parser used to build ANI.
                effective_d4 = parse_bool_option(
                    self.model_options.get('d4', self.d4), name='d4'
                )
                allowed_devices = tuple(
                    getattr(cls, 'ANALYTIC_IMPLICIT_HESSIAN_DEVICES', ('cpu',))
                )
                if str(self.device).split(':', 1)[0].lower() not in allowed_devices or effective_d4:
                    devices = 'CPU' if allowed_devices == ('cpu',) else '/'.join(allowed_devices)
                    raise ValueError(
                        "The qualified analytic implicit-solvent cell requires "
                        f"{devices} and D4 disabled. Other device/D4 combinations "
                        "need independent Hessian/HVP workflow qualification."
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

    def _validate_calculator_element_domain(self, calculator) -> None:
        """Reject input elements outside a checkpoint's declared atomic-number table."""
        if self.atoms is None:
            return
        declared = getattr(calculator, 'atomic_numbers', None)
        if declared is None:
            return
        supported = sorted({int(value) for value in declared})
        if not supported:
            raise ValueError(
                f"Model '{self.model}' exposes an empty atomic-number domain."
            )
        observed = sorted({int(value) for value in self.atoms.get_atomic_numbers()})
        unsupported = sorted(set(observed).difference(supported))
        if unsupported:
            raise ValueError(
                f"Model '{self.model}' does not support atomic number(s) "
                f"{unsupported}; checkpoint domain is {supported}."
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
        if inference in {'turbo', 'compile'} and device_name == 'cpu':
            self.log_info(
                [
                    f"\n [WARNING] UMA inference='{inference}' requires CUDA; "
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

        cls = self._discover_calculator_class(requested_name)
        self._resolve_uma_implicit_hessian_default(cls)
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

        calculator = cls(
            device=self.device,
            model=name,
            implicit=self.implicit,
            solvent=self.solvent,
            **kwargs,
        )
        calculator.requested_device = str(self.device)
        self._validate_execution_placement(calculator)
        self._validate_calculator_element_domain(calculator)

        if self.implicit in {'gb', 'pb'}:
            # Precision is an explicit shared-provider option. Only the new
            # backend declares a preferred FP32 line; existing models retain
            # their established provider defaults unless explicitly selected.
            preferred = getattr(cls, 'IMPLICIT_SOLVENT_DTYPE', None)
            if preferred is not None:
                from .extra_correction.implicit.selector import resolve_implicit_provider
                if resolve_implicit_provider(self.solvation_options) == 'torch':
                    requested = self.solvation_options.get('dtype', preferred)
                    if requested != preferred:
                        raise ValueError(
                            f"Model '{self.model}' requires independent OBC-II dtype={preferred}; "
                            f"requested {requested!r}."
                        )
                    self.solvation_options.setdefault('dtype', preferred)
            if self.model_options.get('hessian') == 'analytic':
                prepare_analytic = getattr(
                    calculator, 'prepare_analytic_derivatives', None
                )
                if not callable(prepare_analytic):
                    raise NotImplementedError(
                        f"Model '{self.model}' does not expose analytic derivative "
                        "precision preparation for implicit-solvent composition."
                    )
                prepare_analytic()
            from .extra_correction.implicit import ImplicitSolvationCorrection

            calculator.solvent_correction = ImplicitSolvationCorrection(
                self.atoms,
                self.charge_options,
                self.solvation_options,
                output=self.output,
                model_device=self.device,
                task_context=self.task_context,
            )
            if self.model_options.get('hessian') == 'analytic':
                correction = calculator.solvent_correction
                legacy_openmm_admitted = bool(
                    correction.analytic_task_derivatives_admitted
                )
                calculator.analytic_implicit_derivatives_admitted = False
                correction._set_analytic_task_derivatives_admitted(False)
                provider = str(
                    correction.solvation_options.get('provider', '')
                ).lower()
                if cls.__name__ == 'UMACalculator':
                    if provider != 'torch':
                        raise ValueError(
                            "UMA analytic implicit-solvent derivatives are admitted only "
                            "with independent Torch OBC-II; use hessian='numerical' for "
                            f"provider={provider!r}."
                        )
                    _admit_uma_obc2_analytic_composition(calculator, correction)
                    self.log_info([
                        " [HESSIAN] UMA + independent Torch OBC-II analytic Hessian: "
                        "gas autograd + solvent autograd of the same additive energy. "
                        "Capability-checked only; NOT covered by the sealed "
                        "ANI2x/AIMNet2025 qualification receipt.\n"
                    ])
                elif provider == 'torch':
                    effective_d4 = parse_bool_option(
                        self.model_options.get('d4', self.d4), name='d4'
                    )
                    _admit_independent_obc2_analytic_cell(
                        calculator,
                        correction,
                        model=self.model,
                        device=self.device,
                        d4=effective_d4,
                    )
                elif provider == 'openmm' and legacy_openmm_admitted:
                    correction._set_analytic_task_derivatives_admitted(True)
                    calculator.analytic_implicit_derivatives_admitted = True
            calculator.chargecalc = None

        self._apply_hessian_mode(calculator)
        execution = calculator_execution(calculator)
        calculator.execution_provenance = execution
        model_device = execution['model']['reported_device']
        solvent_execution = execution['solvent']
        parameter_device = execution['model']['first_parameter_device']
        placement = f"MLIP requested={self.device}, reported={model_device}, first_parameter={parameter_device}"
        if solvent_execution is not None:
            placement += f"; solvent={solvent_execution['provider']}/{solvent_execution['platform']}"
        self.log_info([f" [EXECUTION] {placement}\n"])
        if solvent_execution and solvent_execution.get('selection', {}).get('gpu_requested_but_unavailable'):
            self.log_info([
                " [WARNING] The MLIP accelerator is not available to OpenMM in this environment; "
                "platform=auto selected CPU for the solvent. This is a heterogeneous job, not all-GPU. "
                "Use an explicit solvent platform to require that backend.\n"
            ])
        return calculator

    def _validate_execution_placement(self, calculator) -> None:
        """Reject a known device substitution, without requiring Torch plugins.

        Unknown native/offloaded metadata is not fabricated. Multiple parameter
        devices are allowed when the requested device is among them. The full
        parameter scan happens only at construction, not on every force call.
        """
        def canonical(device):
            value = str(device).lower()
            return value + ':0' if value in {'cuda', 'xpu'} else value

        requested = canonical(self.device)
        reported = getattr(calculator, 'device', None)
        if reported is not None and canonical(reported) != requested:
            raise ValueError(f"MLIP device mismatch: requested {self.device}, backend reports {reported}; CPU/device substitution is not allowed.")
        model = getattr(calculator, 'model', None)
        parameters = getattr(model, 'parameters', None)
        if callable(parameters):
            candidates = parameters()
            if not isinstance(candidates, Iterable):
                return
            observed = {canonical(getattr(parameter, 'device')) for parameter in candidates
                        if getattr(parameter, 'device', None) is not None}
            if observed and requested not in observed:
                raise ValueError(f"MLIP device mismatch: requested {self.device}, parameter devices are {sorted(observed)}.")

    def _resolve_uma_implicit_hessian_default(self, cls) -> None:
        """Make UMA's analytic default explicit when a solvent is attached.

        Without solvent, UMA already defaults to its analytic gas Hessian. With
        a Route 1 solvent and no hessian= option, the default becomes analytic
        only for the profile whose composition can be admitted (single-solute
        independent Torch OBC-II with ACE/none, default or fast inference, D4 off);
        every other solvent profile uses the complete-force numerical Hessian.
        An explicit hessian= option is never changed.
        """
        if (
            cls.__name__ != 'UMACalculator'
            or self.implicit not in {'gb', 'pb'}
            or self.model_options.get('hessian') is not None
        ):
            return
        from .extra_correction.implicit.selector import resolve_implicit_provider

        options = self.solvation_options
        analytic = (
            str(options.get('method', '')).lower() == 'gb'
            and resolve_implicit_provider(options) == 'torch'
            and str(options.get('model', 'obc2')).lower() == 'obc2'
            and str(options.get('nonpolar', 'ace')).lower() in {'ace', 'none'}
            and options.get('inner') is None
            and str(self.model_options.get('inference') or 'default').lower() in {'default', 'fast'}
            and str(self.model_options.get('task') or 'omol').lower() == 'omol'
            and not parse_bool_option(self.model_options.get('d4', self.d4), name='d4')
        )
        self.model_options['hessian'] = 'analytic' if analytic else 'numerical'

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
        with open(self.output, 'a') as handle:
            handle.write(f'ERROR: {error_message.rstrip()}\n')

    def log_info(self, info_message: list) -> None:
        with open(self.output, 'a') as handle:
            for line in info_message:
                handle.write(line)


# Historical misspelling kept as an alias for one release.
SetClaculator = SetCalculator
