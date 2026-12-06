# -*- coding: utf-8 -*-
"""Adapter for the vendored PyTorch Direct MaxFlux backend."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch

from maple.function.calculator._batch import energy_forces_images

TORCH_DTYPE = torch.float64
TORCH_DTYPE_LABEL = "float64"
_UPSTREAM_PACKAGE = "_maple_vendored_dmf_torch"


def _load_upstream_torch_package():
    mod = sys.modules.get(_UPSTREAM_PACKAGE)
    if mod is not None:
        return mod
    pkg = Path(__file__).with_name("dmf") / "dmf_git" / "src" / "dmf" / "torch"
    init_f = pkg / "__init__.py"
    if not init_f.is_file():
        raise ImportError(f"Vendored DMF torch backend not found at {init_f}.")
    spec = importlib.util.spec_from_file_location(_UPSTREAM_PACKAGE, init_f, submodule_search_locations=[str(pkg)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load vendored DMF torch backend from {init_f}.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_UPSTREAM_PACKAGE] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(_UPSTREAM_PACKAGE, None)
        raise
    return mod


_UPSTREAM = _load_upstream_torch_package()


def _coerce_torch_device(value):
    if value is None or isinstance(value, torch.device):
        return value
    try:
        return torch.device(value)
    except (TypeError, ValueError):
        return None


def resolve_torch_device_from_calc(calc):
    dev = _coerce_torch_device(getattr(calc, "device", None))
    if dev is not None:
        return dev
    for owner in (getattr(calc, "mixer", None), calc):
        if owner is None:
            continue
        for attr in ("calcs", "calculators"):
            for child in getattr(owner, attr, None) or ():
                dev = _coerce_torch_device(getattr(child, "device", None))
                if dev is not None:
                    return dev
    return torch.device("cpu")


class TorchDirectMaxFlux(_UPSTREAM.DirectMaxFlux):
    def __init__(self, *args, energy_force_scale=1.0, **kwargs):
        self.energy_force_scale = float(energy_force_scale)
        self.batch_size = None
        kwargs["dtype"] = TORCH_DTYPE
        super().__init__(*args, **kwargs)

    def _get_forces_by_img_idxs(self, idxs, energies, forces):
        E, F = energy_forces_images([self.images[i] for i in idxs], self.batch_size, force_consistent=False)
        for slot, i in enumerate(idxs):
            energies[i], forces[i] = E[slot] * self.energy_force_scale, F[slot] * self.energy_force_scale


def interpolate_fbenm_torch(ref_images, *args, dmf_options=None, device=None, **kwargs):
    opts = dict(dmf_options or {})
    opts.pop("energy_force_scale", None)
    opts["dtype"] = TORCH_DTYPE
    return _UPSTREAM.interpolate_fbenm(ref_images, *args, dmf_options=opts, device=device, **kwargs)
