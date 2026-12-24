"""Own the official FP64 molecular model's dtype-sensitive tensor factories.

graph-longrange 0.4.0 constructs its final l=1 projection workspace from
the process default, not the input dtype. MACE 0.3.16 likewise uses the
default in AtomicData. Keep both upstream algorithms intact and change only
the floating factories inside those two pinned calls on the current thread.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

from maple.solvation.coupling.operator import file_sha256_stat_cached

from .polar_realspace_precision import _Stencil


POLICY_ID = "mace-polar-local-fp64-factories-v1"
# A different implementation must qualify its own allocation inventory.
_UPSTREAM = {
    "graph_longrange.gto_utils": "e68e294d87694a06899ba9273d309f676502d84ebd9b6f1a36671d138fe41cbd",
    "graph_longrange.realspace_electrostatics": "2cf7e098f4960490e6e9a5868ca1ea01ca23beb56ff8ce2cd0a5fe8615aec268",
    "graph_longrange.utils": "1f8a9b63140b6131ec89f5f9ae9674dccb66d405fb6d326389142149390f4c34",
    "mace.calculators.mace": "97b17cef8d5880071068d1a05a97f1d432ffc57db00d23ba86c2c3049114a8ad",
    "mace.data.atomic_data": "370a478ad86ae44f99a17c3d87a65eaebfae10aca25d43b7fddf57d929c0b49f",
    "mace.data.neighborhood": "310af63c0c5b8f5f22dd931107dee6eab8b2ef79fbd3eb27c901d45d01dfb1b4",
    "mace.data.utils": "8c15757dabd5a80e68234ace46bab3056a366b79b2a7f2491bfa9464b8ac4f14",
    "mace.tools.scatter": "3a7e9ab1bf0da0ee7558e8a7833a4c27d03c76c324609d81195af622ab60fdb4",
    "mace.tools.torch_geometric.batch": "9b46e1f48b9d6d89d6c60a4f2a30625ab628f7f370038a300d83f5708a9c5b8f",
    "mace.tools.torch_geometric.data": "3aa772752b59fdcde668a50a5a563d8424aad358e6f15b9fbfff6055fe7c6d21",
    "mace.tools.torch_tools": "3f4317f5ba6721f9092c4d7975d90364ad9789452c157ce863f310d69f6c4fa6",
    "mace.tools.utils": "50d20a3a1fc45ff421fa945781e16243763473b79b413232f9721a75a63a3b0a",
}


class _FeatureWorkspace(TorchFunctionMode):
    """One default-typed output, two already-double scatter workspaces."""

    def __init__(self):
        super().__init__()
        self.promoted = self.double = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.zeros:
            if kwargs.get("dtype") is torch.float32:
                kwargs = {**kwargs, "dtype": torch.float64}
                self.promoted += 1
            elif kwargs.get("dtype") is torch.float64:
                self.double += 1
            else:
                raise RuntimeError("Unexpected FP64 feature workspace dtype.")
        return func(*args, **kwargs)


class _GraphFactories(TorchFunctionMode):
    """Keep floating graph data in FP64 from construction, including one-hot zeros."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.tensor, torch.as_tensor, torch.zeros):
            dtype = kwargs.get("dtype")
            if dtype is torch.float32 or (func is torch.zeros and dtype is None):
                kwargs = {**kwargs, "dtype": torch.float64}
        return func(*args, **kwargs)


def _needs_fp64_factories(*operands):
    default = torch.get_default_dtype()
    if default not in (torch.float32, torch.float64):
        raise RuntimeError("FP64 MACE-POLAR requires an ambient FP32 or FP64 dtype.")
    if torch.overrides.has_torch_function(operands):
        raise RuntimeError("Foreign Torch function modes cannot enter the FP64 precision owner.")
    return default is torch.float32


class FP64Features(_Stencil):
    """The registered model owns its original, already-double feature operator."""

    def __init__(self, original):
        from importlib import import_module

        self.source_paths = {}
        for name in _UPSTREAM:
            path = import_module(name).__file__
            if not path:
                raise RuntimeError(f"Missing source for FP64 MACE-POLAR: {name}.")
            self.source_paths[name] = Path(path)
        self.source_paths[__name__] = Path(__file__)
        self.source_paths[_Stencil.__module__] = Path(__file__).with_name("polar_realspace_precision.py")
        super().__init__(original, feature=True, widen=False)
        self.identity()

    def _state_identity(self):
        module = torch.nn.modules.module
        if (module._global_forward_hooks or module._global_forward_pre_hooks
                or module._global_backward_hooks or module._global_backward_pre_hooks
                or "call_density_1_feats_1" in vars(self.operator)
                or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                       or m._backward_pre_hooks or "forward" in vars(m) for m in self.modules())):
            raise RuntimeError("Unexpected hook or overridden FP64 feature forward.")
        return super()._state_identity()

    def identity(self):
        sources = {name: file_sha256_stat_cached(path) for name, path in self.source_paths.items()}
        if any(sources[name] != expected for name, expected in _UPSTREAM.items()):
            raise RuntimeError("Unqualified MACE-POLAR FP64 feature or graph source.")
        return {**super().identity(), "policy_id": POLICY_ID, "sources": sources}

    def graph_context(self, mace):
        if (mace.use_compile or mace.pad_num_atoms or mace.pad_num_edges
                or mace.default_dtype != "float64"):
            raise RuntimeError("FP64 graph construction requires the uncompiled, unpadded model.")
        return _GraphFactories() if _needs_fp64_factories(self.operator.x) else nullcontext()

    def forward(self, source_feats, node_positions, batch):
        promote = _needs_fp64_factories(source_feats, node_positions, batch)
        n = len(batch)
        if (source_feats.shape not in ((n, 4), (n, 1, 4)) or node_positions.shape != (n, 3)
                or batch.shape != (n,) or batch.dtype != torch.long
                or batch.device != self.operator.x.device
                or any(t.dtype != torch.float64 or t.device != batch.device
                       for t in (source_feats, node_positions))):
            raise ValueError("Invalid FP64 MACE-POLAR feature inputs.")
        if not (torch.isfinite(source_feats).all() & torch.isfinite(node_positions).all()):
            raise ValueError("Non-finite FP64 MACE-POLAR feature inputs.")
        if self._state_identity() != self._state:
            raise RuntimeError("MACE-POLAR FP64 feature state drifted.")
        mode = _FeatureWorkspace() if promote else None
        with mode if mode is not None else nullcontext():
            values, self_terms, unused = self.operator(source_feats, node_positions, batch)
        if mode is not None and (mode.promoted, mode.double) != (1, 2):
            raise RuntimeError("FP64 MACE-POLAR feature allocation inventory changed.")
        if values.dtype != torch.float64 or self_terms.dtype != torch.float64:
            raise RuntimeError("MACE-POLAR feature projection did not preserve FP64.")
        return values, self_terms, unused


def install_fp64_features(calculator):
    descriptor = calculator.model.electric_potential_descriptor
    owner = FP64Features(descriptor.realspace_features)
    owner.graph_context(calculator._mace)
    descriptor.realspace_features = owner
    calculator._fp64_features = owner
