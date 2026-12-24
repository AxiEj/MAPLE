"""Instance-local precision boundary for the two pinned graph-longrange stencils.

The point offsets, charge normalization, self terms and fixed laboratory axes
are exactly upstream's. This improves cancellation, not rotation symmetry.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from maple.solvation.coupling.operator import file_sha256_stat_cached


def _buffer_digest(module):
    inventory = {
        name: [str(t.dtype), list(t.shape), hashlib.sha256(
            t.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest()]
        for name, t in module.named_buffers()
    }
    return hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _configuration(module):
    return {
        "operator": f"{type(module).__module__}.{type(module).__qualname__}",
        "density_max_l": module.density_max_l,
        "projection_max_l": getattr(module, "projection_max_l", None),
        "density_smearing_width": module.density_smearing_width,
        "projection_smearing_widths": tuple(getattr(module, "projection_smearing_widths", ())),
        "offset": module.offset,
        "include_self_interaction": module.include_self_interaction,
        "num_radial": getattr(module, "num_radial", None),
        "self_num_radial": module.self_interaction.num_radial,
        "self_non_zero_terms": module.self_interaction.non_zero_terms,
    }


class _Stencil(torch.nn.Module):
    """Own the upstream buffers and reject profile, parameter or state drift."""

    def __init__(self, original, *, feature: bool, widen: bool = True):
        super().__init__()
        from graph_longrange.gto_utils import GTOSelfInteractionBlock
        from graph_longrange.realspace_electrostatics import (
            RealSpaceFiniteDifferenceElectrostaticFeatures,
            RealSpaceFiniteDiffereneEnergy,
        )

        expected = (RealSpaceFiniteDifferenceElectrostaticFeatures if feature
                    else RealSpaceFiniteDiffereneEnergy)
        if (type(original) is not expected
                or type(original.self_interaction) is not GTOSelfInteractionBlock
                or original.density_max_l != 1 or original.density_smearing_width != 1.5
                or original.offset != (0.1 if feature else 0.02)
                or original.include_self_interaction is not (not feature)
                or (feature and (original.projection_max_l != 1 or original.num_radial != 2
                                or _configuration(original)["projection_smearing_widths"] != (1.5, 3.0)))):
            raise ValueError("Unsupported MACE-POLAR real-space stencil configuration.")
        self.operator = deepcopy(original).double() if widen else original
        self.eval()
        # These digests bind *every* widened buffer, including the nested
        # self-interaction constants and index table of official MACE-POLAR-1-M.
        self.buffers_sha256 = _buffer_digest(self.operator)
        pinned = (
            "c422da4bd9a1bcad3f4b1a63b1d94913f62e590dd7f277dfc676dda67c6a0199"
            if feature else
            "893e0dadb392a9f75479566cfc7b4cdec2198b47d68e1d8e493e9332c36c9a67"
        )
        if self.buffers_sha256 != pinned:
            raise ValueError("MACE-POLAR real-space stencil buffer mismatch.")
        self._state = self._state_identity()

    def _state_identity(self):
        if any(m.training for m in self.modules()) or any(True for _ in self.parameters()):
            raise RuntimeError("MACE-POLAR stencils must be frozen and parameter-free.")
        return (
            _configuration(self.operator),
            tuple((key, id(module)) for key, module in self.named_modules()),
            tuple((key, id(t), t._version, t.device, t.dtype, t.data_ptr())
                  for key, t in self.named_buffers()),
        )

    def identity(self):
        # Bind once by content, then check replacement and in-place writes
        # without copying device constants to the CPU on each force call.
        if self._state_identity() != self._state:
            raise RuntimeError("MACE-POLAR real-space stencil state drifted.")
        return {**self._state[0], "buffers_sha256": self.buffers_sha256}


class _Energy(_Stencil):
    def forward(self, source_feats, positions, batch):
        # The self term is enabled. Retain double through the entire energy.
        return self.operator(source_feats.double(), positions.double(), batch)


class _Features(_Stencil):
    def forward(self, source_feats, node_positions, batch):
        # In the pinned l=1 branch, the upstream FP32 output buffer receives
        # the product *after* the differences. Self features are not added.
        values, self_terms, unused = self.operator(
            source_feats.double(), node_positions.double(), batch
        )
        return values.float(), self_terms.float(), unused


def install_realspace_precision(model):
    """Install only on the newly loaded private model before identity sealing."""
    energy = model.coulomb_energy
    descriptor = model.electric_potential_descriptor
    promoted_energy = _Energy(energy.realspace_energy, feature=False)
    promoted_features = _Features(descriptor.realspace_features, feature=True)
    energy.realspace_energy = promoted_energy
    descriptor.realspace_features = promoted_features


def realspace_identity(model):
    energy = model.coulomb_energy.realspace_energy
    features = model.electric_potential_descriptor.realspace_features
    if type(energy) is not _Energy or type(features) is not _Features:
        raise RuntimeError("MACE-POLAR real-space stencil wrapper replaced.")
    return {
        "stencil_dtype": "float64",
        "feature_output_dtype": "float32",
        "energy_output_dtype": "float64",
        "energy": energy.identity(),
        "features": features.identity(),
        "implementation_sha256": file_sha256_stat_cached(Path(__file__)),
    }
