from __future__ import annotations

from typing import Literal, Optional

import torch

from ..calculator_base import EV2HARTREE, register_calculator
from ._common import _BaseMACECalculator, model_float_dtype, one_hot_node_attrs, radius_graph_no_pbc


def build_inputs_from_atoms(atoms, model, device="cpu", positions=None, dtype=None):
    """Build (positions, node_attrs, edge_index, shifts, batch, ptr) from ASE Atoms."""
    device = torch.device(device)
    dtype = dtype or model_float_dtype(model)
    pos = torch.tensor(atoms.get_positions(), dtype=dtype, device=device) if positions is None else positions
    Z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device)
    node_attrs = one_hot_node_attrs(Z, [int(z) for z in model.atomic_numbers], dtype=pos.dtype)
    edge_index, shifts = radius_graph_no_pbc(pos, float(model.r_max))
    N = pos.size(0)
    return (
        pos, node_attrs, edge_index, shifts,
        torch.zeros(N, dtype=torch.int64, device=device),
        torch.tensor([0, N], dtype=torch.int64, device=device),
    )


@register_calculator
class MACEModelCalculator(_BaseMACECalculator):
    """ASE calculator wrapping a traced MACE model."""

    MODEL_NAMES = ("maceomol",)
    _REJECT_IMPLICIT_HESSIAN_IN_CALCULATE = True

    def __init__(
        self,
        device: torch.device,
        model: str = "maceomol",
        model_path: Optional[str] = None,
        overwrite: bool = False,
        implicit: Literal["gbsa", "none"] = "none",
        solvent: str = "none",
    ):
        self._init_scripted_mace(device, model, model_path, implicit=implicit, solvent=solvent)
        self.overwrite = overwrite

    def _forward_energy_eV(self, atoms, *, requires_grad: bool):
        positions = torch.tensor(atoms.get_positions(), dtype=self.dtype, device=self.device, requires_grad=requires_grad)
        inputs = build_inputs_from_atoms(atoms, self.model, device=self.device, positions=positions, dtype=self.dtype)
        return self.model(*inputs).sum(), positions

    def _make_hessian_energy_fn(self, atoms, positions: torch.Tensor):
        inputs = build_inputs_from_atoms(atoms, self.model, device=self.device, positions=positions)
        return lambda: self.model(*inputs).sum() * EV2HARTREE
