from __future__ import annotations

from typing import Literal

import torch

from ..calculator_base import EV2HARTREE, register_calculator
from ._common import _BaseMACECalculator, one_hot_node_attrs, radius_graph_no_pbc

_MACEPOL_MODEL_FILES = {"macepols": "macepols.pt", "macepolm": "macepolm.pt", "macepoll": "macepoll.pt"}


def _integer_info(atoms, key: str, default: int) -> int:
    value = atoms.info.get(key, default)
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MACE-POLAR requires integer atoms.info['{key}']; got {value!r}.") from exc
    if not numeric_value.is_integer():
        raise ValueError(f"MACE-POLAR requires integer atoms.info['{key}']; got {value!r}.")
    return int(numeric_value)


@register_calculator
class MACEPolCalculator(_BaseMACECalculator):
    """ASE calculator for MACE-POLAR models (pure MLIP, f32, charge/spin aware)."""

    MODEL_NAMES = ("macepols", "macepolm", "macepoll")
    SUPPORTS_CHARGE_MULT = True
    _REJECT_IMPLICIT_HESSIAN_IN_CALCULATE = True

    def __init__(
        self,
        device: torch.device,
        model: str = "macepols",
        model_path: str = None,
        implicit: Literal["gbsa", "none"] = "none",
        solvent: str = "none",
    ):
        self._init_scripted_mace(
            device, model, model_path, implicit=implicit, solvent=solvent,
            dtype_override=torch.float32, filename_map=_MACEPOL_MODEL_FILES,
        )

    def _build_inputs(self, atoms, requires_grad=False, positions: torch.Tensor | None = None):
        device, dtype = self.device, self.dtype
        if positions is None:
            positions = torch.tensor(atoms.get_positions(), dtype=dtype, device=device, requires_grad=requires_grad)
        Z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device)
        node_attrs = one_hot_node_attrs(Z, self.atomic_numbers, dtype=dtype)
        edge_index, shifts = radius_graph_no_pbc(positions, self.r_max)
        N = positions.size(0)
        return (
            positions, node_attrs, edge_index, shifts, torch.zeros_like(shifts),
            torch.zeros(N, dtype=torch.int64, device=device),
            torch.tensor([0, N], dtype=torch.int64, device=device),
            torch.zeros(3, 3, dtype=dtype, device=device),
            torch.tensor([float(atoms.info.get("charge", 0))], dtype=dtype, device=device),
            torch.tensor([float(_integer_info(atoms, "mult", 1) - 1)], dtype=dtype, device=device),
            torch.zeros(N, 3, dtype=dtype, device=device),
            torch.ones(N, dtype=dtype, device=device),
        )

    def _forward_energy_eV(self, atoms, *, requires_grad: bool):
        inputs = self._build_inputs(atoms, requires_grad=requires_grad)
        total_energy, _, _ = self.model(*inputs)
        return total_energy.sum(), inputs[0]

    def _make_hessian_energy_fn(self, atoms, positions: torch.Tensor):
        inputs = self._build_inputs(atoms, requires_grad=True, positions=positions)
        return lambda: self.model(*inputs)[0].sum() * EV2HARTREE
