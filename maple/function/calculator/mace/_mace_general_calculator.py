from typing import Literal

import torch

from ..calculator_base import register_calculator
from ._mace_calculator import _MACEBaseCalculator, build_data_from_atoms


def build_inputs_from_atoms(atoms, model, device='cpu', positions=None, dtype=None):
    """Build native graph inputs, including the exported model's electronic-state fields."""
    return build_data_from_atoms(atoms, model, device=device, positions=positions, dtype=dtype, check_les=False)


@register_calculator
class MACEModelCalculator(_MACEBaseCalculator):
    """ASE calculator for standalone MACE-OMOL TorchScript models."""

    MODEL_NAMES = ('mace-omol-0',)
    SUPPORTS_CHARGE_MULT = True

    def __init__(self, device: torch.device | str = 'cpu',
                 model: str = 'mace-omol-0',
                 implicit: Literal['gbsa', 'none'] = 'none',
                 solvent: str = 'none',
                 dtype=None):
        super().__init__(device=device, model=model, implicit=implicit, solvent=solvent, dtype=dtype)

    def _prepare_batch_inputs(self, atoms_list):
        return build_inputs_from_atoms(atoms_list, self.model, device=self.device, dtype=self.dtype)
