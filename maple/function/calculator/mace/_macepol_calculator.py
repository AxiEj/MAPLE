from typing import Literal

import torch

from .. import _inputs
from ..calculator_base import register_calculator
from ._mace_calculator import _MACEBaseCalculator


def build_inputs_from_atoms(atoms, model, device='cpu', positions=None, dtype=None):
    members = [atoms] if hasattr(atoms, 'positions') else list(atoms)
    native = getattr(model, 'model', model)
    dtype = dtype or next(model.parameters()).dtype
    data = _inputs.prepare_polar(members, native.atomic_numbers.tolist(), float(native.r_max), device=device, dtype=dtype)
    if positions is not None:
        data['positions'] = positions
    return data


@register_calculator
class MACEPolCalculator(_MACEBaseCalculator):
    """ASE calculator for native MACE-POLAR graph outputs and complete-energy derivatives."""

    implemented_properties = ['energy', 'forces', 'free_energy', 'hessian', 'charges', 'dipole', 'stress', 'virial']
    MODEL_NAMES = ('mace-polar-1s', 'mace-polar-1m', 'mace-polar-1l')
    SUPPORTS_CHARGE_MULT = True
    _VALIDATE_HEAD = False
    _NATIVE_STRESS = False
    _DISABLE_JIT_OPT = True

    def __init__(self, device: torch.device | str = 'cpu',
                 model: str = 'mace-polar-1s',
                 implicit: Literal['gbsa', 'none'] = 'none',
                 solvent: str = 'none',
                 dtype=None):
        super().__init__(device=device, model=model, implicit=implicit, solvent=solvent, dtype=dtype)

    def _build_inputs(self, atoms, requires_grad=False):
        data = build_inputs_from_atoms(atoms, self.model, device=self.device, dtype=self.dtype)
        data['positions'].requires_grad_(requires_grad)
        return data

    def _prepare_batch_inputs(self, atoms_list):
        return build_inputs_from_atoms(atoms_list, self.model, device=self.device, dtype=self.dtype)

    def _batch_key(self, atoms):
        return tuple(atoms.pbc)
