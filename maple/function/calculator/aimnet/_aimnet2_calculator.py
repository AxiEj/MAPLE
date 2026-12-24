from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal, Optional

import numpy as np
import torch

from .. import _inputs, _torch
from ..calculator_base import CalcABC, register_calculator


@register_calculator
class AIMNet2Calculator(CalcABC):
    """ASE calculator for standalone AIMNet2 TorchScript models."""

    implemented_properties = ['energy', 'forces', 'free_energy', 'hessian', 'charges', 'dipole', 'stress', 'virial']
    MODEL_NAMES = (
        'aimnet2', 'aimnet2-nse', 'aimnet2-rxn', 'aimnet2-pd', 'aimnet2-b973c',
        'aimnet2-2025',
    )
    MODEL_ENERGY_UNIT = 'eV'
    SUPPORTED_HESSIAN_MODES = ('analytic', 'numerical')
    SUPPORTS_CHARGE_MULT = True
    SUPPORTS_PBC = True
    REQUIRES_LOCAL_MODEL_FILE = True
    OPTION_KEYS = ('lr', 'lr_cutoff', 'dtype')

    @classmethod
    def build_kwargs_from_options(cls, model, options, *, resolved_model_path=None):
        return {'dtype': options.get('dtype'),
                'lr': options.get('lr', 'auto'), 'lr_cutoff': float(options.get('lr_cutoff', 15.))}

    def __init__(self, device: torch.device | str,
                 model: str = 'aimnet2',
                 lr: str = 'auto',
                 lr_cutoff: float = 15.,
                 implicit: Literal['gbsa', 'none'] = 'none',
                 solvent: str = 'none',
                 dtype=None):
        super().__init__()
        path = Path(__file__).resolve().parents[1] / 'model' / (model + '.pt')
        _torch.load_model(self, path, device, dtype)
        self.hessian = 'analytic'
        self.model_name = model
        self.lr, self.lr_cutoff = str(lr).lower(), float(lr_cutoff)
        _inputs.validate_lr(self.lr, self.lr_cutoff)
        self.cutoff = float(self.model.cutoff)
        self._supported_species = tuple(int(z) for z in self.model.supported_species.tolist())
        self._has_coulomb = bool(getattr(self.model.long_range, 'has_coulomb', True))
        self._has_d3 = bool(getattr(self.model.long_range, 'has_d3', False))
        self._d3_cutoff = float(self.model.long_range.d3_cutoff) if self._has_d3 else None
        self._channels = int(self.model.channels)
        self._supports_charged = bool(self.model.supports_charged)
        self._last_lr_cfg = None
        self._static_cache = None
        self.implicit_solv_init(implicit=implicit, solvent=solvent)

    def _set_lrcoulomb_method(self, method: str, cutoff: float = 15.):
        """Select the LR method; cutoff controls DSF only, in Angstrom."""
        _inputs.validate_lr(method, cutoff)
        if method != 'auto':
            self.model.configure_lr(method, float(cutoff))
        self.lr, self.lr_cutoff, self._last_lr_cfg = method, float(cutoff), None
        self.reset()

    def set(self, **kwargs):
        changed = super().set(**kwargs)
        if hasattr(self, 'lr') and ('lr' in kwargs or 'lr_cutoff' in kwargs):
            self._set_lrcoulomb_method(str(kwargs.get('lr', self.lr)).lower(),
                                      float(kwargs.get('lr_cutoff', self.lr_cutoff)))
        return changed

    def _build_data(self, coord: Optional[torch.Tensor], atoms) -> Dict[str, torch.Tensor]:
        """Prepare native dense or periodic-neighbor inputs for the supplied atoms."""
        members = [atoms] if hasattr(atoms, 'positions') else list(atoms)
        if coord is None and len(members) == 1:
            at = members[0]
            pbc_t, (charge, mult) = tuple(bool(x) for x in at.pbc), _inputs._state(at)
            key = (len(at), at.numbers.tobytes(), pbc_t, charge, mult, self.lr, self.lr_cutoff, self.dtype, self.device)
            cached = self._static_cache
            if cached is not None and cached[0] == key:
                pos_np, cell_np, periodic = at.positions, at.cell.array, any(pbc_t)
                if not np.isfinite(pos_np).all() or (periodic and (not np.isfinite(cell_np).all() or at.cell.rank != 3)):
                    raise ValueError("non-finite positions or singular periodic cell")
                base = cached[1]
                c_t = torch.as_tensor(pos_np, dtype=self.dtype, device=self.device)
                if not periodic:
                    return {**base, 'coord': c_t.unsqueeze(0)}
                cell_t = torch.as_tensor(cell_np, dtype=self.dtype, device=self.device)
                cutoffs = [('', self.cutoff), ('_lr', self.lr_cutoff)] + ([('_dftd3', self._d3_cutoff)] if self._has_d3 else [])
                nb_map = _inputs.make_neighbors_multi(c_t, cell_t, [r for _, r in cutoffs], cell_np=cell_np)
                data = {k: v for k, v in base.items() if k != '_pad'}
                data.update(coord=torch.cat((c_t, base['_pad'])), cell=cell_t)
                for suffix, rad in cutoffs:
                    data['nbmat' + suffix], data['shifts' + suffix] = nb_map[rad]
                return data
        data = _inputs.prepare_aimnet(
            members, device=self.device, dtype=self.dtype, supported_species=self._supported_species,
            charge_channels=self._channels, supports_charged=self._supports_charged,
            lr=self.lr if self._has_coulomb else 'auto', lr_cutoff=self.lr_cutoff, cutoff=self.cutoff, d3_cutoff=self._d3_cutoff,
        )
        if coord is None and len(members) == 1:
            base = {'charge': data['charge'], 'mult': data['mult'], 'numbers': data['numbers']}
            if any(pbc_t):
                base.update(mol_idx=data['mol_idx'], _pad=data['coord'].new_zeros((1, 3)))
            self._static_cache = (key, base)
        if coord is not None:
            data['coord'] = (coord.unsqueeze(0) if coord.ndim == 2 else coord) if data['coord'].ndim == 3 else torch.cat((coord, coord.new_zeros((1, 3))))
        return data

    def _forward(self, data):
        method = self.lr
        if not self._has_coulomb:
            method = 'simple'
        elif method == 'auto':
            method = 'dsf' if 'cell' in data else 'simple'
        cfg = (method, self.lr_cutoff)
        if cfg != self._last_lr_cfg:
            self.model.configure_lr(method, self.lr_cutoff)
            self._last_lr_cfg = cfg
        return self.model(data)

    def _forward_energy(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return complete model energy in eV with the current LR configuration."""
        with torch.jit.optimized_execution(False):
            return self._forward(data)['energy'].sum()

    def _calculate(self, atoms_list, properties, vector=None):
        data = self._build_data(None, atoms_list)
        # Keep the validated executor for forward and all derivative orders:
        # enabling torch.jit.optimized_execution(True) mutates the cached
        # ScriptModule plan and breaks subsequent 2nd-order autograd Hessians.
        with torch.set_grad_enabled(_torch.derivative_order(properties) > 0), torch.jit.optimized_execution(False):
            positions, live, cells, strain, volume = _torch.prepare_derivatives(
                data['coord'], atoms_list, properties)
            data['coord'] = live
            if cells is not None:
                data['cell'] = cells[0]
            output = self._forward(data)
            return _torch.tensor_properties(output['energy'], positions, atoms_list, properties,
                                            outputs=output, source_unit=self.MODEL_ENERGY_UNIT,
                                            strain=strain, volume=volume,
                                            single=vector is not None, vector=vector,
                                            dipole_from_charges=True, acoustic_sum_rule=True)

    def _batch_key(self, atoms):
        return (bool(atoms.pbc.any()),)

    def _calculate_batch(self, atoms_list, properties, vector=None):
        if not self.model.supports_native_batch:
            return NotImplemented
        if (any(atoms.pbc.any() for atoms in atoms_list)
                and not self.model.supports_native_pbc_batch):
            return NotImplemented
        return self._calculate(atoms_list, properties, vector=vector)

    def _analytic_hessian(self, atoms) -> np.ndarray:
        return self._calculate([atoms], ['hessian'])['hessian'][0]

    def get_hvp(self, atoms, n):
        self._reject_unsupported_pbc(atoms)
        if self._native_hvp_is_gas_only():
            return super().get_hvp(atoms, n)
        return self._calculate([atoms], ['hvp'], vector=n)['hvp']