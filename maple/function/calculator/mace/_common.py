"""Shared primitives and base class for the hand-wrapped MACE backends."""

from __future__ import annotations

import os
from typing import Optional, Sequence, Union

import numpy as np
import torch
from ase.calculators.calculator import all_changes

from ..calculator_base import EV2HARTREE, CalcABC, hessian_via_double_autograd

_SYMBOL2Z = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Br": 35, "I": 53,
}


def symbols_to_Z(symbols: Sequence[Union[str, int]]) -> list:
    """Convert element symbols (or pass-through ints) to atomic numbers."""
    out = []
    for s in symbols:
        if isinstance(s, int):
            out.append(int(s))
        else:
            z = _SYMBOL2Z.get(str(s))
            if z is None:
                raise ValueError(f"Unknown element symbol: {s}")
            out.append(z)
    return out


def one_hot_node_attrs(
    Z: torch.Tensor, atomic_number_table: list, dtype=torch.float64
) -> torch.Tensor:
    """Convert atomic numbers into one-hot vectors aligned with the model table."""
    table = torch.tensor(atomic_number_table, dtype=torch.long, device=Z.device)
    eq = Z[:, None] == table[None, :]
    if not torch.all(eq.any(dim=1)):
        miss = Z[~eq.any(dim=1)].unique().tolist()
        raise ValueError(f"Atomic number(s) {miss} not in AtomicNumberTable {atomic_number_table}")
    return eq.to(dtype)


def radius_graph_no_pbc(positions: torch.Tensor, r_max: float):
    """Construct an O(N^2) radius graph without periodic boundaries."""
    N = positions.size(0)
    rij = positions[:, None, :] - positions[None, :, :]
    d2 = (rij * rij).sum(dim=-1)
    mask = torch.ones((N, N), dtype=torch.bool, device=positions.device)
    mask.fill_diagonal_(False)
    mask &= d2 <= (r_max + 1e-12) ** 2
    iu, ju = torch.nonzero(torch.triu(mask), as_tuple=True)
    edge_index = torch.stack([torch.cat([iu, ju], dim=0), torch.cat([ju, iu], dim=0)], dim=0).to(torch.long)
    shifts = torch.zeros((edge_index.size(1), 3), dtype=positions.dtype, device=positions.device)
    return edge_index, shifts


def model_float_dtype(model, default=torch.float64) -> torch.dtype:
    """Infer the scripted/traced model's floating dtype for tensor inputs."""
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.is_floating_point():
            return tensor.dtype
    return default


class _BaseMACECalculator(CalcABC):
    """Shared lifecycle, calculation, and autograd Hessian skeleton for scripted/traced MACE models."""

    implemented_properties = ["energy", "forces", "free_energy", "hessian"]
    MODEL_ENERGY_UNIT = "eV"
    SUPPORTED_HESSIAN_MODES = ("analytic", "numerical")
    SUPPORTS_CHARGE_MULT = False
    SUPPORTS_PBC = False
    SUPPORTS_IMPLICIT_SOLVATION = True
    CHECKPOINT_FILENAME = None
    REQUIRES_LOCAL_MODEL_FILE = True
    OPTION_KEYS = ()
    MODEL_PATH_OPTION = "model_path"
    _REJECT_IMPLICIT_HESSIAN_IN_CALCULATE = False

    @classmethod
    def build_kwargs_from_options(cls, model, options, *, resolved_model_path=None):
        return {"model_path": resolved_model_path} if resolved_model_path is not None else {}

    def _init_scripted_mace(
        self,
        device: torch.device,
        model: str,
        model_path: Optional[str],
        *,
        implicit: str,
        solvent: str,
        dtype_override: Optional[torch.dtype] = None,
        filename_map: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__()
        if model_path is None:
            model_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
            filename = (filename_map or {}).get(model, f"{model}.pt")
            model_path = os.path.join(model_dir, "model", filename)
        self.model = torch.jit.load(model_path, map_location=device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.dtype = dtype_override if dtype_override is not None else model_float_dtype(self.model)
        self.r_max = float(self.model.r_max)
        self.atomic_numbers = [int(z) for z in self.model.atomic_numbers]
        self.hessian = "analytic"
        self.implicit_solv_init(implicit=implicit, solvent=solvent)

    def _forward_energy_eV(self, atoms, *, requires_grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        properties = self._normalize_properties(properties)
        atoms = super().calculate(atoms, properties, system_changes)
        needs_forces = "forces" in properties
        energy_eV, positions = self._forward_energy_eV(atoms, requires_grad=needs_forces)

        forces_np = None
        if needs_forces:
            forces = -torch.autograd.grad(energy_eV, positions)[0]
            forces_np = forces.double().detach().cpu().numpy() if self.dtype == torch.float32 else forces.detach().cpu().numpy()

        hessian = None
        if "hessian" in properties:
            if self._REJECT_IMPLICIT_HESSIAN_IN_CALCULATE and self.solvent_correction is not None:
                raise NotImplementedError("Hessian calculation with implicit solvent is not implemented yet.")
            hessian = self.get_hessian(atoms)

        energy_val = energy_eV.double().item() if self.dtype == torch.float32 else energy_eV.item()
        self._finalize_results(atoms, energy=energy_val, forces=forces_np, hessian=hessian)

    def _analytic_hessian(self, atoms) -> np.ndarray:
        positions = torch.tensor(atoms.get_positions(), dtype=self.dtype, device=self.device, requires_grad=True)
        energy_fn = self._make_hessian_energy_fn(atoms, positions)
        return hessian_via_double_autograd(energy_fn, positions)

    def _make_hessian_energy_fn(self, atoms, positions: torch.Tensor):
        raise NotImplementedError
