from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import torch

from .._batch_types import BatchResult
from .._batch_utils import (
    add_solvent_batch,
    atoms_list_has_pbc,
    empty_batch_result,
    normalize_energy_forces_request,
    sequential_calculate_many,
    split_atomwise_array,
)
from ..calculator_base import (
    EV2HARTREE,
    IMPLICIT_SOLVENT_FORCE_ERROR,
    register_calculator,
    reject_implicit_solvent_derivatives,
)
from ._batch_graph import build_mace_data_dict_batch, energy_vector_from_output
from ._common import _BaseMACECalculator, model_float_dtype, one_hot_node_attrs, radius_graph_no_pbc


def build_data_from_atoms(
    atoms, model, device="cpu", positions: Optional[torch.Tensor] = None, dtype: Optional[torch.dtype] = None,
):
    """Build a data_dict for Wrapper.forward() from an ASE Atoms object."""
    device = torch.device(device)
    dtype = dtype or model_float_dtype(model)
    pos = torch.tensor(atoms.get_positions(), dtype=dtype, device=device) if positions is None else positions
    dtype = pos.dtype
    Z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device)
    node_attrs = one_hot_node_attrs(Z, [int(z) for z in model.atomic_numbers], dtype=dtype)
    edge_index, shifts = radius_graph_no_pbc(pos, float(model.r_max))
    N = pos.size(0)
    z1 = torch.tensor([0.0], dtype=dtype, device=device)
    data_dict = {
        "batch": torch.zeros(N, dtype=torch.int64, device=device),
        "cell": torch.zeros(3, 3, dtype=dtype, device=device),
        "charges": torch.zeros(N, dtype=dtype, device=device),
        "dipole": torch.zeros(1, 3, dtype=dtype, device=device),
        "edge_index": edge_index,
        "energy": z1.clone(),
        "energy_weight": z1.clone(),
        "forces": torch.zeros(N, 3, dtype=dtype, device=device),
        "forces_weight": z1.clone(),
        "node_attrs": node_attrs,
        "positions": pos,
        "ptr": torch.tensor([0, N], dtype=torch.int64, device=device),
        "shifts": shifts,
        "stress": torch.zeros(1, 3, 3, dtype=dtype, device=device),
        "stress_weight": z1.clone(),
        "unit_shifts": torch.zeros(edge_index.size(1), 3, dtype=dtype, device=device),
        "virials": torch.zeros(1, 3, 3, dtype=dtype, device=device),
        "virials_weight": z1.clone(),
        "weight": torch.tensor([1.0], dtype=dtype, device=device),
    }
    return data_dict, torch.ones(N, dtype=dtype, device=device)


@register_calculator
class MACECalculator(_BaseMACECalculator):
    """ASE-style calculator wrapping a scripted Wrapper MACE model."""

    MODEL_NAMES = ("maceoff23s", "maceoff23m", "maceoff23l", "egret")
    CHECKPOINT_FILENAME = {"maceoff23m": "maceoff23m.pt", "egret": "egret1s.pt"}
    supports_batch_energy_forces = True

    def __init__(
        self,
        device: torch.device,
        model: str = "maceoff23s",
        model_path: Optional[str] = None,
        overwrite: bool = False,
        implicit: Literal["gbsa", "none"] = "none",
        solvent: str = "none",
    ):
        self._init_scripted_mace(device, model, model_path, implicit=implicit, solvent=solvent)
        self.overwrite = overwrite

    def _forward_energy_eV(self, atoms, *, requires_grad: bool):
        positions = torch.tensor(atoms.get_positions(), dtype=self.dtype, device=self.device, requires_grad=requires_grad)
        data_dict, local_or_ghost = build_data_from_atoms(
            atoms, self.model, device=self.device, positions=positions, dtype=self.dtype
        )
        return self.model.forward(data=data_dict, local_or_ghost=local_or_ghost, compute_virials=False).sum(), positions

    def _make_hessian_energy_fn(self, atoms, positions: torch.Tensor):
        data_dict, local_or_ghost = build_data_from_atoms(
            atoms, self.model, device=self.device, positions=positions, dtype=self.dtype
        )
        return lambda: self.model.forward(data=data_dict, local_or_ghost=local_or_ghost, compute_virials=False).sum() * EV2HARTREE

    def calculate_many(self, atoms_list, properties=("energy", "forces")) -> BatchResult:
        _, want_energy, want_forces, request = normalize_energy_forces_request(properties)
        if not request:
            return BatchResult()
        atoms_list = list(atoms_list)
        if not atoms_list:
            return empty_batch_result(want_energy, want_forces)
        if atoms_list_has_pbc(atoms_list):
            return sequential_calculate_many(self, atoms_list, request, want_energy, want_forces)
        reject_implicit_solvent_derivatives(self, request)

        data_dict, local_or_ghost, counts = build_mace_data_dict_batch(
            atoms_list, atomic_numbers=self.atomic_numbers, r_max=self.r_max,
            device=self.device, dtype=self.dtype, requires_grad=want_forces,
        )
        ctx = torch.enable_grad() if want_forces else torch.no_grad()
        with ctx:
            total_energy_local = self.model.forward(data=data_dict, local_or_ghost=local_or_ghost, compute_virials=False)

        energy_vec_eV = energy_vector_from_output(
            total_energy_local, batch_size=len(atoms_list),
            n_atoms_total=data_dict["positions"].shape[0], batch=data_dict["batch"],
        )
        energies = energy_vec_eV.detach().cpu().numpy().astype(np.float64) * EV2HARTREE if want_energy else None
        forces_list = None
        if want_forces:
            forces_eV = -torch.autograd.grad(energy_vec_eV.sum(), data_dict["positions"])[0]
            forces_list = split_atomwise_array(forces_eV.detach().cpu().numpy().astype(np.float64) * EV2HARTREE, counts)

        correction = getattr(self, "solvent_correction", None)
        if correction is not None:
            add_solvent_batch(
                self, correction, atoms_list, energies, forces_list, want_energy, want_forces,
                force_error_message=IMPLICIT_SOLVENT_FORCE_ERROR,
            )
        return BatchResult(energies=energies, forces=forces_list)
