"""Common system validation and native tensor input preparation."""
from __future__ import annotations

from collections import OrderedDict
import threading
from typing import TYPE_CHECKING, Tuple
import numpy as np
from ase.neighborlist import neighbor_list

if TYPE_CHECKING:
    from torch import Tensor

LR_METHODS = {"auto": 0, "simple": 1, "dsf": 2, "ewald": 3, "pme": 4}

def lattice_shifts(cell: Tensor, cutoff: float, *, cell_np: np.ndarray | None = None) -> Tensor:
    import torch
    r = (np.ceil(np.linalg.norm(np.linalg.inv(cell_np).T, axis=-1) * cutoff).astype(int).tolist()
         if cell_np is not None else
         torch.ceil(torch.linalg.vector_norm(torch.linalg.inv(cell).mT, dim=-1) * cutoff).to(torch.long).tolist())
    return torch.cartesian_prod(*(torch.arange(-ri, ri + 1, device=cell.device) for ri in r)).to(cell.dtype)


def _pack_neighbors(src: Tensor, dst: Tensor, sh: Tensor | None, n: int, coord: Tensor) -> Tuple[Tensor, Tensor]:
    import torch
    dev = coord.device
    if src.numel() == 0:
        return torch.full((n + 1, 1), n, dtype=torch.long, device=dev), coord.new_zeros((n + 1, 1, 3))
    counts = torch.bincount(src, minlength=n)
    width = max(1, int(counts.max().item()))
    rank = torch.arange(src.numel(), device=dev) - (torch.cumsum(counts, 0) - counts)[src]
    neighbors = torch.full((n + 1, width), n, dtype=torch.long, device=dev)
    neighbors[src, rank] = dst
    packed_shifts = coord.new_zeros((n + 1, width, 3))
    if sh is not None:
        packed_shifts[src, rank] = sh
    return neighbors, packed_shifts


_NV_NEIGHBOR_LIST = None


def _get_nv_neighbor_list():
    global _NV_NEIGHBOR_LIST
    if _NV_NEIGHBOR_LIST is None:
        try:
            from nvalchemiops.torch.neighbors import neighbor_list as nv_nl
            _NV_NEIGHBOR_LIST = nv_nl
        except Exception:
            _NV_NEIGHBOR_LIST = False
    return _NV_NEIGHBOR_LIST or None


def _nv_neighbors_multi(coord: Tensor, cell: Tensor, unique_r: list[float]) -> dict[float, Tuple[Tensor, Tensor]] | None:
    import torch
    nv_nl = _get_nv_neighbor_list()
    if nv_nl is None or len(unique_r) not in (1, 2):
        return None
    n, dev, dtype = coord.shape[0], coord.device, coord.dtype
    pbc_t = torch.ones((1, 3), dtype=torch.bool, device=dev)
    kw = dict(cell=cell.detach().unsqueeze(0), pbc=pbc_t, fill_value=n, return_neighbor_list=False, wrap_positions=True)
    if len(unique_r) == 2:
        kw["cutoff2"] = unique_r[1]
    res = nv_nl(coord.detach(), unique_r[0], **kw)
    def _pad(nb, cnt, sh):
        w = max(1, int(cnt.max().item()))
        nb_p = torch.full((n + 1, w), n, dtype=torch.long, device=dev)
        sh_p = torch.zeros((n + 1, w, 3), dtype=dtype, device=dev)
        nb_p[:n], sh_p[:n] = nb[:, :w].to(torch.long), sh[:, :w].to(dtype)
        return nb_p, sh_p
    if len(unique_r) == 1:
        return {unique_r[0]: _pad(res[0], res[1], res[2])}
    return {unique_r[0]: _pad(res[0], res[1], res[2]), unique_r[1]: _pad(res[3], res[4], res[5])}


_VERLET_LOCK = threading.Lock()
_VERLET_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_VERLET_CACHE_MAX = 8
_VERLET_SKIN = 0.6


def clear_verlet_cache() -> None:
    """Drop cached periodic Verlet skin neighbor lists."""
    with _VERLET_LOCK:
        _VERLET_CACHE.clear()


def _brute_periodic_pairs(pos_d: Tensor, cell_d: Tensor, cutoff: float, cell_np: np.ndarray | None):
    import torch
    n = pos_d.shape[0]
    disp = pos_d.unsqueeze(0) - pos_d.unsqueeze(1)
    center_shift = -torch.round(disp @ torch.linalg.inv(cell_d))
    base_disp = disp + center_shift @ cell_d
    shifts = lattice_shifts(cell_d, cutoff, cell_np=cell_np)
    shift_cart = shifts @ cell_d
    s_total, chunk_s = shifts.shape[0], max(1, min(shifts.shape[0], 8_000_000 // max(1, n * n * 3)))
    src_p, dst_p, sh_p, sq_p = [], [], [], []
    cut2 = cutoff * cutoff
    for s0 in range(0, s_total, chunk_s):
        r = base_disp.unsqueeze(2) + shift_cart[s0:s0 + chunk_s].view(1, 1, -1, 3)
        sq = (r * r).sum(-1)
        idx = torch.nonzero((sq > 1.e-14) & (sq <= cut2), as_tuple=False)
        if idx.numel():
            i0, i1, i2 = idx[:, 0], idx[:, 1], idx[:, 2]
            src_p.append(i0); dst_p.append(i1); sh_p.append(center_shift[i0, i1] + shifts[s0 + i2])
            sq_p.append(sq[i0, i1, i2])
    if not src_p:
        dev = pos_d.device
        return (
            torch.empty(0, dtype=torch.long, device=dev),
            torch.empty(0, dtype=torch.long, device=dev),
            pos_d.new_empty((0, 3)),
            pos_d.new_empty(0),
        )
    if len(src_p) == 1:
        return src_p[0], dst_p[0], sh_p[0], sq_p[0]
    src, dst, sh, sq_all = torch.cat(src_p), torch.cat(dst_p), torch.cat(sh_p, dim=0), torch.cat(sq_p)
    order = torch.argsort(src, stable=True)
    return src[order], dst[order], sh[order], sq_all[order]


def _pack_multi_radii(src: Tensor, dst: Tensor, sh: Tensor, sq_all: Tensor, unique_r: list[float], n: int, coord: Tensor):
    if src.numel() == 0:
        empty = (torch.full((n + 1, 1), n, dtype=torch.long, device=coord.device), coord.new_zeros((n + 1, 1, 3)))
        return {r: empty for r in unique_r}
    max_r = unique_r[-1]
    out = {}
    for rad in unique_r:
        if rad == max_r and float(sq_all.max().item()) <= max_r * max_r:
            out[rad] = _pack_neighbors(src, dst, sh, n, coord)
        else:
            m = (sq_all > 1.e-14) & (sq_all <= rad * rad)
            out[rad] = _pack_neighbors(src[m], dst[m], sh[m], n, coord)
    return out


def make_neighbors_multi(coord: Tensor, cell: Tensor, radii, *, cell_np: np.ndarray | None = None, use_verlet: bool = True) -> dict[float, Tuple[Tensor, Tensor]]:
    import torch
    unique_r, n, dev = sorted({float(r) for r in radii}), coord.shape[0], coord.device
    if n == 0:
        empty = (torch.zeros((1, 1), dtype=torch.long, device=dev), coord.new_zeros((1, 1, 3)))
        return {r: empty for r in unique_r}
    if coord.is_cuda and n >= 128 and len(unique_r) in (1, 2):
        try:
            nv_out = _nv_neighbors_multi(coord, cell, unique_r)
            if nv_out is not None:
                return nv_out
        except Exception:
            pass
    max_r = unique_r[-1]
    pos_d, cell_d = coord.detach(), cell.detach()

    if use_verlet and n >= 24:
        cache_key = (str(dev), str(pos_d.dtype), n, tuple(unique_r))
        with _VERLET_LOCK:
            entry = _VERLET_CACHE.get(cache_key)
            if entry is not None:
                _VERLET_CACHE.move_to_end(cache_key)
        if entry is not None:
            mode = entry[0]
            if mode == "skin":
                _, pos_ref, cell_ref, src_b, dst_b, sh_b, sh_cart_b, skin = entry
                if torch.equal(cell_d, cell_ref):
                    max_disp = float(torch.linalg.vector_norm(pos_d - pos_ref, dim=-1).max().item())
                    if 2.0 * max_disp < skin:
                        r_cur = pos_d[dst_b] - pos_d[src_b] + sh_cart_b
                        sq_cur = (r_cur * r_cur).sum(-1)
                        return _pack_multi_radii(src_b, dst_b, sh_b, sq_cur, unique_r, n, coord)
                # Trajectory moved past skin or cell changed: rebuild skin list if cell still close
                if torch.equal(cell_d, cell_ref):
                    src_b, dst_b, sh_b, sq_b = _brute_periodic_pairs(pos_d, cell_d, max_r + _VERLET_SKIN, cell_np)
                    sh_cart_b = sh_b @ cell_d
                    with _VERLET_LOCK:
                        _VERLET_CACHE[cache_key] = ("skin", pos_d.clone(), cell_d.clone(), src_b, dst_b, sh_b, sh_cart_b, _VERLET_SKIN)
                        _VERLET_CACHE.move_to_end(cache_key)
                    return _pack_multi_radii(src_b, dst_b, sh_b, sq_b, unique_r, n, coord)
            elif mode == "probe":
                _, pos_prev, cell_prev = entry
                if torch.equal(cell_d, cell_prev):
                    max_disp = float(torch.linalg.vector_norm(pos_d - pos_prev, dim=-1).max().item())
                    if max_disp < 0.25:
                        src_b, dst_b, sh_b, sq_b = _brute_periodic_pairs(pos_d, cell_d, max_r + _VERLET_SKIN, cell_np)
                        sh_cart_b = sh_b @ cell_d
                        with _VERLET_LOCK:
                            _VERLET_CACHE[cache_key] = ("skin", pos_d.clone(), cell_d.clone(), src_b, dst_b, sh_b, sh_cart_b, _VERLET_SKIN)
                            _VERLET_CACHE.move_to_end(cache_key)
                        return _pack_multi_radii(src_b, dst_b, sh_b, sq_b, unique_r, n, coord)

        src, dst, sh, sq_all = _brute_periodic_pairs(pos_d, cell_d, max_r, cell_np)
        with _VERLET_LOCK:
            _VERLET_CACHE[cache_key] = ("probe", pos_d.clone(), cell_d.clone())
            _VERLET_CACHE.move_to_end(cache_key)
            while len(_VERLET_CACHE) > _VERLET_CACHE_MAX:
                _VERLET_CACHE.popitem(last=False)
        return _pack_multi_radii(src, dst, sh, sq_all, unique_r, n, coord)

    src, dst, sh, sq_all = _brute_periodic_pairs(pos_d, cell_d, max_r, cell_np)
    return _pack_multi_radii(src, dst, sh, sq_all, unique_r, n, coord)


def make_neighbors(coord: Tensor, cell: Tensor, periodic: bool, cutoff: float) -> Tuple[Tensor, Tensor]:
    import torch
    if coord.shape[0] == 0:
        return torch.zeros((1, 1), dtype=torch.long, device=coord.device), coord.new_zeros((1, 1, 3))
    if not periodic:
        d2 = torch.cdist(coord.detach(), coord.detach()).pow(2)
        src, dst = torch.nonzero((d2 > 1.e-14) & (d2 <= cutoff * cutoff), as_tuple=True)
        return _pack_neighbors(src, dst, None, coord.shape[0], coord)
    return make_neighbors_multi(coord, cell, [float(cutoff)])[float(cutoff)]

def prepare_graphs(systems, atomic_numbers, cutoff, *, device="cpu", dtype=None,
                   head_index=0, states):
    import torch
    dtype = torch.float64 if dtype is None else dtype
    table = np.asarray(atomic_numbers, dtype=int)
    positions, numbers, attrs, edges, images, batch, cells, pbcs = [], [], [], [], [], [], [], []
    charges, multiplicities, ptr = [], [], [0]
    for member, atoms in enumerate(systems):
        zs = atoms.numbers
        eq = zs[:, None] == table[None, :]
        if not eq.any(axis=1).all():
            raise ValueError(f"unsupported atomic numbers: {zs[~eq.any(axis=1)].tolist()}")
        src, dst, image = neighbor_list("ijS", atoms, float(cutoff), self_interaction=False)
        positions.append(atoms.positions.copy())
        numbers.append(zs.copy())
        attrs.append(eq.astype(float))
        edges.append(np.stack((src, dst)) + ptr[-1])
        images.append(image)
        batch.append(np.full(len(atoms), member))
        cells.append(atoms.cell.array.copy())
        pbcs.append(atoms.pbc.copy())
        charge, multiplicity = states[member]
        charges.append(charge)
        multiplicities.append(multiplicity)
        ptr.append(ptr[-1] + len(atoms))
    def tensor(value, kind=dtype):
        return torch.as_tensor(np.asarray(value), dtype=kind, device=device)
    result = {
        "positions": tensor(np.concatenate(positions)),
        "numbers": tensor(np.concatenate(numbers), torch.long),
        "node_attrs": tensor(np.concatenate(attrs)),
        "edge_index": tensor(np.concatenate(edges, axis=1), torch.long),
        "unit_shifts": tensor(np.concatenate(images)),
        "batch": tensor(np.concatenate(batch), torch.long),
        "ptr": tensor(ptr, torch.long), "cell": tensor(cells),
        "pbc": tensor(pbcs, torch.bool),
        "head": tensor([head_index] * len(systems), torch.long),
        "total_charge": tensor(charges), "total_spin": tensor(multiplicities),
    }
    result["shifts"] = graph_shifts(result)
    return result


def graph_shifts(data):
    """Cartesian image shifts from integer images and the current live cell."""
    import torch
    sender = data["batch"][data["edge_index"][0]]
    return torch.einsum("ei,eij->ej", data["unit_shifts"], data["cell"][sender])


def _species(value):
    entries = value.detach().cpu().tolist() if hasattr(value, 'detach') else value
    return [int(entry.detach().item()) if hasattr(entry, 'detach') else int(entry)
            for entry in entries]

def validate_lr(lr, lr_cutoff):
    if lr not in LR_METHODS:
        raise ValueError("lr must be auto, simple, dsf, ewald or pme")
    if not np.isfinite(lr_cutoff) or float(lr_cutoff) <= 0:
        raise ValueError("lr_cutoff must be finite and positive")

def _validate_geometry(systems, *, full_pbc=False, min_volume=None):
    if not systems or any(len(a) == 0 for a in systems):
        raise ValueError("at least one nonempty structure is required")
    for atoms in systems:
        if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
            raise ValueError("non-finite positions or cell")
        if atoms.pbc.any():
            if atoms.cell.rank != 3:
                raise ValueError("periodic systems require a full-rank cell")
            if full_pbc and not atoms.pbc.all():
                raise ValueError("periodic systems require full three-dimensional periodicity")
            if min_volume is not None and np.linalg.det(atoms.cell.array) < min_volume:
                raise ValueError(f"periodic systems require a right-handed cell with positive cell volume >= {min_volume:g} Å³")


def _charge(atoms):
    charge = float(atoms.info.get("total_charge", atoms.info.get("charge", atoms.get_initial_charges().sum())))
    if not np.isfinite(charge):
        raise ValueError("total charge must be finite")
    return charge


def _state(atoms):
    charge = _charge(atoms)
    spin = float(atoms.info.get("mult", atoms.info.get("multiplicity", 1)))
    if not np.isfinite(spin):
        raise ValueError("electronic state must be finite")
    if spin < 1 or not spin.is_integer():
        raise ValueError("multiplicity must be a positive integer")
    return charge, spin

def _elements(atoms, supported):
    if supported is not None:
        unsupported = set(map(int, atoms.numbers)) - set(map(int, supported))
        if unsupported:
            raise ValueError(f"unsupported atomic numbers: {sorted(unsupported)}")

def prepare_ani(systems, *, device="cpu", dtype=None, supported_elements=None):
    import torch
    dtype = torch.float32 if dtype is None else dtype
    _validate_geometry(systems)
    size, count = max(map(len, systems)), len(systems)
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    numbers_np = np.full((count, size), -1, dtype=np.int64)
    positions_np = np.zeros((count, size, 3), dtype=np_dtype)
    cells_np = np.zeros((count, 3, 3), dtype=np_dtype)
    pbc_np = np.zeros((count, 3), dtype=bool)
    for i, atoms in enumerate(systems):
        charge, spin = _state(atoms)
        if charge != 0 or any(float(atoms.info[k]) != 0 for k in ("charge", "total_charge") if k in atoms.info):
            raise ValueError("ANI recipes support neutral systems only")
        if spin != 1 or any(float(atoms.info[k]) != 1 for k in ("mult", "multiplicity") if k in atoms.info):
            raise ValueError("ANI has no multiplicity conditioning; multiplicity must be 1")
        _elements(atoms, supported_elements)
        na = len(atoms)
        numbers_np[i, :na] = atoms.numbers
        positions_np[i, :na] = atoms.positions
        cells_np[i] = atoms.cell.array
        pbc_np[i] = atoms.pbc
    numbers = torch.from_numpy(numbers_np).to(device=device, dtype=torch.long)
    positions = torch.from_numpy(positions_np).to(device=device, dtype=dtype)
    result = {"numbers": numbers, "positions": positions,
              "total_charge": torch.zeros(count, dtype=dtype, device=device),
              "multiplicity": torch.ones(count, dtype=torch.long, device=device)}
    if bool(pbc_np.any()):
        result.update(
            cell=torch.from_numpy(cells_np).to(device=device, dtype=dtype),
            pbc=torch.from_numpy(pbc_np).to(device=device, dtype=torch.bool),
        )
    return result

def prepare_aimnet(systems, *, device="cpu", dtype=None, supported_species=None,
                   charge_channels=1, supports_charged=True, boundary_domain="both",
                   lr="auto", lr_cutoff=15.0, cutoff=5.2, d3_cutoff=None):
    import torch
    dtype = torch.float32 if dtype is None else dtype
    _validate_geometry(systems)
    validate_lr(lr, lr_cutoff)
    charges, mults = [], []
    for atoms in systems:
        periodic = bool(atoms.pbc.any())
        if periodic and not atoms.pbc.all():
            raise ValueError("AIMNet2 periodic systems require full three-dimensional periodicity")
        if boundary_domain == "periodic-only" and not atoms.pbc.all():
            raise ValueError("AIMNet2 Ewald/PME requires full three-dimensional periodicity")
        if boundary_domain == "nonperiodic-only" and periodic:
            raise ValueError("AIMNet2 simple Coulomb requires nonperiodic systems")
        if lr == "simple" and periodic:
            raise ValueError("simple Coulomb requires nonperiodic systems")
        if lr in ("ewald", "pme") and not atoms.pbc.all():
            raise ValueError(f"{lr.upper() if lr == 'pme' else 'Ewald'} requires full three-dimensional periodicity")
        charge, spin = _state(atoms)
        if not supports_charged and charge != 0:
            raise ValueError("AIMNet2 RXN checkpoint supports neutral systems only")
        if charge_channels != 2 and spin != 1:
            raise ValueError("multiplicity conditioning requires an AIMNet2 NSE checkpoint")
        _elements(atoms, supported_species)
        charges.append(charge)
        mults.append(spin)
    periodic = any(a.pbc.any() for a in systems)
    if len(systems) > 1 and periodic:
        raise NotImplementedError("AIMNet2 native batches require nonperiodic systems")
    result = {"charge": torch.tensor(charges, dtype=dtype, device=device),
              "mult": torch.tensor(mults, dtype=dtype, device=device)}
    if not periodic:
        lengths = [len(a) for a in systems]
        width = max(lengths)
        np_dtype = np.float32 if dtype == torch.float32 else np.float64
        if len(systems) == 1:
            coord_np = np.asarray(systems[0].positions, dtype=np_dtype)[None, :, :]
            numbers_np = np.asarray(systems[0].numbers, dtype=np.int64)[None, :]
        elif min(lengths) == width:
            coord_np = np.stack([a.positions for a in systems], axis=0).astype(np_dtype, copy=False)
            numbers_np = np.stack([a.numbers for a in systems], axis=0).astype(np.int64, copy=False)
        else:
            coord_np = np.zeros((len(systems), width, 3), dtype=np_dtype)
            numbers_np = np.zeros((len(systems), width), dtype=np.int64)
            for i, atoms in enumerate(systems):
                na = lengths[i]
                coord_np[i, :na] = atoms.positions
                numbers_np[i, :na] = atoms.numbers
        coord = torch.from_numpy(np.ascontiguousarray(coord_np)).to(device=device, dtype=dtype)
        numbers = torch.from_numpy(np.ascontiguousarray(numbers_np)).to(device=device, dtype=torch.long)
        result.update(coord=coord, numbers=numbers)
        return result
    # Neighbor membership is setup state. Integer image coefficients remain
    # separate from the live cell used by the native distance expressions.
    atoms = systems[0]
    coord = torch.as_tensor(atoms.positions, dtype=dtype, device=device)
    numbers = torch.as_tensor(atoms.numbers, dtype=torch.long, device=device)
    cell = torch.as_tensor(atoms.cell.array, dtype=dtype, device=device)
    result.update(coord=torch.cat((coord, coord.new_zeros((1, 3)))),
                  numbers=torch.cat((numbers, numbers.new_zeros(1))), cell=cell,
                  mol_idx=torch.zeros(len(atoms) + 1, dtype=torch.long, device=device))
    cutoffs = [("", cutoff), ("_lr", lr_cutoff)]
    if d3_cutoff is not None:
        cutoffs.append(("_dftd3", d3_cutoff))
    for _, radius in cutoffs:
        if not np.isfinite(radius) or float(radius) <= 0:
            raise ValueError("AIMNet2 neighbor cutoffs must be finite and positive")
    nb_map = make_neighbors_multi(coord, cell, [float(r) for _, r in cutoffs], cell_np=atoms.cell.array)
    for suffix, radius in cutoffs:
        result["nbmat" + suffix], result["shifts" + suffix] = nb_map[float(radius)]
    return result

def prepare_nequip(systems, atomic_numbers, cutoff, *, device="cpu", dtype=None, input_fields):
    import torch
    dtype = torch.float32 if dtype is None else dtype
    _validate_geometry(systems)
    states = [_state(atoms) for atoms in systems]
    if any(q != 0 or spin != 1 for q, spin in states):
        raise ValueError("this model has no charge/multiplicity conditioning; require Q=0, M=1")
    graph = prepare_graphs(systems, atomic_numbers, cutoff, device=device, dtype=dtype, states=states)
    atom_types = graph['node_attrs'].argmax(dim=-1)
    data = {'pos': graph['positions'], 'edge_index': graph['edge_index'],
            'batch': graph['batch']}
    if 'num_atoms' in input_fields:
        data.update(atom_types=atom_types, num_atoms=graph['ptr'][1:] - graph['ptr'][:-1])
    else:
        data.update(atom_types=atom_types[:, None], ptr=graph['ptr'])
    if bool(graph['pbc'].any()):
        data.update(cell=graph['cell'], edge_cell_shift=graph['unit_shifts'])
    return data


def prepare_mace(systems, atomic_numbers, cutoff, *, device="cpu", dtype=None,
                 head_index=0, state_names=(), state_offsets=(), state_classes=(), unconditioned=True,
                 full_pbc=False, min_volume=None):
    import torch
    dtype = torch.float32 if dtype is None else dtype
    _validate_geometry(systems, full_pbc=full_pbc, min_volume=min_volume)
    states = [_state(atoms) for atoms in systems]
    if unconditioned and any(q != 0 or spin != 1 for q, spin in states):
        raise ValueError("this model has no charge/multiplicity conditioning; require Q=0, M=1")
    data = prepare_graphs(systems, atomic_numbers, cutoff, device=device, dtype=dtype,
                          head_index=head_index, states=states)
    for name, offset, classes in zip(state_names, state_offsets, state_classes):
        value = data[name]
        if bool(value.ne(value.round()).any()):
            raise ValueError(f"{name} must be an integer for categorical conditioning")
        if bool(((value + offset < 0) | (value + offset >= classes)).any()):
            raise ValueError(f"{name} lies outside the native embedding table")
    return data

def _field_inputs(atoms):
    field = np.asarray(atoms.arrays.get("external_field", atoms.info.get("external_field", np.zeros((len(atoms), 3)))))
    if field.shape == (3,):
        field = np.broadcast_to(field, (len(atoms), 3)).copy()
    if field.shape != (len(atoms), 3):
        raise ValueError("external_field must have shape [3] or [N,3]")
    potential = np.asarray(atoms.arrays.get("external_potential", atoms.info.get("external_potential", np.zeros((len(atoms), 1)))))
    if potential.ndim == 0:
        potential = np.full((len(atoms), 1), potential)
    if potential.shape == (len(atoms),):
        potential = potential[:, None]
    if potential.shape != (len(atoms), 1):
        raise ValueError("external_potential must have shape [N] or [N,1]")
    if not np.isfinite(field).all() or not np.isfinite(potential).all():
        raise ValueError("external field and potential must be finite")
    return field, potential

def prepare_polar(systems, atomic_numbers, cutoff, *, device="cpu", dtype=None):
    import torch
    dtype = torch.float32 if dtype is None else dtype
    data = prepare_mace(systems, atomic_numbers, cutoff, device=device, dtype=dtype,
                        unconditioned=False, min_volume=1e-6)
    if not bool(torch.all(data["pbc"] == data["pbc"][0])):
        raise ValueError("POLAR batches must group structures by the same boundary policy")
    fields, potentials = zip(*(_field_inputs(atoms) for atoms in systems))
    data["external_field"] = torch.as_tensor(np.concatenate(fields), dtype=dtype, device=device)
    data["external_potential"] = torch.as_tensor(np.concatenate(potentials), dtype=dtype, device=device)
    return data
