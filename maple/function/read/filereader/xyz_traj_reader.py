# xyz_traj_reader.py
from typing import List, Optional
import numpy as np
from ase import Atoms

from maple.function.utility import Molecules
from .xyz_reader import (
    _COORD_RE,
    _apply_xyz_metadata,
    _case_insensitive_lookup,
    _parse_cell_and_pbc,
    _parse_charge_mult,
    _parse_pbc_tokens,
    _resolve_xyz_path,
)


def _parse_charge_mult_traj(input_str: str):
    return _parse_charge_mult(input_str, keyword="XYZTRAJ")


class XYZTrajReader:
    """Multi-frame XYZ trajectory reader with optional charge/multiplicity and cell metadata."""

    def __new__(cls, file_path: str, charge: Optional[int] = None, mult: Optional[int] = None, base_dir: Optional[str] = None) -> Molecules:
        if charge is None and mult is None:
            file_path, charge, mult = _parse_charge_mult_traj(file_path)
        resolved = _resolve_xyz_path(file_path, base_dir, "XYZ trajectory file")
        atoms_list = cls._read_all_frames(resolved, charge, mult)
        if not atoms_list:
            raise ValueError(f"No valid frames found in trajectory file: {resolved}")
        return Molecules(atoms_list)

    @staticmethod
    def _read_all_frames(file_path: str, charge: Optional[int], mult: Optional[int]) -> List[Atoms]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.rstrip("\r\n") for ln in f.readlines()]

        frames: List[Atoms] = []
        idx = 0
        while idx < len(lines):
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx >= len(lines):
                break
            try:
                natoms = int(lines[idx].strip())
                idx += 1
            except (ValueError, IndexError):
                idx += 1
                continue
            if idx >= len(lines):
                break
            frame_cell, frame_pbc = _parse_cell_and_pbc(lines[idx])
            idx += 1

            elements: List[str] = []
            coords: List[List[float]] = []
            while idx < len(lines) and len(elements) < natoms:
                ln = lines[idx]
                idx += 1
                if not ln.strip():
                    continue
                m = _COORD_RE.match(ln)
                if m:
                    elements.append(m.group(1))
                    coords.append([float(m.group(2)), float(m.group(3)), float(m.group(4))])

            if len(elements) == natoms and natoms > 0:
                atoms = Atoms(symbols=elements, positions=np.array(coords, dtype=np.float64))
                frames.append(_apply_xyz_metadata(atoms, frame_cell, frame_pbc, charge, mult))
        return frames
