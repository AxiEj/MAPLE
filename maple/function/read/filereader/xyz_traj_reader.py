from typing import List, Optional

from ase import Atoms
import numpy as np

from maple.function.utility import Molecules
from .xyz_reader import (
    _COORD_RE,
    _case_insensitive_lookup,
    _parse_cell_and_pbc as _parse_cell_and_pbc_impl,
    _parse_charge_mult,
    _parse_pbc_tokens as _parse_pbc_tokens_impl,
    _resolve_xyz_path,
)


def _parse_pbc_tokens(pbc_str: str) -> Optional[List[bool]]:
    return _parse_pbc_tokens_impl(pbc_str, strict=False)


def _parse_cell_and_pbc(comment_line: str):
    return _parse_cell_and_pbc_impl(comment_line, strict=False)


def _parse_charge_mult_traj(input_str: str):
    return _parse_charge_mult(input_str, "XYZTRAJ")


class XYZTrajReader:
    """Multi-frame XYZ trajectory file reader returning Molecules."""

    def __new__(cls, file_path: str, charge: Optional[int] = None, mult: Optional[int] = None,
                base_dir: Optional[str] = None) -> Molecules:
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
        frames, idx = [], 0
        while idx < len(lines):
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx >= len(lines):
                break
            try:
                natoms = int(lines[idx].strip()); idx += 1
            except (ValueError, IndexError):
                idx += 1; continue
            if idx >= len(lines):
                break
            frame_cell, frame_pbc = _parse_cell_and_pbc(lines[idx]); idx += 1
            elements, coords, read = [], [], 0
            while idx < len(lines) and read < natoms:
                ln = lines[idx]; idx += 1
                if not ln.strip():
                    continue
                m = _COORD_RE.match(ln)
                if m:
                    elements.append(m.group(1))
                    coords.append([float(m.group(i)) for i in range(2, 5)])
                    read += 1
            if read == natoms and natoms > 0:
                atoms = Atoms(symbols=elements, positions=np.array(coords, dtype=np.float64))
                if frame_cell is not None:
                    atoms.set_cell(frame_cell)
                    atoms.set_pbc(frame_pbc if frame_pbc is not None else True)
                if charge is not None:
                    atoms.info["charge"] = charge
                if mult is not None:
                    atoms.info["mult"], atoms.info["spin"] = mult, (mult - 1) / 2
                frames.append(atoms)
        return frames
