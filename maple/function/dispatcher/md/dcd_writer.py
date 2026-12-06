"""CHARMM/NAMD-compatible DCD binary trajectory writer."""
from pathlib import Path
import struct

import numpy as np
from ase import Atoms

_DCD_HEADER_SIZE = 84
_DCD_TITLE_BLOCK_SIZE = 160
_DCD_NATOM_BLOCK_SIZE = 4
_DCD_CORD_MAGIC = 84
_CHARMM_VERSION = 24
_REC_MARKER_SIZE = 4


class DCDWriter:
    def __init__(self, path: str | Path, natoms: int, timestep: float = 1.0, is_periodic: bool = False, first_step: int = 0):
        self.path = Path(path)
        self.natoms = natoms
        self.timestep = timestep
        self.is_periodic = is_periodic
        self.first_step = first_step
        self._nframes = 0
        self._nsteps = 0
        self._file = open(self.path, "wb")
        self._write_header()

    def _write_record(self, data: bytes):
        marker = struct.pack("<i", len(data))
        self._file.write(marker)
        self._file.write(data)
        self._file.write(marker)

    def _write_header(self):
        hdr = np.zeros(21, dtype=np.int32)
        hdr[0], hdr[2], hdr[3], hdr[6] = 84, 1, 1, self.natoms
        hdr[9] = int(round(self.timestep / 1000.0))
        hdr[20] = 24
        self._write_record(hdr.tobytes())
        t1 = f"MAPLE MD trajectory: {self.path.name}".encode("ascii")[:80].ljust(80, b"\x00")
        t2 = b"Created by MAPLE MD module".ljust(80, b"\x00")
        self._write_record(t1 + t2)
        self._write_record(struct.pack("<i", self.natoms))

    def write_frame(self, atoms: Atoms, step: int = None):
        self._nsteps = step if step is not None else self._nsteps + 1
        pos = atoms.get_positions()
        if pos.shape != (self.natoms, 3):
            raise ValueError(f"Atom count mismatch: expected {self.natoms}, got {pos.shape[0]}")
        if self.is_periodic and any(atoms.pbc):
            cp = atoms.cell.cellpar()
            cell = np.array([cp[0], cp[5], cp[1], cp[4], cp[3], cp[2]], dtype=np.float64)
        else:
            cell = np.zeros(6, dtype=np.float64)
        self._write_record(cell.tobytes())
        for axis in range(3):
            self._write_record(pos[:, axis].astype(np.float32).tobytes())
        self._nframes += 1

    def close(self):
        if self._file is None:
            return
        if "a" in getattr(self._file, "mode", ""):
            self._file.close()
            self._file = open(self.path, "r+b")
        self._file.seek(4 + 2 * 4)
        self._file.write(struct.pack("<i", self._nframes))
        self._file.close()
        self._file = None

    @classmethod
    def open_for_append(cls, path: str | Path) -> "DCDWriter":
        path = Path(path)
        if not path.exists():
            raise ValueError(f"DCD file does not exist: {path}")
        with open(path, "rb") as f:
            m = f.read(4)
            if len(m) != 4:
                raise ValueError("Invalid DCD file: too short")
            marker = struct.unpack("<i", m)[0]
            if marker != 84:
                raise ValueError(f"Invalid DCD file: expected header marker 84, got {marker}")
            hdr_bytes = f.read(84)
            end_m = f.read(4)
            if len(hdr_bytes) != 84 or len(end_m) != 4:
                raise ValueError("Invalid DCD file: incomplete header")
            if struct.unpack("<i", end_m)[0] != 84:
                raise ValueError("Invalid DCD file: header end marker mismatch")
            hdr = np.frombuffer(hdr_bytes, dtype=np.int32)
            if hdr[0] != 84:
                raise ValueError("Invalid DCD file: missing CORD magic number at position 0")
            natoms, timestep = int(hdr[6]), float(hdr[9]) * 1000.0
            f.seek(4 + 160 + 4 + 4, 1)
            natoms_check = struct.unpack("<i", f.read(4))[0]
            if natoms != natoms_check:
                raise ValueError(f"DCD header inconsistency: {natoms} != {natoms_check}")
            f.seek(0, 2)
            frame_size = 56 + 3 * (8 + natoms * 4)
            nframes = (f.tell() - (92 + 168 + 12)) // frame_size
        inst = cls.__new__(cls)
        inst.path, inst.natoms, inst.timestep = path, natoms, timestep
        inst.is_periodic, inst.first_step = True, 0
        inst._nframes = inst._nsteps = nframes
        inst._file = open(path, "ab")
        return inst

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
