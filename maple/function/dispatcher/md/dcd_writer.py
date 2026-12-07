"""CHARMM/NAMD-compatible DCD binary trajectory writer."""
from pathlib import Path
import struct

import numpy as np
from ase import Atoms

_DCD_HEADER_SIZE = 84
_DCD_CORD_MAGIC = b"CORD"
_CHARMM_VERSION = 24
_AKMA_TO_FS = 48.88821291
# Byte offsets in the 84-byte header payload (CHARMM ICNTRL words, as read by VMD's dcdplugin
# and MDAnalysis/mdtraj): word k sits at 4*k because "CORD" occupies word 0.
_OFF_NSET, _OFF_ISTART, _OFF_NSAVC, _OFF_NSTEP = 4, 8, 12, 16
_OFF_NAMNF, _OFF_DELTA, _OFF_QCRYS, _OFF_VERSION = 36, 40, 44, 80


class DCDWriter:
    def __init__(self, path: str | Path, natoms: int, timestep: float = 1.0, is_periodic: bool = False, first_step: int = 0,
                 save_interval: int = 1):
        self.path = Path(path)
        self.natoms = natoms
        self.timestep = float(timestep)
        self.is_periodic = bool(is_periodic)
        self.first_step = int(first_step)
        # NSAVC: MD steps between stored frames. ISTART: step of the first stored frame, so readers
        # give frame k the time (ISTART + k*NSAVC) * DELTA. ISTART is finalized by the first frame.
        self.save_interval = max(1, int(save_interval))
        self.istart = (self.first_step // self.save_interval + 1) * self.save_interval  # next step on the save grid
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
        hdr = bytearray(_DCD_HEADER_SIZE)
        hdr[0:4] = _DCD_CORD_MAGIC
        struct.pack_into("<4i", hdr, _OFF_NSET, self._nframes, self.istart, self.save_interval, self._nsteps)
        struct.pack_into("<i", hdr, _OFF_NAMNF, 0)
        struct.pack_into("<f", hdr, _OFF_DELTA, self.timestep / _AKMA_TO_FS)
        struct.pack_into("<i", hdr, _OFF_QCRYS, 1 if self.is_periodic else 0)
        struct.pack_into("<i", hdr, _OFF_VERSION, _CHARMM_VERSION)
        self._write_record(bytes(hdr))
        t1 = f"MAPLE MD trajectory: {self.path.name}".encode("ascii", errors="replace")[:80].ljust(80, b" ")
        t2 = b"Created by MAPLE MD module".ljust(80, b" ")
        self._write_record(struct.pack("<i", 2) + t1 + t2)
        self._write_record(struct.pack("<i", self.natoms))

    def write_frame(self, atoms: Atoms, step: int = None):
        self._nsteps = step if step is not None else self._nsteps + 1
        if self._nframes == 0:
            self.istart = int(self._nsteps)
        pos = atoms.get_positions()
        if pos.shape != (self.natoms, 3):
            raise ValueError(f"Atom count mismatch: expected {self.natoms}, got {pos.shape[0]}")
        if self.is_periodic:
            if any(atoms.pbc):
                cp = atoms.cell.cellpar()
                cell = np.array([
                    cp[0], np.cos(np.radians(cp[5])), cp[1],
                    np.cos(np.radians(cp[4])), np.cos(np.radians(cp[3])), cp[2],
                ], dtype=np.float64)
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
        # File offset = 4-byte record marker + header payload offset.
        self._file.seek(4 + _OFF_NSET)
        self._file.write(struct.pack("<2i", self._nframes, self.istart))
        self._file.seek(4 + _OFF_NSTEP)
        self._file.write(struct.pack("<i", self._nsteps))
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
            if marker != _DCD_HEADER_SIZE:
                raise ValueError(f"Invalid DCD file: expected header marker {_DCD_HEADER_SIZE}, got {marker}")
            hdr_bytes = f.read(_DCD_HEADER_SIZE)
            end_m = f.read(4)
            if len(hdr_bytes) != _DCD_HEADER_SIZE or len(end_m) != 4:
                raise ValueError("Invalid DCD file: incomplete header")
            if struct.unpack("<i", end_m)[0] != _DCD_HEADER_SIZE:
                raise ValueError("Invalid DCD file: header end marker mismatch")
            if hdr_bytes[0:4] != _DCD_CORD_MAGIC:
                raise ValueError("Invalid DCD file: missing CORD magic header")
            _nset, istart, nsavc, nsteps = struct.unpack_from("<4i", hdr_bytes, _OFF_NSET)
            if struct.unpack_from("<i", hdr_bytes, _OFF_NAMNF)[0] != 0:
                raise ValueError("Cannot append to this DCD file: NAMNF != 0 (a fixed-atom DCD, or a header from a "
                                 "MAPLE build that wrote DELTA in the NAMNF word); start a new trajectory file.")
            delta_akma = struct.unpack_from("<f", hdr_bytes, _OFF_DELTA)[0]
            timestep = float(delta_akma) * _AKMA_TO_FS
            is_periodic = bool(struct.unpack_from("<i", hdr_bytes, _OFF_QCRYS)[0])
            t_len_b = f.read(4)
            if len(t_len_b) != 4:
                raise ValueError("Invalid DCD file: missing title record")
            t_len = struct.unpack("<i", t_len_b)[0]
            f.seek(t_len, 1)
            if struct.unpack("<i", f.read(4))[0] != t_len:
                raise ValueError("Invalid DCD file: title end marker mismatch")
            n_m1, natoms, n_m2 = struct.unpack("<3i", f.read(12))
            if n_m1 != 4 or n_m2 != 4 or natoms <= 0:
                raise ValueError("Invalid DCD file: malformed atom count record")
            data_offset = f.tell()
            f.seek(0, 2)
            frame_size = (56 if is_periodic else 0) + 3 * (8 + natoms * 4)
            nframes = (f.tell() - data_offset) // frame_size
        inst = cls.__new__(cls)
        inst.path, inst.natoms, inst.timestep = path, natoms, timestep
        inst.is_periodic, inst.save_interval, inst.istart = is_periodic, max(1, nsavc), istart
        inst.first_step = istart - inst.save_interval
        inst._nframes = nframes
        inst._nsteps = max(nsteps, nframes)
        inst._file = open(path, "ab")
        return inst

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
