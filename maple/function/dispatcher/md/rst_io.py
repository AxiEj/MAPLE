"""Restart (RST) checkpoint file I/O for MD simulations."""
import json
from pathlib import Path

import numpy as np

RST_HEADER = "MAPLE_RST_V1"


def get_rng_state_hex(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state, sort_keys=True).encode().hex()


def restore_rng_from_hex(rng: np.random.Generator, hex_str: str) -> None:
    rng.bit_generator.state = json.loads(bytes.fromhex(hex_str).decode())


def write_rst(path, atoms, velocities, step, timestep, ensemble, energy, rng_state=None, velocity_representation=None):
    path = Path(path)
    expected = (len(atoms), 3)
    if np.shape(velocities) != expected:
        raise ValueError(f"Velocities must have shape {expected}, got {np.shape(velocities)}")
    lines = [
        f"{RST_HEADER}\n",
        f"natoms = {len(atoms)}\n",
        f"step = {step}\n",
        f"time = {step * timestep:.10f}\n",
        f"ensemble = {ensemble}\n",
        f"timestep = {timestep:.10f}\n",
        f"energy = {energy:.10f}\n",
    ]
    if velocity_representation is not None:
        lines.append(f"velocity_representation = {velocity_representation}\n")
    if rng_state is not None:
        lines.append(f"rng_state = {rng_state}\n")
    if any(atoms.pbc):
        c = atoms.cell.cellpar()
        lines.append(f"cell = {c[0]:.10f} {c[1]:.10f} {c[2]:.10f} {c[3]:.10f} {c[4]:.10f} {c[5]:.10f}\n")
        lines.append(f"pbc = {' '.join('T' if fl else 'F' for fl in atoms.pbc)}\n")
    for sym, pos, vel in zip(atoms.get_chemical_symbols(), atoms.get_positions(), velocities):
        lines.append(f"{sym:<2s} {pos[0]: .10f} {pos[1]: .10f} {pos[2]: .10f} {vel[0]: .10e} {vel[1]: .10e} {vel[2]: .10e}\n")
    lines.append("END_RST\n")
    path.write_text("".join(lines))


def read_rst(path):
    path = Path(path)
    lines = path.read_text().splitlines()
    if not lines or lines[0].strip() != RST_HEADER:
        raise ValueError(f"Not a valid MAPLE RST file: {path}")
    if lines[-1].strip() != "END_RST":
        raise ValueError(f"Missing END_RST in {path}")
    header, atom_lines = {}, []
    for line in lines[1:-1]:
        if "=" in line:
            k, v = line.split("=", 1)
            header[k.strip()] = v.strip()
        elif line.strip():
            atom_lines.append(line)
    missing = [f for f in ("natoms", "step", "time", "ensemble", "timestep", "energy") if f not in header]
    if missing:
        raise ValueError(f"Missing required RST header fields: {', '.join(missing)}")
    natoms = int(header["natoms"])
    if len(atom_lines) != natoms:
        raise ValueError(f"Atom count mismatch inside RST file: expected {natoms}, found {len(atom_lines)}")
    symbols, positions, velocities = [], [], []
    for idx, line in enumerate(atom_lines, 1):
        parts = line.split()
        if len(parts) != 7:
            raise ValueError(f"Invalid atom line {idx} in {path}: {line!r}")
        symbols.append(parts[0])
        positions.append([float(x) for x in parts[1:4]])
        velocities.append([float(x) for x in parts[4:7]])
    cell = [float(x) for x in header["cell"].split()] if "cell" in header else None
    if cell is not None and len(cell) != 6:
        raise ValueError(f"Invalid cell line in {path}")
    pbc = [fl == "T" for fl in header["pbc"].split()] if "pbc" in header else None
    if pbc is not None and len(pbc) != 3:
        raise ValueError(f"Invalid pbc line in {path}")
    return {
        "natoms": natoms, "step": int(header["step"]), "time": float(header["time"]),
        "ensemble": header["ensemble"], "timestep": float(header["timestep"]),
        "energy": float(header["energy"]), "rng_state": header.get("rng_state"),
        "velocity_representation": header.get("velocity_representation", "standard"),
        "symbols": symbols, "positions": np.array(positions), "velocities": np.array(velocities),
        "cell": cell, "pbc": pbc,
    }


def rotate_rst_checkpoint(rst_path, rst_prev_path, atoms, velocities, step, timestep, ensemble, energy, rng_state=None, velocity_representation=None):
    rst_path, rst_prev_path = Path(rst_path), Path(rst_prev_path)
    if rst_path.exists() and rst_path.stat().st_size > 0:
        if rst_prev_path.exists():
            rst_prev_path.unlink()
        rst_path.replace(rst_prev_path)
    write_rst(rst_path, atoms=atoms, velocities=velocities, step=step, timestep=timestep, ensemble=ensemble, energy=energy, rng_state=rng_state, velocity_representation=velocity_representation)
