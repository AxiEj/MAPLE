"""Non-periodic explicit-solvent cluster builder from orthorhombic PDB bulk templates."""
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence
import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers, covalent_radii, vdw_radii
from scipy.spatial import cKDTree

DATA_DIR = Path(__file__).with_name("data")
AVOGADRO = 6.02214076e23
ANGSTROM3_PER_ML = 1.0e24
WATER_MOLAR_MASS_G_MOL = 18.01528
DEFAULT_VDW_SCALE = 0.57
DEFAULT_VDW_FALLBACK_RADIUS = 1.05
DEFAULT_TEMPLATE_DENSITY_TOLERANCE = 0.20
CUSTOM_TEMPLATE_DENSITY_TOLERANCE = 0.05
CUSTOM_TEMPLATE_BOND_SCALE = 1.25
CUSTOM_TEMPLATE_BOND_TOLERANCE = 0.10
MIN_FINAL_TARGET_RATIO = 0.80

SOLVENT_DENSITY_G_ML = {
    "water": 1.0, "methanol": 0.7918, "ethanol": 0.7893, "propanol": 0.8035,
    "isopropanol": 0.7809, "butanol": 0.8095, "acetonitrile": 0.7857, "acetone": 0.7845,
    "dimethylsulfoxide": 1.1004, "dimethylformamide": 0.9445, "dimethylacetamide": 0.9366,
    "chloroform": 1.4892, "methylenechloride": 1.3266, "dichloroethane": 1.2530,
    "carbontet": 1.5940, "tetrahydrofuran": 0.8833, "ether": 0.7134, "ethylacetate": 0.9006,
    "toluene": 0.8669, "benzene": 0.8765, "xylene": 0.8600, "pyridine": 0.9819,
    "aniline": 1.0217, "nitrobenzene": 1.1990, "nitromethane": 1.1371, "aceticacid": 1.0446,
    "hexane": 0.6606, "heptane": 0.6795, "octane": 0.7025, "cyclohexane": 0.7781,
}
_TWO_CHAR_ELEMENTS = {
    "CL", "BR", "NA", "MG", "AL", "SI", "CA", "FE", "ZN", "CU",
    "MN", "CO", "NI", "LI", "BE", "NE", "AR", "KR", "XE", "HE",
}


@dataclass(frozen=True)
class SolventTemplate:
    coords: np.ndarray
    symbols: np.ndarray
    atom_names: np.ndarray
    residue_names: np.ndarray
    residue_ids: np.ndarray
    groups: list[list[int]]
    cryst1_cellpar: Optional[tuple[float, float, float, float, float, float]] = None


@dataclass(frozen=True)
class TemplateMetrics:
    period: np.ndarray
    molar_mass_g_mol: float
    density_g_ml: float


def _element_from_pdb_line(line: str) -> str:
    elem = line[76:78].strip() if len(line) >= 78 else ""
    if elem:
        return elem[0].upper() + elem[1:].lower()
    atom_name = line[12:16].strip()
    letters = "".join(ch for ch in atom_name if ch.isalpha())
    if not letters:
        return atom_name[:1].upper()
    if len(letters) >= 2 and letters[:2].upper() in _TWO_CHAR_ELEMENTS:
        return letters[0].upper() + letters[1].lower()
    return letters[0].upper()


def _parse_atom_coords(line: str) -> tuple[float, float, float]:
    try:
        return float(line[30:38]), float(line[38:46]), float(line[46:54])
    except ValueError:
        parts = line.split()
        if len(parts) < 8:
            raise
        return float(parts[5]), float(parts[6]), float(parts[7])


def _parse_residue_key(line: str, ter_index: int) -> tuple:
    key = (
        line[21:22].strip() if len(line) >= 22 else "",
        line[22:26].strip() if len(line) >= 26 else "",
        line[26:27].strip() if len(line) >= 27 else "",
        line[17:20].strip() if len(line) >= 20 else "",
    )
    return key if any(key) else ("TER", ter_index)


def _parse_cryst1(line: str) -> Optional[tuple[float, float, float, float, float, float]]:
    parts = line.split()
    if len(parts) < 7:
        return None
    try:
        return tuple(float(parts[i]) for i in range(1, 7))
    except ValueError:
        return None


def _orthorhombic_period_from_cryst1(cellpar) -> Optional[np.ndarray]:
    if cellpar is None:
        return None
    a, b, c, alpha, beta, gamma = cellpar
    if not (a > 0 and b > 0 and c > 0 and all(abs(ang - 90.0) < 1.0 for ang in (alpha, beta, gamma))):
        return None
    return np.asarray([a, b, c], dtype=np.float64)


def parse_pdb_template(pdbfile: str | os.PathLike[str]) -> SolventTemplate:
    """Parse a pure-solvent PDB template, grouping one molecule per residue."""
    coords, symbols, atom_names, res_names, res_ids, groups = [], [], [], [], [], []
    res_to_group: dict[tuple, int] = {}
    cryst1_cellpar, ter_index = None, 0
    with open(pdbfile, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("CRYST1"):
                cryst1_cellpar = _parse_cryst1(line)
            elif line.startswith(("ATOM", "HETATM")):
                key = _parse_residue_key(line, ter_index)
                gid = res_to_group.setdefault(key, len(groups))
                if gid == len(groups):
                    groups.append([])
                coords.append(list(_parse_atom_coords(line)))
                symbols.append(_element_from_pdb_line(line))
                atom_names.append(line[12:16].strip())
                res_names.append(line[17:20].strip())
                groups[gid].append(len(coords) - 1)
                res_ids.append(gid)
            elif line.startswith("TER"):
                ter_index += 1
    if not coords:
        raise ValueError(f"No ATOM/HETATM records found in solvent template: {pdbfile}")
    return SolventTemplate(
        coords=np.asarray(coords, dtype=np.float64),
        symbols=np.asarray(symbols, dtype=object),
        atom_names=np.asarray(atom_names, dtype=object),
        residue_names=np.asarray(res_names, dtype=object),
        residue_ids=np.asarray(res_ids, dtype=np.int64),
        groups=groups,
        cryst1_cellpar=cryst1_cellpar,
    )


def _unwrap_template_molecules(template: SolventTemplate) -> SolventTemplate:
    period = _orthorhombic_period_from_cryst1(template.cryst1_cellpar)
    if period is None:
        return template
    coords = template.coords.copy()
    for group in template.groups:
        if len(group) >= 2:
            anchor = coords[group[0]]
            deltas = coords[group[1:]] - anchor
            coords[group[1:]] = anchor + deltas - period * np.round(deltas / period)
    return SolventTemplate(
        coords=coords, symbols=template.symbols, atom_names=template.atom_names,
        residue_names=template.residue_names, residue_ids=template.residue_ids,
        groups=template.groups, cryst1_cellpar=template.cryst1_cellpar,
    )


def parse_pdb_residue_groups(pdbfile):
    t = parse_pdb_template(pdbfile)
    return t.coords, t.symbols, t.groups


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lo = value.lower()
        if lo in {"true", "yes", "1"}:
            return True
        if lo in {"false", "no", "0"}:
            return False
    raise ValueError(f"Expected boolean value, got {value!r}.")


def _uniform_quaternion_rotation(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    qx, qy = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2), math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    qz, qw = math.sqrt(u1) * math.sin(2.0 * math.pi * u3), math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def _atomic_number(symbol: str) -> int:
    z = atomic_numbers.get(str(symbol), 0)
    if z <= 0:
        raise ValueError(f"Unknown element symbol in solvent template: {symbol!r}")
    return z


def _molecular_weight(symbols: Sequence[str]) -> float:
    return sum(float(atomic_masses[_atomic_number(s)]) for s in symbols)


def _formula(symbols: Sequence[str]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(Counter(str(s) for s in symbols).items()))


def _format_formula(formula: Sequence[tuple[str, int]]) -> str:
    return "".join(f"{sym}{cnt if cnt != 1 else ''}" for sym, cnt in formula)


def _is_single_covalent_component(coords: np.ndarray, symbols: Sequence[str]) -> bool:
    natoms = len(symbols)
    if natoms <= 1:
        return True
    radii = np.empty(natoms, dtype=np.float64)
    for k, s in enumerate(symbols):
        r = float(covalent_radii[_atomic_number(s)])
        if not math.isfinite(r) or r <= 0:
            raise ValueError(f"No covalent radius for solvent template element: {s!r}")
        radii[k] = r
    adj: list[list[int]] = [[] for _ in range(natoms)]
    for i in range(natoms - 1):
        dists = np.linalg.norm(coords[i + 1:] - coords[i], axis=1)
        cuts = (radii[i] + radii[i + 1:]) * CUSTOM_TEMPLATE_BOND_SCALE + CUSTOM_TEMPLATE_BOND_TOLERANCE
        for j in (np.where(dists <= cuts)[0] + i + 1).tolist():
            adj[i].append(j); adj[j].append(i)
    seen, stack = {0}, [0]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb); stack.append(nb)
    return len(seen) == natoms


def _molecule_number_density(density_g_ml: float, molar_mass_g_mol: float) -> float:
    return density_g_ml / molar_mass_g_mol * AVOGADRO / ANGSTROM3_PER_ML


def _mass_density_g_ml(count: int, molar_mass_g_mol: float, volume_a3: float) -> float:
    return math.nan if volume_a3 <= 0 else count * molar_mass_g_mol / AVOGADRO * ANGSTROM3_PER_ML / volume_a3


def _element_vdw_radii(symbols: Sequence[str], fallback: float) -> np.ndarray:
    out = np.empty(len(symbols), dtype=np.float64)
    for k, s in enumerate(symbols):
        z = atomic_numbers.get(str(s), 0)
        r = float(vdw_radii[z]) if z > 0 else fallback
        out[k] = r if (math.isfinite(r) and r > 0) else fallback
    return out


def _self_clash_atom_pairs(coords, radii, scale: float, method: str, tol: float) -> list[tuple[int, int]]:
    if len(coords) < 2:
        return []
    tree = cKDTree(coords)
    if method == "distance":
        return [(i, j) for i, j in tree.query_pairs(r=tol) if np.linalg.norm(coords[i] - coords[j]) < tol]
    return [
        (i, j) for i, j in tree.query_pairs(r=2.0 * float(radii.max()) * scale)
        if np.linalg.norm(coords[i] - coords[j]) < (radii[i] + radii[j]) * scale
    ]


def _cross_clash_atoms(probe_coords, probe_radii, ref_coords, ref_radii, scale: float, method: str, tol: float) -> set[int]:
    if len(probe_coords) == 0 or len(ref_coords) == 0:
        return set()
    tree = cKDTree(ref_coords)
    clashing: set[int] = set()
    if method == "distance":
        for k, nbs in enumerate(tree.query_ball_point(probe_coords, r=tol)):
            if any(np.linalg.norm(probe_coords[k] - ref_coords[c]) < tol for c in nbs):
                clashing.add(k)
        return clashing
    rmax = float(ref_radii.max())
    for k, (pt, rad) in enumerate(zip(probe_coords, probe_radii)):
        if any(np.linalg.norm(pt - ref_coords[c]) < (rad + ref_radii[c]) * scale for c in tree.query_ball_point(pt, r=(rad + rmax) * scale)):
            clashing.add(k)
    return clashing


def _write_xyz(path: Path, atoms: Atoms, comment: str) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{len(atoms)}\n{comment}\n")
        for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
            f.write(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}\n")


def _write_pdb(path: Path, atoms: Atoms) -> None:
    natoms = len(atoms)
    mids = atoms.arrays.get("maple_molecule_id", np.full(natoms, -1, dtype=np.int64))
    resnames, atom_names = atoms.arrays.get("maple_resname"), atoms.arrays.get("maple_atom_name")
    symbols, positions = atoms.get_chemical_symbols(), atoms.get_positions()
    res_map: dict[int, int] = {}
    next_res = 2
    with path.open("w", encoding="utf-8") as f:
        for idx in range(natoms):
            sym, mid = symbols[idx], int(mids[idx])
            if mid < 0:
                resseq = 1
            else:
                if mid not in res_map:
                    res_map[mid] = next_res; next_res += 1
                resseq = res_map[mid]
            rname = (str(resnames[idx]) if resnames is not None else "") or ("MOL" if mid < 0 else "SLV")
            aname = (str(atom_names[idx]) if atom_names is not None else "") or sym
            x, y, z = positions[idx]
            f.write(f"HETATM{idx + 1:5d} {aname:<4.4s} {rname:>3.3s} A{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym:>2s}\n")
        f.write("END\n")


class ExplicitSolv:
    def __new__(cls, atoms: Atoms, params: dict, device, output: str, base_dir: str | os.PathLike[str] | None = None):
        if not isinstance(atoms, Atoms):
            raise ValueError("Explicit solvation currently supports exactly one ASE Atoms structure; split multi-structure/trajectory input first.")
        if any(bool(flag) for flag in atoms.get_pbc()):
            raise ValueError("Explicit solvent clusters are non-periodic coordinate-only clusters; remove #pbc or use a periodic solvent backend.")

        obj = super().__new__(cls)
        obj.output = output
        obj.atoms = atoms.copy()
        obj.params = dict(params or {})
        obj.base_dir = Path(base_dir).expanduser() if base_dir is not None else None
        obj.solute_count = len(atoms)
        obj.solv_name = str(obj.params.get("explicit", "water")).lower()
        obj.shape = "cube" if str(obj.params.get("shape", "sphere")).lower() == "box" else str(obj.params.get("shape", "sphere")).lower()
        obj.radius = float(obj.params.get("radius", 10.0))
        obj.padding = None if "padding" not in obj.params else float(obj.params["padding"])
        obj.box_size = obj.params.get("box_size")
        obj.density = float(obj.params["density"]) if "density" in obj.params else SOLVENT_DENSITY_G_ML.get(obj.solv_name)
        obj.density_scale = float(obj.params.get("density_scale", 1.0))
        obj.number = obj.params.get("number")
        cm = obj.params.get("clash_method")
        obj.clash_method = str(cm).lower() if cm is not None else ("distance" if ("tolerance" in obj.params or "clash_cutoff" in obj.params) else "vdw")
        obj.tolerance = float(obj.params.get("tolerance", obj.params.get("clash_cutoff", 2.0)))
        obj.vdw_scale = float(obj.params.get("vdw_scale", DEFAULT_VDW_SCALE))
        obj.vdw_fallback_radius = float(obj.params.get("vdw_fallback_radius", DEFAULT_VDW_FALLBACK_RADIUS))
        obj.randomize = _as_bool(obj.params.get("randomize"), True)
        obj.write_shell = _as_bool(obj.params.get("write_shell"), False)
        obj.shell_cutoff = obj.params.get("shell_cutoff")
        obj.seed = obj.params.get("seed", 0)
        obj.rng = np.random.default_rng(None if obj.seed == -1 else obj.seed)

        obj._validate_options()
        obj._resolve_geometry_from_solute()
        obj.data_path, obj.uses_custom_template = obj._resolve_template_path()
        if not obj.data_path.is_file():
            msg = f"Explicit solvent solvent_pdb file is not found: {obj.data_path}" if obj.uses_custom_template else f"Solvent {obj.solv_name} is not found"
            obj.log_error(msg)
            raise FileNotFoundError(msg)

        obj.template = _unwrap_template_molecules(parse_pdb_template(obj.data_path))
        obj._validate_custom_template_molecules()
        obj.template_metrics = obj._template_metrics()
        obj._validate_template_density()
        obj.target_count = obj._target_solvent_count()
        obj._log_setup()
        obj._process()
        obj.log_info(["\n" + "-" * 70 + "\n"])
        return obj.atoms

    def _fail(self, msg: str) -> None:
        self.log_error(msg)
        raise ValueError(msg)

    def _resolve_template_path(self) -> tuple[Path, bool]:
        custom = self.params.get("solvent_pdb")
        if custom is None:
            return DATA_DIR / f"{self.solv_name}.pdb", False
        path = Path(str(custom).strip()).expanduser()
        if not path.is_absolute():
            path = (self.base_dir if self.base_dir is not None else Path.cwd()) / path
        return path.resolve(), True

    def _template_label(self) -> str:
        return f"'{self.solv_name}' at {self.data_path}" if self.uses_custom_template else f"'{self.solv_name}'"

    def _validate_options(self) -> None:
        if self.solute_count == 0:
            raise ValueError("Explicit solvation requires a non-empty solute structure.")
        if "write_cell" in self.params:
            raise ValueError("Explicit solvent clusters are non-periodic; write_cell/PBC output is not supported.")
        if self.shape not in {"sphere", "cube"}:
            raise ValueError("Explicit solvent shape must be 'sphere' or 'cube'.")
        if self.padding is not None and self.padding <= 0:
            raise ValueError("Explicit solvent padding must be > 0.")
        if self.shape == "sphere":
            if self.radius <= 0:
                raise ValueError("Explicit solvent radius must be > 0 for shape=sphere.")
            if self.padding is not None and "radius" in self.params:
                raise ValueError("Explicit solvent padding derives the sphere radius from the solute envelope; do not combine padding with radius.")
            if "box_size" in self.params:
                raise ValueError("Explicit solvent box_size is only valid for shape=cube.")
        else:
            if "radius" in self.params:
                raise ValueError("Explicit solvent radius is only valid for shape=sphere.")
            if self.padding is not None and self.box_size is not None:
                raise ValueError("Explicit solvent padding derives the cube box_size from the solute envelope; do not combine padding with box_size.")
            if self.padding is None and self.box_size is None:
                raise ValueError("Explicit solvent shape=cube requires box_size.")
            if self.box_size is not None:
                self.box_size = float(self.box_size)
                if self.box_size <= 0:
                    raise ValueError("Explicit solvent box_size must be > 0.")
        if self.density is not None and self.density <= 0:
            raise ValueError("Explicit solvent density must be > 0.")
        if self.density_scale <= 0:
            raise ValueError("Explicit solvent density_scale must be > 0.")
        if self.number is not None and (type(self.number) is not int or self.number < 0):
            raise ValueError("Explicit solvent number must be an integer >= 0.")
        if self.clash_method not in {"vdw", "distance"}:
            raise ValueError("Explicit solvent clash_method must be 'vdw' or 'distance'.")
        if self.clash_method == "vdw":
            if "tolerance" in self.params or "clash_cutoff" in self.params:
                raise ValueError("Explicit solvent tolerance/clash_cutoff are only valid with clash_method=distance.")
            if self.vdw_scale <= 0:
                raise ValueError("Explicit solvent vdw_scale must be > 0.")
            if self.vdw_fallback_radius <= 0:
                raise ValueError("Explicit solvent vdw_fallback_radius must be > 0.")
        else:
            if "vdw_scale" in self.params or "vdw_fallback_radius" in self.params:
                raise ValueError("Explicit solvent vdw_scale/vdw_fallback_radius are only valid with clash_method=vdw.")
            if self.tolerance <= 0:
                raise ValueError("Explicit solvent tolerance must be > 0.")
        if self.write_shell:
            if self.shell_cutoff is None:
                raise ValueError("Explicit solvent write_shell=true requires shell_cutoff.")
            self.shell_cutoff = float(self.shell_cutoff)
            if self.shell_cutoff <= 0:
                raise ValueError("Explicit solvent shell_cutoff must be > 0.")

    def _clash_method_label(self) -> str:
        return (
            f"vdw (scale={self.vdw_scale:.4f}, fallback_radius={self.vdw_fallback_radius:.3f} Å)"
            if self.clash_method == "vdw"
            else f"distance (tolerance={self.tolerance:.3f} Å)"
        )

    def _resolve_geometry_from_solute(self) -> None:
        positions = self.atoms.get_positions()
        if self.padding is not None and self.shape == "cube":
            lower, upper = positions.min(axis=0), positions.max(axis=0)
            self.solute_center = lower + 0.5 * (upper - lower)
            self._set_solute_extent_metrics(positions)
            self.box_size = float((upper - lower).max() + 2.0 * self.padding)
        else:
            self.solute_center = positions.mean(axis=0)
            self._set_solute_extent_metrics(positions)
            if self.padding is not None:
                self.radius = float(self.solute_radial_extent + self.padding)

    def _set_solute_extent_metrics(self, positions: np.ndarray) -> None:
        centered = positions - self.solute_center
        self.solute_radial_extent = float(np.linalg.norm(centered, axis=1).max())
        self.solute_axis_extent = float(np.abs(centered).max())

    def _geometry_warning_lines(self) -> list[str]:
        if self.padding is not None:
            return []
        if self.shape == "sphere":
            if self.radius >= self.solute_radial_extent:
                return []
            return [
                f"WARNING: explicit solvent radius is smaller than the solute radial extent from the cluster center: "
                f"radius={self.radius:.3f} Å < R_solute={self.solute_radial_extent:.3f} Å. "
                "The requested sphere does not enclose the solute; increase radius or use padding=<Å> for envelope-based sizing.\n"
            ]
        half_box = float(self.box_size) / 2.0
        if half_box >= self.solute_axis_extent:
            return []
        return [
            f"WARNING: explicit solvent cube half-size is smaller than the solute axis-aligned extent from the cluster center: "
            f"box_size/2={half_box:.3f} Å < R_solute_axis={self.solute_axis_extent:.3f} Å. "
            "The requested cube does not enclose the solute; increase box_size or use padding=<Å> for envelope-based sizing.\n"
        ]

    def log_error(self, error_message: str) -> None:
        with open(self.output, "a", encoding="utf-8") as f:
            f.write(f"ERROR: {error_message}\n")

    def log_info(self, info_message: Iterable[str]) -> None:
        with open(self.output, "a", encoding="utf-8") as f:
            for info in info_message:
                f.write(str(info))

    def _volume(self) -> float:
        return (4.0 / 3.0 * math.pi * self.radius ** 3) if self.shape == "sphere" else float(self.box_size) ** 3

    def _target_solvent_count(self) -> int:
        if self.number is not None:
            return int(self.number)
        if self.density is None:
            self._fail(
                f"No tabulated density for solvent '{self.solv_name}'. "
                "Provide density=<g/mL> in #solv(...), or set number=<int> to request an explicit molecule count."
            )
        nd = _molecule_number_density(self.density, self.template_metrics.molar_mass_g_mol) * self.density_scale
        return max(0, int(round(self._volume() * nd)))

    def _extent(self) -> float:
        return self.radius if self.shape == "sphere" else float(self.box_size) / 2.0

    def _depth(self, center: np.ndarray) -> float:
        return float(np.linalg.norm(center)) if self.shape == "sphere" else float(np.max(np.abs(center)))

    def _template_molecule_radius(self) -> float:
        return max(
            np.linalg.norm(self.template.coords[g] - self.template.coords[g].mean(axis=0), axis=1).max()
            for g in self.template.groups
        )

    @staticmethod
    def _groups_from_tags(tags: np.ndarray) -> dict[int, np.ndarray]:
        groups: dict[int, list[int]] = {}
        for idx, tag in enumerate(tags.tolist()):
            groups.setdefault(int(tag), []).append(idx)
        return {tag: np.asarray(idxs, dtype=np.int64) for tag, idxs in groups.items()}

    def _template_density_volume(self) -> float:
        centers = np.asarray([self.template.coords[g].mean(axis=0) for g in self.template.groups], dtype=np.float64)
        if len(centers) < 2:
            return math.nan
        span = centers.max(axis=0) - centers.min(axis=0)
        return math.nan if np.any(span <= 0.0) else float(np.prod(span))

    def _validate_custom_template_molecules(self) -> None:
        if not self.uses_custom_template:
            return
        first_formula = _formula(self.template.symbols[i] for i in self.template.groups[0])
        if self.solv_name == "water" and first_formula != (("H", 2), ("O", 1)):
            self._fail(
                f"Custom solvent_pdb template {self.data_path} is not grouped as one water molecule per residue: "
                f"first residue formula is {_format_formula(first_formula)}, expected H2O. "
                "Ensure the PDB is a pure solvent box with one residue per water molecule."
            )
        for g_idx, group in enumerate(self.template.groups, start=1):
            syms = [self.template.symbols[i] for i in group]
            if not _is_single_covalent_component(self.template.coords[group], syms):
                self._fail(
                    f"Custom solvent_pdb template {self.data_path} residue group {g_idx} is split into multiple "
                    "covalent components. Ensure the PDB contains one residue per solvent molecule; "
                    "do not merge multiple disconnected molecules into one residue."
                )
            if g_idx > 1:
                formula = _formula(syms)
                if formula != first_formula:
                    self._fail(
                        f"Custom solvent_pdb template {self.data_path} is not a homogeneous pure-solvent template: "
                        f"residue group {g_idx} formula {_format_formula(formula)} differs from the first residue "
                        f"formula {_format_formula(first_formula)}. Ensure one residue per solvent molecule and "
                        "do not mix solvent species in one template."
                    )

    def _template_period(self) -> np.ndarray:
        lbl = self._template_label()
        cp = self.template.cryst1_cellpar
        if cp is None:
            self._fail(f"Solvent template {lbl} has no CRYST1 cell. Stack-based explicit solvation requires a periodic bulk template.")
        a, b, c, alpha, beta, gamma = cp
        if not (a > 0 and b > 0 and c > 0):
            self._fail(f"Solvent template {lbl} has invalid CRYST1 lengths.")
        if not all(abs(ang - 90.0) < 1.0 for ang in (alpha, beta, gamma)):
            self._fail(f"Solvent template {lbl} uses a non-orthogonal CRYST1 cell. Only orthorhombic stack templates are currently supported.")
        cell = np.array([a, b, c], dtype=np.float64)
        if np.any(cell < 2.0 * self._template_molecule_radius()):
            self._fail(f"Solvent template {lbl} CRYST1 cell is smaller than the solvent molecule diameter; refusing unsafe tiling.")
        return cell

    def _template_metrics(self) -> TemplateMetrics:
        period = self._template_period()
        molar_mass = (
            WATER_MOLAR_MASS_G_MOL if self.solv_name == "water"
            else _molecular_weight([self.template.symbols[i] for i in self.template.groups[0]])
        )
        return TemplateMetrics(period, molar_mass, _mass_density_g_ml(len(self.template.groups), molar_mass, self._template_density_volume()))

    def _validate_template_density(self) -> None:
        if self.number is not None or self.density is None:
            return
        d_tpl = self.template_metrics.density_g_ml
        if not math.isfinite(d_tpl):
            self._fail(f"Solvent template {self._template_label()} has no valid molecule-center volume for density validation. Provide number=<int> for an explicit non-density-targeted count.")
        rel_err = abs(d_tpl - self.density) / self.density
        if self.uses_custom_template and "density" not in self.params:
            if rel_err > CUSTOM_TEMPLATE_DENSITY_TOLERANCE:
                self._fail(
                    f"Custom solvent_pdb template {self.data_path} density ({d_tpl:.4f} g/mL from molecule-center bounds) "
                    f"differs from the default density for explicit='{self.solv_name}' ({self.density:.4f} g/mL) by {rel_err:.1%}. "
                    f"Refusing to infer the target density from the solvent name for a user-provided template. Use a validated bulk "
                    f"template closer to the default density, or add density={d_tpl:.4f} to #solv(...) to continue knowingly with "
                    "this template density, or provide number=<int> for an explicit non-density-targeted count."
                )
            return
        if rel_err > DEFAULT_TEMPLATE_DENSITY_TOLERANCE:
            self._fail(
                f"Solvent template {self._template_label()} density ({d_tpl:.4f} g/mL from molecule-center bounds) "
                f"differs from requested density ({self.density:.4f} g/mL) by {rel_err:.1%}; refusing to generate a "
                "false-density solvent cluster. Use a validated bulk template, or provide number=<int> for an explicit non-density-targeted count."
            )

    def _radii_for(self, symbols: Sequence[str]) -> Optional[np.ndarray]:
        return _element_vdw_radii(symbols, self.vdw_fallback_radius) if self.clash_method == "vdw" else None

    def _tile_template_network(self):
        t = self.template
        span = np.where((t.coords.max(axis=0) - t.coords.min(axis=0)) > 1e-6, t.coords.max(axis=0) - t.coords.min(axis=0), 20.0)
        period = self.template_metrics.period
        centered = t.coords - (t.coords.min(axis=0) + span / 2.0)
        tile_r = max(0, int(math.ceil((self._extent() + self._template_molecule_radius()) / float(period.min()))))
        if self.randomize:
            tile_r = max(tile_r, 1)
            phase, rot = self.rng.random(3) * period, _uniform_quaternion_rotation(self.rng)
        else:
            phase, rot = np.zeros(3), np.eye(3)

        coords_all, syms_all, anames_all, rnames_all, tags_all = [], [], [], [], []
        base_n, tidx = len(t.groups), 0
        for i in range(-tile_r, tile_r + 1):
            for j in range(-tile_r, tile_r + 1):
                for k in range(-tile_r, tile_r + 1):
                    coords_all.append((centered + np.array([i, j, k], dtype=np.float64) * period - phase) @ rot.T)
                    syms_all.extend(t.symbols.tolist())
                    anames_all.extend(t.atom_names.tolist())
                    rnames_all.extend(t.residue_names.tolist())
                    tags_all.append(t.residue_ids + base_n * tidx)
                    tidx += 1
        return (
            np.vstack(coords_all), np.asarray(syms_all, dtype=object),
            np.asarray(anames_all, dtype=object), np.asarray(rnames_all, dtype=object),
            np.concatenate(tags_all).astype(np.int64),
        )

    def _selected_atom_indices(self, tags: np.ndarray, molecule_tags: Sequence[int]) -> np.ndarray:
        if not molecule_tags:
            return np.empty(0, dtype=np.int64)
        groups = self._groups_from_tags(tags)
        return np.concatenate([groups[tag] for tag in molecule_tags])

    def _crop_tags(self, coords: np.ndarray, tags: np.ndarray) -> list[int]:
        extent = self._extent()
        groups = self._groups_from_tags(tags)
        if self.shape == "sphere":
            r2 = extent ** 2
            return [t for t, idxs in groups.items() if float(coords[idxs].mean(axis=0) @ coords[idxs].mean(axis=0)) <= r2]
        return [t for t, idxs in groups.items() if bool((np.abs(coords[idxs].mean(axis=0)) <= extent).all())]

    def _solute_clash_filter(self, coords, symbols, tags, molecule_tags: list[int]) -> list[int]:
        if not molecule_tags or len(self.atoms) == 0:
            return molecule_tags
        sel = self._selected_atom_indices(tags, molecule_tags)
        clashing = _cross_clash_atoms(
            coords[sel], self._radii_for(symbols[sel].tolist()),
            self.atoms.get_positions(), self._radii_for(self.atoms.get_chemical_symbols()),
            self.vdw_scale, self.clash_method, self.tolerance,
        )
        clash_tags = {int(tags[sel[k]]) for k in clashing}
        return [t for t in molecule_tags if t not in clash_tags]

    def _solvent_self_clash_filter(self, coords, symbols, tags, molecule_tags: list[int]) -> list[int]:
        if len(molecule_tags) < 2:
            return molecule_tags
        sel = self._selected_atom_indices(tags, molecule_tags)
        sub_tags = tags[sel]
        pairs = _self_clash_atom_pairs(coords[sel], self._radii_for(symbols[sel].tolist()), self.vdw_scale, self.clash_method, self.tolerance)
        conflicts: dict[int, set[int]] = defaultdict(set)
        for i, j in pairs:
            ti, tj = int(sub_tags[i]), int(sub_tags[j])
            if ti != tj:
                conflicts[ti].add(tj); conflicts[tj].add(ti)
        if not conflicts:
            return molecule_tags
        groups = self._groups_from_tags(tags)
        order = sorted(molecule_tags, key=lambda t: self._depth(coords[groups[t]].mean(axis=0)))
        accepted: set[int] = set()
        for t in order:
            if not any(nb in accepted for nb in conflicts.get(t, ())):
                accepted.add(t)
        return [t for t in molecule_tags if t in accepted]

    def _cap_to_target(self, coords, tags, molecule_tags: list[int]) -> tuple[list[int], int]:
        if self.target_count <= 0:
            return [], len(molecule_tags)
        if len(molecule_tags) <= self.target_count:
            return molecule_tags, 0
        groups = self._groups_from_tags(tags)
        kept = set(sorted(molecule_tags, key=lambda t: self._depth(coords[groups[t]].mean(axis=0)))[: self.target_count])
        capped = [t for t in molecule_tags if t in kept]
        return capped, len(molecule_tags) - len(capped)

    def _assemble_solvent(self, coords, symbols, atom_names, res_names, tags, molecule_tags: list[int]):
        if not molecule_tags:
            return np.empty((0, 3), dtype=np.float64), [], [], [], np.empty(0, dtype=np.int64)
        order = {t: i for i, t in enumerate(molecule_tags)}
        idxs = np.asarray(sorted(np.where(np.isin(tags, molecule_tags))[0].tolist(), key=lambda i: (order[int(tags[i])], i)), dtype=np.int64)
        final_tags = np.asarray([order[int(tags[i])] for i in idxs], dtype=np.int64)
        return coords[idxs], symbols[idxs].tolist(), atom_names[idxs].tolist(), res_names[idxs].tolist(), final_tags

    def _set_nonperiodic_metadata(self, solvent_tags, solvent_anames, solvent_rnames) -> None:
        self.atoms.set_pbc([False, False, False])
        self.atoms.set_cell(np.zeros((3, 3)))
        n = len(self.atoms)
        mids = np.full(n, -1, dtype=np.int64)
        rnames, anames = np.empty(n, dtype="U5"), np.empty(n, dtype="U5")
        rnames[: self.solute_count] = "MOL"
        anames[: self.solute_count] = [str(s) for s in self.atoms.get_chemical_symbols()[: self.solute_count]]
        if len(solvent_tags) > 0:
            mids[self.solute_count:] = solvent_tags
            anames[self.solute_count:] = [str(x) for x in solvent_anames]
            rnames[self.solute_count:] = [str(x) for x in solvent_rnames]
        for key, arr in (("maple_molecule_id", mids), ("maple_resname", rnames), ("maple_atom_name", anames)):
            self.atoms.arrays.pop(key, None)
            self.atoms.new_array(key, arr)
        self.atoms.info["maple_explicit_solvent"] = "non-periodic coordinate-only cluster"

    def _base_path(self) -> Path:
        return Path(os.path.splitext(self.output)[0])

    def _write_coordinate_outputs(self) -> tuple[Path, Path]:
        base = self._base_path()
        xyz_p, pdb_p = base.with_name(base.name + "_solvated.xyz"), base.with_name(base.name + "_solvated.pdb")
        _write_xyz(xyz_p, self.atoms, "MAPLE explicit solvent cluster; non-periodic coordinate-only model")
        _write_pdb(pdb_p, self.atoms)
        return xyz_p, pdb_p

    def _write_shell_outputs(self) -> Optional[tuple[Path, Path, int]]:
        if not self.write_shell:
            return None
        mids = self.atoms.arrays["maple_molecule_id"]
        sol_idx = np.arange(self.solute_count, dtype=np.int64)
        slv_idx = np.arange(self.solute_count, len(self.atoms), dtype=np.int64)
        keep_mols = set()
        if len(slv_idx):
            sol_pos = self.atoms.positions[sol_idx]
            for mid in sorted(set(mids[slv_idx].tolist())):
                mi = slv_idx[mids[slv_idx] == mid]
                if float(np.linalg.norm(self.atoms.positions[mi][:, None, :] - sol_pos[None, :, :], axis=-1).min()) <= float(self.shell_cutoff):
                    keep_mols.add(int(mid))
        indices = np.asarray(sol_idx.tolist() + [i for i in slv_idx if int(mids[i]) in keep_mols], dtype=np.int64)
        cluster = self.atoms[indices]
        cluster.set_pbc([False, False, False]); cluster.set_cell(np.zeros((3, 3)))
        base = self._base_path()
        xyz_p, pdb_p = base.with_name(base.name + "_cluster.xyz"), base.with_name(base.name + "_cluster.pdb")
        _write_xyz(xyz_p, cluster, f"MAPLE explicit solvent shell cluster; cutoff={float(self.shell_cutoff):.3f} Å; non-periodic")
        _write_pdb(pdb_p, cluster)
        return xyz_p, pdb_p, len({int(m) for m in cluster.arrays["maple_molecule_id"].tolist() if m >= 0})

    def _min_distances(self) -> tuple[float, float]:
        pos, mids = self.atoms.get_positions(), self.atoms.arrays["maple_molecule_id"]
        mask = mids >= 0
        solute, solvent, sids = pos[~mask], pos[mask], mids[mask]
        min_sol = float(cKDTree(solute).query(solvent, k=1)[0].min()) if (len(solvent) and len(solute)) else math.nan
        min_slv = math.nan
        if len(solvent) > 1:
            _, counts = np.unique(sids, return_counts=True)
            k = min(len(solvent), int(counts.max()) + 8)
            dists, nbs = cKDTree(solvent).query(solvent, k=k)
            best = math.inf
            for a in range(len(solvent)):
                for col in range(1, k):
                    if sids[a] != sids[nbs[a, col]]:
                        best = min(best, float(dists[a, col]))
                        break
            min_slv = best if math.isfinite(best) else math.nan
        return min_sol, min_slv

    def _validate_final_cluster(self, final_count: int) -> None:
        if not np.isfinite(self.atoms.get_positions()).all():
            self._fail("Explicit solvent generation produced non-finite coordinates.")
        mids = self.atoms.arrays["maple_molecule_id"]
        mask = mids >= 0
        pos, syms = self.atoms.get_positions(), self.atoms.get_chemical_symbols()
        if mask.any() and not bool(mask.all()):
            slv_i, sol_i = np.where(mask)[0], np.where(~mask)[0]
            n_sol_clashes = len(_cross_clash_atoms(
                pos[slv_i], self._radii_for([syms[i] for i in slv_i]),
                pos[sol_i], self._radii_for([syms[i] for i in sol_i]),
                self.vdw_scale, self.clash_method, self.tolerance,
            ))
            if n_sol_clashes:
                self._fail(f"Explicit solvent generation left {n_sol_clashes} solute-solvent clash atom(s).")
        if int(mask.sum()) >= 2:
            ids = mids[mask]
            slv_syms = [s for s, keep in zip(syms, mask) if keep]
            pairs = _self_clash_atom_pairs(pos[mask], self._radii_for(slv_syms), self.vdw_scale, self.clash_method, self.tolerance)
            n_slv_clashes = sum(1 for i, j in pairs if ids[i] != ids[j])
            if n_slv_clashes:
                self._fail(f"Explicit solvent generation left {n_slv_clashes} intermolecular solvent clash pair(s).")
        if self.number is None and self.target_count > 0:
            fill = final_count / self.target_count
            if fill < MIN_FINAL_TARGET_RATIO:
                self.log_info([
                    f"WARNING: explicit solvent cluster is below the full-volume density target: "
                    f"final={final_count}, target={self.target_count}, fill={fill:.1%}. "
                    "The target is computed from the full sphere/cube volume and does not subtract solute excluded volume; "
                    "for bulky solutes or tight shells this can be physically reasonable. Increase the geometry size for a "
                    "denser shell, or use number=<int> for an explicit molecule count.\n"
                ])

    def _log_setup(self) -> None:
        geom = f"radius={self.radius:.3f} Å" if self.shape == "sphere" else f"box_size={float(self.box_size):.3f} Å"
        if self.padding is not None:
            geom += f", padding={self.padding:.3f} Å from {'radial' if self.shape == 'sphere' else 'axis-aligned'} solute envelope"
        target_line = (
            f"• Target source: explicit molecule count (number={self.number})\n" if self.number is not None
            else (f"• Density target: {self.density:.4f} g/mL × {self.density_scale:.4f}\n" if self.density is not None
                  else "• Target source: unavailable density (requires number=<int>)\n")
        )
        lines = [
            "\n\n" + "-" * 70 + "\n", f"{'Explicit Solvent Cluster Setup'.center(70)}\n\n",
            f"• Solvent type: {self.solv_name}\n• Solvent template PDB: {self.data_path}\n",
            f"• Shape: {self.shape} ({geom})\n• Model: non-periodic coordinate-only cluster (no PBC/cell metadata)\n",
            target_line, f"• Target solvent molecules: {self.target_count}\n",
            f"• Solute-solvent clash method: {self._clash_method_label()}\n",
            f"• Solvent-solvent overlap removal: {self._clash_method_label()}\n",
            f"• Randomize template sampling: {self.randomize}\n",
        ]
        if self.randomize:
            lines.append("• Randomization: template phase shift + uniform-quaternion rigid rotation; solvent network geometry is not independently randomized\n")
        if self.write_shell:
            lines.append(f"• Shell sidecar cutoff: {float(self.shell_cutoff):.3f} Å\n")
        lines.extend(self._geometry_warning_lines())
        lines.append("\n")
        self.log_info(lines)

    def _process(self):
        self.atoms.positions -= self.solute_center
        coords, syms, anames, rnames, tags = self._tile_template_network()
        cand_n = len(set(tags.tolist()))
        cropped = self._crop_tags(coords, tags)
        clash_kept = self._solute_clash_filter(coords, syms, tags, cropped)
        declashed = self._solvent_self_clash_filter(coords, syms, tags, clash_kept)
        final_tags, density_rem = self._cap_to_target(coords, tags, declashed)
        slv_pos, slv_syms, slv_anames, slv_rnames, slv_tags = self._assemble_solvent(coords, syms, anames, rnames, tags, final_tags)
        if slv_syms:
            self.atoms += Atoms(symbols=slv_syms, positions=slv_pos)
        self._set_nonperiodic_metadata(slv_tags, slv_anames, slv_rnames)
        final_n = len(final_tags)
        self._validate_final_cluster(final_n)
        xyz_p, pdb_p = self._write_coordinate_outputs()
        shell_res = self._write_shell_outputs()

        vol = self._volume()
        min_sol, min_slv = self._min_distances()
        lines = [
            "Explicit solvent coordinate generation summary:\n",
            f"candidate={cand_n} cropped={len(cropped)} solute_clash_removed={len(cropped) - len(clash_kept)} "
            f"solvent_clash_removed={len(clash_kept) - len(declashed)} density_trimmed={density_rem} final={final_n}\n",
            f"target_number_density={(self.target_count / vol if vol > 0 else 0.0):.8f} molecules/Å^3\n",
            f"actual_number_density={(final_n / vol if vol > 0 else 0.0):.8f} molecules/Å^3\n",
            f"template_mass_density={self.template_metrics.density_g_ml:.4f} g/mL (molecule-center bounds)\n",
            f"actual_cluster_mass_density={_mass_density_g_ml(final_n, self.template_metrics.molar_mass_g_mol, vol):.4f} g/mL\n",
            f"min_solute_solvent_distance={min_sol:.3f} Å\nmin_solvent_solvent_distance={min_slv:.3f} Å\n",
            f"solute_solvent_clash_method={self._clash_method_label()}\nAdded {len(slv_pos)} solvent atoms.\n",
            f"Solvated XYZ written to: {xyz_p}\nSolvated PDB written to: {pdb_p}\n",
        ]
        if final_n < self.target_count:
            lines.append(
                "WARNING: fewer non-clashing solvent molecules were available than the density target after "
                "seam-overlap removal. Increase the geometry size or relax the clash criterion if a denser cluster is required.\n"
            )
        if shell_res is not None:
            s_xyz, s_pdb, s_mols = shell_res
            lines.extend([
                f"Shell cluster solvent molecules: {s_mols}\n",
                f"Shell XYZ written to: {s_xyz}\nShell PDB written to: {s_pdb}\n",
            ])
        self.log_info(lines)
