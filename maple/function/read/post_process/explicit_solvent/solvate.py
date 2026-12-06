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
    "water": 1.0, "methanol": 0.7918, "ethanol": 0.7893, "propanol": 0.8035, "isopropanol": 0.7809,
    "butanol": 0.8095, "acetonitrile": 0.7857, "acetone": 0.7845, "dimethylsulfoxide": 1.1004,
    "dimethylformamide": 0.9445, "dimethylacetamide": 0.9366, "chloroform": 1.4892,
    "methylenechloride": 1.3266, "dichloroethane": 1.2530, "carbontet": 1.5940,
    "tetrahydrofuran": 0.8833, "ether": 0.7134, "ethylacetate": 0.9006, "toluene": 0.8669,
    "benzene": 0.8765, "xylene": 0.8600, "pyridine": 0.9819, "aniline": 1.0217,
    "nitrobenzene": 1.1990, "nitromethane": 1.1371, "aceticacid": 1.0446, "hexane": 0.6606,
    "heptane": 0.6795, "octane": 0.7025, "cyclohexane": 0.7781,
}
_TWO_LETTER = {"CL", "BR", "NA", "MG", "AL", "SI", "CA", "FE", "ZN", "CU", "MN", "CO", "NI", "LI", "BE", "NE", "AR", "KR", "XE", "HE"}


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
    an = line[12:16].strip()
    letters = "".join(ch for ch in an if ch.isalpha())
    if not letters:
        return an[:1].upper()
    if len(letters) >= 2 and letters[:2].upper() in _TWO_LETTER:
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
    rn = line[17:20].strip() if len(line) >= 20 else ""
    ch = line[21:22].strip() if len(line) >= 22 else ""
    rs = line[22:26].strip() if len(line) >= 26 else ""
    ic = line[26:27].strip() if len(line) >= 27 else ""
    return (ch, rs, ic, rn) if (rn or ch or rs or ic) else ("TER", ter_index)


def _parse_cryst1(line: str) -> Optional[tuple[float, float, float, float, float, float]]:
    p = line.split()
    if len(p) < 7:
        return None
    try:
        return tuple(float(p[i]) for i in range(1, 7))
    except ValueError:
        return None


def _orthorhombic_period_from_cryst1(cp: Optional[tuple[float, float, float, float, float, float]]) -> Optional[np.ndarray]:
    if cp is None:
        return None
    a, b, c, al, be, ga = cp
    if a > 0 and b > 0 and c > 0 and all(abs(ang - 90.0) < 1.0 for ang in (al, be, ga)):
        return np.asarray([a, b, c], dtype=np.float64)
    return None


_TEMPLATE_CACHE: dict[tuple[str, int, int], SolventTemplate] = {}


def parse_pdb_template(pdbfile: str | os.PathLike[str]) -> SolventTemplate:
    path_str = str(Path(pdbfile).resolve())
    st = os.stat(path_str)
    ck = (path_str, st.st_mtime_ns, st.st_size)
    if ck in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[ck]

    coords, symbols, atom_names, residue_names, residue_ids, groups = [], [], [], [], [], []
    res_to_grp: dict[tuple, int] = {}
    cryst1, ter_idx = None, 0
    with open(path_str, encoding="utf-8") as h:
        for line in h:
            if line.startswith("CRYST1"):
                cryst1 = _parse_cryst1(line)
            elif line.startswith(("ATOM", "HETATM")):
                key = _parse_residue_key(line, ter_idx)
                gid = res_to_grp.get(key)
                if gid is None:
                    gid = len(groups); res_to_grp[key] = gid; groups.append([])
                coords.append(list(_parse_atom_coords(line)))
                symbols.append(_element_from_pdb_line(line))
                atom_names.append(line[12:16].strip())
                residue_names.append(line[17:20].strip())
                groups[gid].append(len(coords) - 1)
                residue_ids.append(gid)
            elif line.startswith("TER"):
                ter_idx += 1
    if not coords:
        raise ValueError(f"No ATOM/HETATM records found in solvent template: {pdbfile}")
    res = SolventTemplate(
        coords=np.asarray(coords, dtype=np.float64), symbols=np.asarray(symbols, dtype=object),
        atom_names=np.asarray(atom_names, dtype=object), residue_names=np.asarray(residue_names, dtype=object),
        residue_ids=np.asarray(residue_ids, dtype=np.int64), groups=groups, cryst1_cellpar=cryst1,
    )
    _TEMPLATE_CACHE[ck] = res
    return res


def _unwrap_template_molecules(template: SolventTemplate) -> SolventTemplate:
    period = _orthorhombic_period_from_cryst1(template.cryst1_cellpar)
    if period is None:
        return template
    coords = template.coords.copy()
    for grp in template.groups:
        if len(grp) < 2:
            continue
        anchor = coords[grp[0]]
        delta = coords[grp[1:]] - anchor
        coords[grp[1:]] = anchor + delta - period * np.round(delta / period)
    return SolventTemplate(coords, template.symbols, template.atom_names, template.residue_names,
                           template.residue_ids, template.groups, template.cryst1_cellpar)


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
    s1, s2 = math.sqrt(1.0 - u1), math.sqrt(u1)
    qx, qy = s1 * math.sin(2.0 * math.pi * u2), s1 * math.cos(2.0 * math.pi * u2)
    qz, qw = s2 * math.sin(2.0 * math.pi * u3), s2 * math.cos(2.0 * math.pi * u3)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def _molecular_weight(symbols: Sequence[str]) -> float:
    mass = 0.0
    for s in symbols:
        z = atomic_numbers.get(str(s), 0)
        if z <= 0:
            raise ValueError(f"Unknown element symbol in solvent template: {s!r}")
        mass += float(atomic_masses[z])
    return mass


def _formula(symbols: Sequence[str]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(Counter(str(s) for s in symbols).items()))


def _format_formula(formula: Sequence[tuple[str, int]]) -> str:
    return "".join(f"{s}{c if c != 1 else ''}" for s, c in formula)


def _element_covalent_radius(symbol: str) -> float:
    z = atomic_numbers.get(str(symbol), 0)
    if z <= 0:
        raise ValueError(f"Unknown element symbol in solvent template: {symbol!r}")
    r = float(covalent_radii[z])
    if not math.isfinite(r) or r <= 0:
        raise ValueError(f"No covalent radius for solvent template element: {symbol!r}")
    return r


def _is_single_covalent_component(coords: np.ndarray, symbols: Sequence[str]) -> bool:
    n = len(symbols)
    if n <= 1:
        return True
    rad = np.asarray([_element_covalent_radius(s) for s in symbols])
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n - 1):
        d = np.linalg.norm(coords[i + 1:] - coords[i], axis=1)
        cut = (rad[i] + rad[i + 1:]) * CUSTOM_TEMPLATE_BOND_SCALE + CUSTOM_TEMPLATE_BOND_TOLERANCE
        for j in (np.where(d <= cut)[0] + i + 1).tolist():
            adj[i].append(j); adj[j].append(i)
    seen, stack = {0}, [0]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb); stack.append(nb)
    return len(seen) == n


def _molecule_number_density(density_g_ml: float, molar_mass_g_mol: float) -> float:
    return density_g_ml / molar_mass_g_mol * AVOGADRO / ANGSTROM3_PER_ML


def _mass_density_g_ml(count: int, molar_mass_g_mol: float, volume_a3: float) -> float:
    return math.nan if volume_a3 <= 0 else count * molar_mass_g_mol / AVOGADRO * ANGSTROM3_PER_ML / volume_a3


def _default_clash_method(params: dict) -> str:
    m = params.get("clash_method")
    return str(m).lower() if m is not None else ("distance" if ("tolerance" in params or "clash_cutoff" in params) else "vdw")


def _element_vdw_radius(symbol: str, fallback: float) -> float:
    z = atomic_numbers.get(str(symbol), 0)
    if z <= 0:
        return fallback
    r = float(vdw_radii[z])
    return r if (math.isfinite(r) and r > 0) else fallback


def _element_vdw_radii(symbols: Sequence[str], fallback: float) -> np.ndarray:
    return np.asarray([_element_vdw_radius(s, fallback) for s in symbols], dtype=np.float64)


def _self_clash_atom_pairs(coords: np.ndarray, radii: Optional[np.ndarray], scale: float,
                           method: str, tolerance: float) -> list[tuple[int, int]]:
    if len(coords) < 2:
        return []
    r_max = tolerance if method == "distance" else 2.0 * float(radii.max()) * scale
    cand = cKDTree(coords).query_pairs(r=r_max, output_type="ndarray")
    if len(cand) == 0:
        return []
    diff = coords[cand[:, 0]] - coords[cand[:, 1]]
    th = tolerance if method == "distance" else (radii[cand[:, 0]] + radii[cand[:, 1]]) * scale
    keep = np.einsum("ij,ij->i", diff, diff) < th * th
    return [(int(i), int(j)) for i, j in cand[keep]]


def _cross_clash_atoms(probe_coords: np.ndarray, probe_radii: Optional[np.ndarray],
                       ref_coords: np.ndarray, ref_radii: Optional[np.ndarray],
                       scale: float, method: str, tolerance: float) -> set[int]:
    if len(probe_coords) == 0 or len(ref_coords) == 0:
        return set()
    r_max = tolerance if method == "distance" else (float(probe_radii.max()) + float(ref_radii.max())) * scale
    pairs = cKDTree(probe_coords).query_ball_tree(cKDTree(ref_coords), r=r_max)
    rows, cols = [], []
    for k, nbrs in enumerate(pairs):
        if nbrs:
            rows.extend([k] * len(nbrs)); cols.extend(nbrs)
    if not rows:
        return set()
    ri, ci = np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)
    diff = probe_coords[ri] - ref_coords[ci]
    th = tolerance if method == "distance" else (probe_radii[ri] + ref_radii[ci]) * scale
    return set(ri[np.einsum("ij,ij->i", diff, diff) < th * th].tolist())


def _write_xyz(path: Path, atoms: Atoms, comment: str) -> None:
    lines = [f"{len(atoms)}\n", f"{comment}\n"]
    lines.extend(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}\n" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions()))
    path.write_text("".join(lines), encoding="utf-8")


def _write_pdb(path: Path, atoms: Atoms) -> None:
    n = len(atoms)
    mids = atoms.arrays.get("maple_molecule_id", np.full(n, -1, dtype=np.int64)).tolist()
    rn_arr, an_arr = atoms.arrays.get("maple_resname"), atoms.arrays.get("maple_atom_name")
    rns = rn_arr.tolist() if rn_arr is not None else None
    ans = an_arr.tolist() if an_arr is not None else None
    syms, pos = atoms.get_chemical_symbols(), atoms.get_positions().tolist()
    res_nums: dict[int, int] = {}
    next_res, lines = 2, []
    for i in range(n):
        mid = mids[i]
        if mid < 0:
            rseq = 1
        else:
            rseq = res_nums.get(mid)
            if rseq is None:
                rseq = res_nums[mid] = next_res; next_res += 1
        rn = (str(rns[i]) if rns is not None else "") or ("MOL" if mid < 0 else "SLV")
        an = (str(ans[i]) if ans is not None else "") or syms[i]
        x, y, z = pos[i]
        lines.append(f"HETATM{i + 1:5d} {an:<4.4s} {rn:>3.3s} A{rseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {syms[i]:>2s}\n")
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")


def _solvent_pdb_template_from_arrays(atoms: Atoms, solute_count: int, solute_template: Optional[Sequence[str]] = None) -> list[str]:
    pos, syms = atoms.get_positions(), atoms.get_chemical_symbols()
    mids, rns, ans = atoms.arrays["maple_molecule_id"], atoms.arrays["maple_resname"], atoms.arrays["maple_atom_name"]
    serial_start = solute_count
    if solute_template:
        sers = [int(ln[6:11]) for ln in solute_template if ln[:6].strip().upper() in {"ATOM", "HETATM", "HEATOM"} and ln[6:11].strip()]
        if sers:
            serial_start = max(sers)
    return [
        f"HETATM{serial_start + i - solute_count + 1:5d} {str(ans[i]):<4.4s} {str(rns[i]):>3.3s} A{int(mids[i]) + 2:4d}    "
        f"{pos[i, 0]:8.3f}{pos[i, 1]:8.3f}{pos[i, 2]:8.3f}  1.00  0.00          {syms[i]:>2s}"
        for i in range(solute_count, len(atoms))
    ]


class ExplicitSolv:
    def __new__(cls, atoms: Atoms, params: dict, device, output: str, base_dir: str | os.PathLike[str] | None = None):
        if not isinstance(atoms, Atoms):
            raise ValueError("Explicit solvation currently supports exactly one ASE Atoms structure; split multi-structure/trajectory input first.")
        if any(bool(flag) for flag in atoms.get_pbc()):
            raise ValueError("Explicit solvent clusters are non-periodic coordinate-only clusters; remove #pbc or use a periodic solvent backend.")
        obj = super().__new__(cls)
        obj.output, obj.atoms, obj.params = output, atoms.copy(), dict(params or {})
        obj.base_dir = Path(base_dir).expanduser() if base_dir is not None else None
        obj.solute_count = len(atoms)
        obj.solv_name = str(obj.params.get("explicit", "water")).lower()
        sh = str(obj.params.get("shape", "sphere")).lower()
        obj.shape = "cube" if sh == "box" else sh
        obj.radius = float(obj.params.get("radius", 10.0))
        obj.padding = None if "padding" not in obj.params else float(obj.params["padding"])
        obj.box_size = obj.params.get("box_size")
        obj.density = obj._resolve_density()
        obj.density_scale = float(obj.params.get("density_scale", 1.0))
        obj.number = obj.params.get("number")
        obj.clash_method = _default_clash_method(obj.params)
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
            obj._fail(f"Explicit solvent solvent_pdb file is not found: {obj.data_path}" if obj.uses_custom_template
                      else f"Solvent {obj.solv_name} is not found", FileNotFoundError)
        obj.template = _unwrap_template_molecules(parse_pdb_template(obj.data_path))
        obj._validate_custom_template_molecules()
        obj.template_metrics = obj._template_metrics()
        obj._validate_template_density()
        obj.target_count = obj._target_solvent_count()
        obj._log_setup()
        obj._process()
        obj.log_info(["\n" + "-" * 70 + "\n"])
        return obj.atoms

    def _fail(self, msg: str, exc=ValueError) -> None:
        self.log_error(msg); raise exc(msg)

    def _resolve_density(self) -> Optional[float]:
        return float(self.params["density"]) if "density" in self.params else SOLVENT_DENSITY_G_ML.get(self.solv_name)

    def _resolve_template_path(self) -> tuple[Path, bool]:
        ct = self.params.get("solvent_pdb")
        if ct is None:
            return DATA_DIR / f"{self.solv_name}.pdb", False
        p = Path(str(ct).strip()).expanduser()
        if not p.is_absolute():
            p = (self.base_dir if self.base_dir is not None else Path.cwd()) / p
        return p.resolve(), True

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
            if self.tolerance <= 0:
                raise ValueError("Explicit solvent tolerance must be > 0.")
            if "vdw_scale" in self.params or "vdw_fallback_radius" in self.params:
                raise ValueError("Explicit solvent vdw_scale/vdw_fallback_radius are only valid with clash_method=vdw.")
        if self.write_shell:
            if self.shell_cutoff is None:
                raise ValueError("Explicit solvent write_shell=true requires shell_cutoff.")
            self.shell_cutoff = float(self.shell_cutoff)
            if self.shell_cutoff <= 0:
                raise ValueError("Explicit solvent shell_cutoff must be > 0.")

    def _clash_method_label(self) -> str:
        return (f"vdw (scale={self.vdw_scale:.4f}, fallback_radius={self.vdw_fallback_radius:.3f} Å)"
                if self.clash_method == "vdw" else f"distance (tolerance={self.tolerance:.3f} Å)")

    def _resolve_geometry_from_solute(self) -> None:
        pos = self.atoms.get_positions()
        if self.padding is None or self.shape == "sphere":
            self.solute_center = pos.mean(axis=0)
            self._set_solute_extent_metrics(pos)
            if self.padding is not None:
                self.radius = float(self.solute_radial_extent + self.padding)
            return
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        self.solute_center = lo + 0.5 * (hi - lo)
        self._set_solute_extent_metrics(pos)
        self.box_size = float((hi - lo).max() + 2.0 * self.padding)

    def _set_solute_extent_metrics(self, positions: np.ndarray) -> None:
        c = positions - self.solute_center
        self.solute_radial_extent = float(np.linalg.norm(c, axis=1).max())
        self.solute_axis_extent = float(np.abs(c).max())

    def _geometry_warning_lines(self) -> list[str]:
        if self.padding is not None:
            return []
        if self.shape == "sphere":
            if self.radius >= self.solute_radial_extent:
                return []
            return [f"WARNING: explicit solvent radius is smaller than the solute radial extent from the cluster center: "
                    f"radius={self.radius:.3f} Å < R_solute={self.solute_radial_extent:.3f} Å. "
                    "The requested sphere does not enclose the solute; increase radius or use padding=<Å> for envelope-based sizing.\n"]
        hb = float(self.box_size) / 2.0
        if hb >= self.solute_axis_extent:
            return []
        return [f"WARNING: explicit solvent cube half-size is smaller than the solute axis-aligned extent from the cluster center: "
                f"box_size/2={hb:.3f} Å < R_solute_axis={self.solute_axis_extent:.3f} Å. "
                "The requested cube does not enclose the solute; increase box_size or use padding=<Å> for envelope-based sizing.\n"]

    def log_error(self, error_message: str) -> None:
        with open(self.output, "a", encoding="utf-8") as f:
            f.write(f"ERROR: {error_message}\n")

    def log_info(self, info_message: Iterable[str]) -> None:
        with open(self.output, "a", encoding="utf-8") as f:
            f.writelines(str(x) for x in info_message)

    def _volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.radius ** 3 if self.shape == "sphere" else float(self.box_size) ** 3

    def _target_solvent_count(self) -> int:
        if self.number is not None:
            return int(self.number)
        if self.density is None:
            self._fail(f"No tabulated density for solvent '{self.solv_name}'. Provide density=<g/mL> in #solv(...), or set number=<int> to request an explicit molecule count.")
        nd = _molecule_number_density(self.density, self.template_metrics.molar_mass_g_mol) * self.density_scale
        return max(0, int(round(self._volume() * nd)))

    def _extent(self) -> float:
        return self.radius if self.shape == "sphere" else float(self.box_size) / 2.0

    def _depth(self, center: np.ndarray) -> float:
        return float(np.linalg.norm(center)) if self.shape == "sphere" else float(np.max(np.abs(center)))

    def _template_molecule_radius(self) -> float:
        return max(np.linalg.norm(self.template.coords[g] - self.template.coords[g].mean(axis=0), axis=1).max()
                   for g in self.template.groups)

    def _molecule_centers(self, coords: np.ndarray, groups: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        return {tag: coords[idx].mean(axis=0) for tag, idx in groups.items()}

    @staticmethod
    def _groups_from_tags(tags: np.ndarray) -> dict[int, np.ndarray]:
        if len(tags) == 0:
            return {}
        order = np.argsort(tags, kind="stable")
        uniq, idx = np.unique(tags[order], return_index=True)
        return {int(t): arr for t, arr in zip(uniq.tolist(), np.split(order, idx[1:]))}

    def _template_molar_mass(self) -> float:
        return WATER_MOLAR_MASS_G_MOL if self.solv_name == "water" else _molecular_weight([self.template.symbols[i] for i in self.template.groups[0]])

    def _template_density_volume(self) -> float:
        centers = np.asarray([self.template.coords[g].mean(axis=0) for g in self.template.groups], dtype=np.float64)
        if len(centers) < 2:
            return math.nan
        span = centers.max(axis=0) - centers.min(axis=0)
        return math.nan if np.any(span <= 0.0) else float(np.prod(span))

    def _validate_custom_template_molecules(self) -> None:
        if not self.uses_custom_template:
            return
        first_f = _formula(self.template.symbols[i] for i in self.template.groups[0])
        if self.solv_name == "water" and first_f != (("H", 2), ("O", 1)):
            self._fail(f"Custom solvent_pdb template {self.data_path} is not grouped as one water molecule per residue: "
                       f"first residue formula is {_format_formula(first_f)}, expected H2O. "
                       "Ensure the PDB is a pure solvent box with one residue per water molecule.")
        for gi, g in enumerate(self.template.groups, start=1):
            if not _is_single_covalent_component(self.template.coords[g], [self.template.symbols[i] for i in g]):
                self._fail(f"Custom solvent_pdb template {self.data_path} residue group {gi} is split into multiple covalent components. "
                           "Ensure the PDB contains one residue per solvent molecule; do not merge multiple disconnected molecules into one residue.")
        for gi, g in enumerate(self.template.groups[1:], start=2):
            f = _formula(self.template.symbols[i] for i in g)
            if f != first_f:
                self._fail(f"Custom solvent_pdb template {self.data_path} is not a homogeneous pure-solvent template: "
                           f"residue group {gi} formula {_format_formula(f)} differs from the first residue formula {_format_formula(first_f)}. "
                           "Ensure one residue per solvent molecule and do not mix solvent species in one template.")

    def _template_period(self) -> np.ndarray:
        lbl, cp = self._template_label(), self.template.cryst1_cellpar
        if cp is None:
            self._fail(f"Solvent template {lbl} has no CRYST1 cell. Stack-based explicit solvation requires a periodic bulk template.")
        a, b, c, al, be, ga = cp
        if not (a > 0 and b > 0 and c > 0):
            self._fail(f"Solvent template {lbl} has invalid CRYST1 lengths.")
        if not all(abs(ang - 90.0) < 1.0 for ang in (al, be, ga)):
            self._fail(f"Solvent template {lbl} uses a non-orthogonal CRYST1 cell. Only orthorhombic stack templates are currently supported.")
        cell = np.array([a, b, c], dtype=np.float64)
        if np.any(cell < 2.0 * self._template_molecule_radius()):
            self._fail(f"Solvent template {lbl} CRYST1 cell is smaller than the solvent molecule diameter; refusing unsafe tiling.")
        return cell

    def _template_metrics(self) -> TemplateMetrics:
        period, mm = self._template_period(), self._template_molar_mass()
        return TemplateMetrics(period, mm, _mass_density_g_ml(len(self.template.groups), mm, self._template_density_volume()))

    def _validate_template_density(self) -> None:
        if self.number is not None or self.density is None:
            return
        td = self.template_metrics.density_g_ml
        if not math.isfinite(td):
            self._fail(f"Solvent template {self._template_label()} has no valid molecule-center volume for density validation. Provide number=<int> for an explicit non-density-targeted count.")
        rel = abs(td - self.density) / self.density
        if self.uses_custom_template and "density" not in self.params:
            if rel > CUSTOM_TEMPLATE_DENSITY_TOLERANCE:
                self._fail(f"Custom solvent_pdb template {self.data_path} density ({td:.4f} g/mL from molecule-center bounds) differs "
                           f"from the default density for explicit='{self.solv_name}' ({self.density:.4f} g/mL) by {rel:.1%}. "
                           f"Refusing to infer the target density from the solvent name for a user-provided template. Use a validated bulk template closer to the "
                           f"default density, or add density={td:.4f} to #solv(...) to continue knowingly with this template density, "
                           "or provide number=<int> for an explicit non-density-targeted count.")
            return
        if rel > DEFAULT_TEMPLATE_DENSITY_TOLERANCE:
            self._fail(f"Solvent template {self._template_label()} density ({td:.4f} g/mL from molecule-center bounds) differs "
                       f"from requested density ({self.density:.4f} g/mL) by {rel:.1%}; refusing to generate a false-density solvent cluster. "
                       "Use a validated bulk template, or provide number=<int> for an explicit non-density-targeted count.")

    def _tile_template_network(self):
        t = self.template
        span = t.coords.max(axis=0) - t.coords.min(axis=0)
        span = np.where(span > 1e-6, span, 20.0)
        period = self.template_metrics.period
        centered = t.coords - (t.coords.min(axis=0) + span / 2.0)
        tr = max(0, int(math.ceil((self._extent() + self._template_molecule_radius()) / float(period.min()))))
        if self.randomize:
            tr = max(tr, 1)
            phase, rot = self.rng.random(3) * period, _uniform_quaternion_rotation(self.rng)
        else:
            phase, rot = np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
        g1 = np.arange(-tr, tr + 1, dtype=np.float64)
        gx, gy, gz = np.meshgrid(g1, g1, g1, indexing="ij")
        shifts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())) * period - phase
        nt = shifts.shape[0]
        coords_all = ((centered @ rot.T)[None, :, :] + (shifts @ rot.T)[:, None, :]).reshape(-1, 3)
        tags_all = (t.residue_ids[None, :] + (np.arange(nt, dtype=np.int64) * len(t.groups))[:, None]).reshape(-1).astype(np.int64)
        return coords_all, np.tile(t.symbols, nt), np.tile(t.atom_names, nt), np.tile(t.residue_names, nt), tags_all

    def _crop_tags(self, coords: np.ndarray, tags: np.ndarray) -> list[int]:
        if len(tags) == 0:
            return []
        uniq, inv, counts = np.unique(tags, return_inverse=True, return_counts=True)
        sums = np.zeros((len(uniq), 3), dtype=np.float64)
        np.add.at(sums, inv, coords)
        centers, ext = sums / counts[:, None], self._extent()
        keep = np.einsum("ij,ij->i", centers, centers) <= ext * ext if self.shape == "sphere" else np.all(np.abs(centers) <= ext, axis=1)
        return uniq[keep].tolist()

    def _selected_atom_indices(self, tags: np.ndarray, molecule_tags: Sequence[int]) -> np.ndarray:
        if not molecule_tags:
            return np.empty(0, dtype=np.int64)
        groups = self._groups_from_tags(tags)
        return np.concatenate([groups[tag] for tag in molecule_tags])

    def _solute_clash_filter(self, coords, symbols, tags, molecule_tags: list[int]) -> list[int]:
        if not molecule_tags or len(self.atoms) == 0:
            return molecule_tags
        sel = self._selected_atom_indices(tags, molecule_tags)
        pr = _element_vdw_radii(symbols[sel].tolist(), self.vdw_fallback_radius) if self.clash_method == "vdw" else None
        sr = _element_vdw_radii(self.atoms.get_chemical_symbols(), self.vdw_fallback_radius) if self.clash_method == "vdw" else None
        clash = _cross_clash_atoms(coords[sel], pr, self.atoms.get_positions(), sr, self.vdw_scale, self.clash_method, self.tolerance)
        bad = {int(tags[sel[k]]) for k in clash}
        return [t for t in molecule_tags if t not in bad]

    def _solvent_self_clash_filter(self, coords, symbols, tags, molecule_tags: list[int]) -> list[int]:
        if len(molecule_tags) < 2:
            return molecule_tags
        sel = self._selected_atom_indices(tags, molecule_tags)
        sub_tags = tags[sel]
        rad = _element_vdw_radii(symbols[sel].tolist(), self.vdw_fallback_radius) if self.clash_method == "vdw" else None
        conflicts: dict[int, set[int]] = defaultdict(set)
        for i, j in _self_clash_atom_pairs(coords[sel], rad, self.vdw_scale, self.clash_method, self.tolerance):
            ti, tj = int(sub_tags[i]), int(sub_tags[j])
            if ti != tj:
                conflicts[ti].add(tj); conflicts[tj].add(ti)
        if not conflicts:
            return molecule_tags
        groups = self._groups_from_tags(tags)
        centers = self._molecule_centers(coords, {t: groups[t] for t in molecule_tags})
        accepted: set[int] = set()
        for t in sorted(molecule_tags, key=lambda tag: self._depth(centers[tag])):
            if not any(nb in accepted for nb in conflicts.get(t, ())):
                accepted.add(t)
        return [t for t in molecule_tags if t in accepted]

    def _cap_to_target(self, coords, tags, molecule_tags: list[int]) -> tuple[list[int], int]:
        if self.target_count <= 0:
            return [], len(molecule_tags)
        if len(molecule_tags) <= self.target_count:
            return molecule_tags, 0
        groups = self._groups_from_tags(tags)
        centers = self._molecule_centers(coords, {t: groups[t] for t in molecule_tags})
        kept = set(sorted(molecule_tags, key=lambda t: self._depth(centers[t]))[:self.target_count])
        capped = [t for t in molecule_tags if t in kept]
        return capped, len(molecule_tags) - len(capped)

    def _assemble_solvent(self, coords, symbols, atom_names, residue_names, tags, molecule_tags: list[int]):
        if not molecule_tags:
            return np.empty((0, 3), dtype=np.float64), [], [], [], np.empty(0, dtype=np.int64)
        lut = np.full(int(max(int(tags.max()), max(molecule_tags))) + 1, -1, dtype=np.int64)
        lut[np.asarray(molecule_tags, dtype=np.int64)] = np.arange(len(molecule_tags), dtype=np.int64)
        mapped = lut[tags]
        idx = np.flatnonzero(mapped >= 0)
        fi = idx[np.argsort(mapped[idx], kind="stable")].astype(np.int64)
        return coords[fi], symbols[fi].tolist(), atom_names[fi].tolist(), residue_names[fi].tolist(), mapped[fi].astype(np.int64)

    def _set_nonperiodic_metadata(self, solvent_tags: np.ndarray, solvent_atom_names: Sequence[str], solvent_res_names: Sequence[str]) -> None:
        self.atoms.set_pbc([False, False, False]); self.atoms.set_cell(np.zeros((3, 3)))
        n, sc = len(self.atoms), self.solute_count
        mids = np.full(n, -1, dtype=np.int64)
        rns, ans = np.empty(n, dtype="U5"), np.empty(n, dtype="U5")
        rns[:sc] = "MOL"
        ans[:sc] = [str(s) for s in self.atoms.get_chemical_symbols()[:sc]]
        if len(solvent_tags) > 0:
            mids[sc:] = solvent_tags
            ans[sc:] = [str(x) for x in solvent_atom_names]
            rns[sc:] = [str(x) for x in solvent_res_names]
        for k, v in (("maple_molecule_id", mids), ("maple_resname", rns), ("maple_atom_name", ans)):
            self.atoms.arrays.pop(k, None)
            self.atoms.new_array(k, v)
        self.atoms.info["maple_explicit_solvent"] = "non-periodic coordinate-only cluster"

    def _base_path(self) -> Path:
        return Path(os.path.splitext(self.output)[0])

    def _write_coordinate_outputs(self) -> tuple[Path, Path]:
        b = self._base_path()
        xp, pp = b.with_name(b.name + "_solvated.xyz"), b.with_name(b.name + "_solvated.pdb")
        _write_xyz(xp, self.atoms, "MAPLE explicit solvent cluster; non-periodic coordinate-only model")
        _write_pdb(pp, self.atoms)
        return xp, pp

    def _shell_atom_indices(self) -> np.ndarray:
        if not self.write_shell:
            return np.arange(len(self.atoms), dtype=np.int64)
        mids = self.atoms.arrays["maple_molecule_id"]
        sol_i = np.arange(self.solute_count, dtype=np.int64)
        slv_i = np.arange(self.solute_count, len(self.atoms), dtype=np.int64)
        if len(slv_i) == 0:
            return sol_i
        dists, _ = cKDTree(self.atoms.positions[sol_i]).query(self.atoms.positions[slv_i], k=1)
        hits = np.unique(mids[slv_i[dists <= float(self.shell_cutoff)]])
        if len(hits) == 0:
            return sol_i
        return np.concatenate((sol_i, slv_i[np.isin(mids[slv_i], hits)])).astype(np.int64)

    def _write_shell_outputs(self) -> Optional[tuple[Path, Path, int]]:
        if not self.write_shell:
            return None
        cluster = self.atoms[self._shell_atom_indices()]
        cluster.set_pbc([False, False, False]); cluster.set_cell(np.zeros((3, 3)))
        b = self._base_path()
        xp, pp = b.with_name(b.name + "_cluster.xyz"), b.with_name(b.name + "_cluster.pdb")
        _write_xyz(xp, cluster, f"MAPLE explicit solvent shell cluster; cutoff={float(self.shell_cutoff):.3f} Å; non-periodic")
        _write_pdb(pp, cluster)
        return xp, pp, len({m for m in cluster.arrays["maple_molecule_id"].tolist() if m >= 0})

    def _min_distances(self) -> tuple[float, float]:
        pos, mids = self.atoms.get_positions(), self.atoms.arrays["maple_molecule_id"]
        mask = mids >= 0
        sol, slv, sids = pos[~mask], pos[mask], mids[mask]
        min_sol = float(cKDTree(sol).query(slv, k=1)[0].min()) if (len(slv) and len(sol)) else math.nan
        min_slv = math.nan
        if len(slv) > 1:
            _, cnt = np.unique(sids, return_counts=True)
            k = min(len(slv), int(cnt.max()) + 8)
            if k > 1:
                dists, nbrs = cKDTree(slv).query(slv, k=k)
                best = float(np.where(sids[:, None] != sids[nbrs[:, 1:]], dists[:, 1:], np.inf).min())
                min_slv = best if math.isfinite(best) else math.nan
        return min_sol, min_slv

    def _final_solvent_clashes(self) -> int:
        mids = self.atoms.arrays["maple_molecule_id"]
        mask = mids >= 0
        if int(mask.sum()) < 2:
            return 0
        syms = [s for s, k in zip(self.atoms.get_chemical_symbols(), mask) if k]
        rad = _element_vdw_radii(syms, self.vdw_fallback_radius) if self.clash_method == "vdw" else None
        ids = mids[mask]
        return sum(1 for i, j in _self_clash_atom_pairs(self.atoms.get_positions()[mask], rad, self.vdw_scale, self.clash_method, self.tolerance) if ids[i] != ids[j])

    def _final_solute_clashes(self) -> int:
        mids = self.atoms.arrays["maple_molecule_id"]
        mask = mids >= 0
        if not mask.any() or bool(mask.all()):
            return 0
        pos, syms = self.atoms.get_positions(), self.atoms.get_chemical_symbols()
        slv_i, sol_i = np.where(mask)[0], np.where(~mask)[0]
        slv_r = _element_vdw_radii([syms[i] for i in slv_i], self.vdw_fallback_radius) if self.clash_method == "vdw" else None
        sol_r = _element_vdw_radii([syms[i] for i in sol_i], self.vdw_fallback_radius) if self.clash_method == "vdw" else None
        return len(_cross_clash_atoms(pos[slv_i], slv_r, pos[sol_i], sol_r, self.vdw_scale, self.clash_method, self.tolerance))

    def _validate_final_cluster(self, final_count: int) -> None:
        if not np.isfinite(self.atoms.get_positions()).all():
            self._fail("Explicit solvent generation produced non-finite coordinates.")
        sc = self._final_solute_clashes()
        if sc:
            self._fail(f"Explicit solvent generation left {sc} solute-solvent clash atom(s).")
        vc = self._final_solvent_clashes()
        if vc:
            self._fail(f"Explicit solvent generation left {vc} intermolecular solvent clash pair(s).")
        if self.number is None and self.target_count > 0:
            fill = final_count / self.target_count
            if fill < MIN_FINAL_TARGET_RATIO:
                self.log_info([f"WARNING: explicit solvent cluster is below the full-volume density target: "
                               f"final={final_count}, target={self.target_count}, fill={fill:.1%}. The target is computed from the full "
                               "sphere/cube volume and does not subtract solute excluded volume; for bulky solutes or tight shells this can be physically "
                               "reasonable. Increase the geometry size for a denser shell, or use number=<int> for an explicit molecule count.\n"])

    def _log_setup(self) -> None:
        geom = f"radius={self.radius:.3f} Å" if self.shape == "sphere" else f"box_size={float(self.box_size):.3f} Å"
        if self.padding is not None:
            geom += f", padding={self.padding:.3f} Å from {'radial' if self.shape == 'sphere' else 'axis-aligned'} solute envelope"
        if self.number is not None:
            tline = f"• Target source: explicit molecule count (number={self.number})\n"
        elif self.density is not None:
            tline = f"• Density target: {self.density:.4f} g/mL × {self.density_scale:.4f}\n"
        else:
            tline = "• Target source: unavailable density (requires number=<int>)\n"
        cl = self._clash_method_label()
        lines = [
            "\n\n" + "-" * 70 + "\n", f"{'Explicit Solvent Cluster Setup'.center(70)}\n\n",
            f"• Solvent type: {self.solv_name}\n", f"• Solvent template PDB: {self.data_path}\n",
            f"• Shape: {self.shape} ({geom})\n", "• Model: non-periodic coordinate-only cluster (no PBC/cell metadata)\n",
            tline, f"• Target solvent molecules: {self.target_count}\n",
            f"• Solute-solvent clash method: {cl}\n", f"• Solvent-solvent overlap removal: {cl}\n",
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
        solute_tpl = self.atoms.info.get("pdb_template")
        self.atoms.positions -= self.solute_center
        coords, symbols, anames, rnames, tags = self._tile_template_network()
        cand_cnt = len(set(tags.tolist()))
        cropped = self._crop_tags(coords, tags)
        kept = self._solute_clash_filter(coords, symbols, tags, cropped)
        declashed = self._solvent_self_clash_filter(coords, symbols, tags, kept)
        final_tags, dens_rem = self._cap_to_target(coords, tags, declashed)
        s_pos, s_sym, s_an, s_rn, s_tag = self._assemble_solvent(coords, symbols, anames, rnames, tags, final_tags)
        if s_sym:
            self.atoms += Atoms(symbols=s_sym, positions=s_pos)
        self._set_nonperiodic_metadata(s_tag, s_an, s_rn)
        if solute_tpl:
            self.atoms.info["pdb_template"] = list(solute_tpl) + _solvent_pdb_template_from_arrays(self.atoms, self.solute_count, solute_tpl)
        final_cnt = len(final_tags)
        self._validate_final_cluster(final_cnt)
        xp, pp = self._write_coordinate_outputs()
        shell = self._write_shell_outputs()
        vol = self._volume()
        act_md = _mass_density_g_ml(final_cnt, self.template_metrics.molar_mass_g_mol, vol)
        min_sol, min_slv = self._min_distances()
        lines = [
            "Explicit solvent coordinate generation summary:\n",
            f"candidate={cand_cnt} cropped={len(cropped)} solute_clash_removed={len(cropped) - len(kept)} "
            f"solvent_clash_removed={len(kept) - len(declashed)} density_trimmed={dens_rem} final={final_cnt}\n",
            f"target_number_density={(self.target_count / vol if vol > 0 else 0.0):.8f} molecules/Å^3\n",
            f"actual_number_density={(final_cnt / vol if vol > 0 else 0.0):.8f} molecules/Å^3\n",
            f"template_mass_density={self.template_metrics.density_g_ml:.4f} g/mL (molecule-center bounds)\n",
            f"actual_cluster_mass_density={act_md:.4f} g/mL\n",
            f"min_solute_solvent_distance={min_sol:.3f} Å\n", f"min_solvent_solvent_distance={min_slv:.3f} Å\n",
            f"solute_solvent_clash_method={self._clash_method_label()}\n",
            f"Added {len(s_pos)} solvent atoms.\n", f"Solvated XYZ written to: {xp}\n", f"Solvated PDB written to: {pp}\n",
        ]
        if final_cnt < self.target_count:
            lines.append("WARNING: fewer non-clashing solvent molecules were available than the density target after seam-overlap removal. Increase the geometry size or relax the clash criterion if a denser cluster is required.\n")
        if shell is not None:
            lines.extend([f"Shell cluster solvent molecules: {shell[2]}\n", f"Shell XYZ written to: {shell[0]}\n", f"Shell PDB written to: {shell[1]}\n"])
        self.log_info(lines)
