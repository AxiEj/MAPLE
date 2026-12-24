import os
from pathlib import Path
from typing import List, Optional

from ase import Atoms
from ase.constraints import FixInternals
from ase.neighborlist import NeighborList, natural_cutoffs

from maple.function.timer import timer

from ..jobABC import JobABC

_CONSTRAINT_TYPES = {4: "distance", 5: "angle", 6: "dihedral"}


class Scan(JobABC):
    """N-dimensional relaxed/rigid scan (1D, 2D, 3D) with hierarchical continuation and streaming XYZ output."""

    def __init__(
        self, output: str, atoms: Atoms, method: str = "lbfgs",
        constraints: Optional[list] = None, params: Optional[dict] = None,
    ):
        super().__init__(output)
        self.atoms = atoms
        self.output = output
        self.params = params if params is not None else {}
        self.initial_calc = atoms.calc
        self.method = str(method or self.params.get("method") or "lbfgs").lower()
        self.mode = str(self.params.get("mode", "relaxed")).lower()
        if self.mode not in ("relaxed", "rigid"):
            raise ValueError(f"mode must be 'relaxed' or 'rigid', got: {self.mode}")
        self._adj = self._build_connectivity(self.atoms)
        if constraints is None:
            raise ValueError("Constraints must be provided for scan.")
        self.constraints = self._convert_constraints(constraints)
        self._threshold_attrs = ["f_max_th", "f_rms_th", "dp_max_th", "dp_rms_th"]
        self._initial_thresholds = {attr: getattr(self.atoms, attr, 1e10) for attr in self._threshold_attrs}
        self.xyz_file = None

    def _convert_constraints(self, original_constraints: list) -> list:
        converted = []
        for c in original_constraints:
            ctype = _CONSTRAINT_TYPES.get(len(c))
            if ctype is None:
                raise ValueError(f"Unsupported constraint format: {c}")
            converted.append({"type": ctype, "atoms": list(c[:-2]), "step": c[-2], "steps": c[-1]})
        return converted

    def _generate_scan_values(self) -> List[List[float]]:
        getters = {"distance": self.atoms.get_distance, "angle": self.atoms.get_angle, "dihedral": self.atoms.get_dihedral}
        out = []
        for con in self.constraints:
            getter = getters.get(con["type"])
            if getter is None:
                raise ValueError(f"Unknown constraint type: {con['type']}")
            init = getter(*(a - 1 for a in con["atoms"]))
            out.append([init + i * con["step"] for i in range(con["steps"] + 1)])
        return out

    def _build_fix_internals(self, current_values: List[float]) -> FixInternals:
        groups = {"distance": [], "angle": [], "dihedral": []}
        for val, con in zip(current_values, self.constraints):
            groups[con["type"]].append([val, [a - 1 for a in con["atoms"]]])
        return FixInternals(
            bonds=groups["distance"] or None,
            angles_deg=groups["angle"] or None,
            dihedrals_deg=groups["dihedral"] or None,
        )

    def _safe_copy(self, atoms: Atoms) -> Atoms:
        new_atoms = atoms.copy()
        new_atoms.info = dict(atoms.info)
        new_atoms.calc = atoms.calc if atoms.calc is not None else self.initial_calc
        for attr, val in self._initial_thresholds.items():
            setattr(new_atoms, attr, val)
        return new_atoms

    def _print_progress(self, idx: int, total: int, coord: List[float]):
        coord_str = "[" + ", ".join(f"{v:.2f}" for v in coord) + "]"
        self.log_info(["\n", "-" * 70, f"\n            Scanning combination {idx}/{total}: {coord_str}\n"])

    def _apply_constraints(self, atoms: Atoms, coord: List[float]) -> Atoms:
        atoms.set_constraint(self._build_fix_internals(coord))
        if atoms.calc is None:
            atoms.calc = self.initial_calc
        return atoms

    def _apply_rigid_geometry(self, atoms: Atoms, coord: List[float]) -> Atoms:
        atoms.set_constraint(None)
        for val, con in zip(coord, self.constraints):
            ctype = con["type"]
            mask, *idx = self._get_rigid_mask(con)
            if ctype == "distance":
                atoms.set_distance(*idx, val, fix=0, mask=mask)
            elif ctype == "angle":
                atoms.set_angle(*idx, val, mask=mask)
            elif ctype == "dihedral":
                atoms.set_dihedral(*idx, val, mask=mask)
            else:
                raise ValueError(f"Unknown constraint type: {ctype}")
        if atoms.calc is None:
            atoms.calc = self.initial_calc
        return atoms

    def _run_optimizer(self, atoms: Atoms) -> Atoms:
        if self.mode == "rigid":
            return atoms
        from maple.function.dispatcher.optimization import Optimization

        params = {**self.params, "method": self.method, "verbose": 0, "log_final_paths": False}
        return self._run_subjob(Optimization(params=params, output=self.output, atoms=atoms))

    def _prepare_point(self, atoms: Atoms, coord: List[float]) -> Atoms:
        if self.mode == "rigid":
            return self._apply_rigid_geometry(atoms, coord)
        return self._run_optimizer(self._apply_constraints(atoms, coord))

    def _record_result(
        self, atoms: Atoms, coord: List[float], coords_list: list, energies: list,
        energy_override: Optional[float] = None,
    ):
        e = float(energy_override) if energy_override is not None else float(atoms.get_potential_energy(force_consistent=True))
        pos, symbols = atoms.get_positions(), atoms.get_chemical_symbols()
        coord_str = "[" + ", ".join(f"{v:.4f}" for v in coord) + "]"
        self.xyz_file.write(
            f"{len(symbols)}\nScanning combination {self._current_index}/{self._total_combinations}: {coord_str}  Energy = {e:.10f}\n"
        )
        self.xyz_file.writelines(f"{s:2s} {x: .10f} {y: .10f} {z: .10f}\n" for s, (x, y, z) in zip(symbols, pos))
        self.xyz_file.flush()
        coords_list.append(coord[:])
        energies.append(e)

        if self.mode == "rigid":
            info = [f'\n{"Coordinates".center(70)}\n', "-" * 70 + "\n"]
            for i, atom in enumerate(atoms):
                x, y, z = atom.position
                info.append(f"{i:<4} {atom.symbol:<2} {x:>20.4f} {y:>20.4f} {z:>20.4f}\n")
            info.append(f"\n\nEnergy:                {e:>12.6f}\n")
            self.log_info(info)

    def _walk_hierarchical(self, scan_values: List[List[float]], visit):
        """Traverse 1D/2D/3D scan grid in canonical hierarchical continuation order."""
        dim = len(scan_values)
        if dim == 1:
            cur = self._safe_copy(self.atoms)
            for xv in scan_values[0]:
                cur = visit(cur, [xv])
        elif dim == 2:
            xs, ys = scan_values
            grid = {}
            cur = self._safe_copy(self.atoms)
            for ix, xv in enumerate(xs):
                cur = visit(cur, [xv, ys[0]])
                grid[(ix, 0)] = self._safe_copy(cur)
            for ix, xv in enumerate(xs):
                cur = self._safe_copy(grid[(ix, 0)])
                for iy in range(1, len(ys)):
                    cur = visit(cur, [xv, ys[iy]])
        elif dim == 3:
            xs, ys, zs = scan_values
            grid = {}
            cur = self._safe_copy(self.atoms)
            for ix, xv in enumerate(xs):
                cur = visit(cur, [xv, ys[0], zs[0]])
                grid[(ix, 0)] = self._safe_copy(cur)
            for ix, xv in enumerate(xs):
                cur = self._safe_copy(grid[(ix, 0)])
                for iy in range(1, len(ys)):
                    cur = visit(cur, [xv, ys[iy], zs[0]])
                    grid[(ix, iy)] = self._safe_copy(cur)
                del grid[(ix, 0)]
            for ix, xv in enumerate(xs):
                for iy, yv in enumerate(ys):
                    cur = self._safe_copy(grid[(ix, iy)])
                    for iz in range(1, len(zs)):
                        cur = visit(cur, [xv, yv, zs[iz]])
                    del grid[(ix, iy)]
        else:
            raise ValueError(f"Only 1D, 2D, 3D scans are supported, got {dim}D")

    def _run_sequential(self, scan_values: List[List[float]]):
        coords_list, energies = [], []

        def visit(cur: Atoms, coord: List[float]) -> Atoms:
            self._current_index += 1
            self._print_progress(self._current_index, self._total_combinations, coord)
            cur = self._prepare_point(cur, coord)
            self._record_result(cur, coord, coords_list, energies)
            return cur

        self._walk_hierarchical(scan_values, visit)
        return coords_list, energies

    def _run_rigid_batched(self, scan_values: List[List[float]]):
        geoms: List[Atoms] = []
        coords_order: List[List[float]] = []

        def visit(cur: Atoms, coord: List[float]) -> Atoms:
            cur = self._apply_rigid_geometry(cur, coord)
            geoms.append(self._safe_copy(cur))
            coords_order.append(coord)
            return cur

        self._walk_hierarchical(scan_values, visit)
        batch_res = self.initial_calc.calculate_many(geoms, properties=("energy",))
        coords_list, energies = [], []
        for geom, coord, energy_val in zip(geoms, coords_order, batch_res.energies):
            self._current_index += 1
            self._print_progress(self._current_index, self._total_combinations, coord)
            self._record_result(geom, coord, coords_list, energies, energy_override=float(energy_val))
        return coords_list, energies

    def run_scan(self):
        scan_values = self._generate_scan_values()
        total = 1
        for values in scan_values:
            total *= len(values)
        self._total_combinations, self._current_index = total, 0
        xyz_filename = os.path.splitext(self.output)[0] + "_scan_final.xyz"

        try:
            self.xyz_file = open(xyz_filename, "w")
            use_batch = (
                self.mode == "rigid" and total > 1 and self.initial_calc is not None
                and bool(getattr(self.initial_calc, "supports_batch_energy_forces", False))
                and callable(getattr(self.initial_calc, "calculate_many", None))
            )
            _, energies = self._run_rigid_batched(scan_values) if use_batch else self._run_sequential(scan_values)
            self.log_info([
                "\n", "=" * 70,
                f"\nScan completed! Total points: {len(energies)}",
                f"Results saved to: {xyz_filename}\n",
                f"Energy range: {min(energies):.6f} to {max(energies):.6f} Hartree\n",
            ])
        finally:
            if self.xyz_file is not None:
                self.xyz_file.close()

    def run(self):
        with timer("Scan"):
            self.run_scan()
            self._cleanup_opt_files(self.output)

    @staticmethod
    def _cleanup_opt_files(output_path):
        base = os.path.splitext(str(output_path))[0]
        for suffix in ("_opt.xyz", "_opt_traj.xyz"):
            Path(base + suffix).unlink(missing_ok=True)

    def _build_connectivity(self, atoms: Atoms):
        nl = NeighborList(natural_cutoffs(atoms), self_interaction=False, bothways=True)
        nl.update(atoms)
        adj = [set() for _ in range(len(atoms))]
        for i in range(len(atoms)):
            neigh, _ = nl.get_neighbors(i)
            for j in neigh:
                j = int(j)
                adj[i].add(j)
                adj[j].add(i)
        return adj

    def _fragment(self, start: int, blocked_edge=None):
        u, v = blocked_edge if blocked_edge else (None, None)
        stack, seen = [start], {start}
        while stack:
            i = stack.pop()
            for j in self._adj[i]:
                if blocked_edge is not None and ((i == u and j == v) or (i == v and j == u)):
                    continue
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return seen

    def _get_rigid_mask(self, con):
        n = len(self.atoms)
        idx = [a - 1 for a in con["atoms"]]
        ctype = con["type"]
        if ctype == "distance":
            a0, a1 = idx
            frag = self._fragment(a1, (a0, a1) if a1 in self._adj[a0] else None)
        elif ctype == "angle":
            _, a2, a3 = idx
            frag = self._fragment(a3, (a2, a3) if a3 in self._adj[a2] else None)
        elif ctype == "dihedral":
            _, a2, a3, a4 = idx
            frag = self._fragment(a4, (a2, a3) if a3 in self._adj[a2] else None)
        else:
            raise ValueError(ctype)
        return [i in frag for i in range(n)], *idx
