import os
from pathlib import Path
from typing import List, Optional

from ase import Atoms
from ase.constraints import FixInternals
from ase.neighborlist import NeighborList, natural_cutoffs

from ..jobABC import JobABC
from .._shared import write_xyz
from maple.function.timer import timer
from maple.function.read.filereader.pdb_reader import write_pdb_model


class Scan(JobABC):
    """N-dimensional relaxed/rigid scan (1D, 2D, 3D) with hierarchical continuous scanning."""

    def __init__(self, output: str, atoms: Atoms, method: str = "lbfgs",
                 constraints: Optional[list] = None, params: Optional[dict] = None):
        super().__init__(output)
        self.atoms, self.output = atoms, output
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
        self._initial_thresholds = {a: getattr(self.atoms, a, 1e10) for a in self._threshold_attrs}
        self.xyz_file, self._pdb_model_index = None, 0
        self.results = dict(coords_list=[], energies=[], iterations=[], converged=[], trajectory=None)

    def _convert_constraints(self, original_constraints: list) -> list:
        types = {4: "distance", 5: "angle", 6: "dihedral"}
        converted = []
        for c in original_constraints:
            ctype = types.get(len(c))
            if ctype is None:
                raise ValueError(f"Unsupported constraint format: {c}")
            converted.append({"type": ctype, "atoms": list(c[:-2]), "step": c[-2], "steps": c[-1]})
        return converted

    def _generate_scan_values(self) -> List[List[float]]:
        getters = {"distance": self.atoms.get_distance, "angle": self.atoms.get_angle, "dihedral": self.atoms.get_dihedral}
        out = []
        for con in self.constraints:
            fn = getters.get(con["type"])
            if fn is None:
                raise ValueError(f"Unknown constraint type: {con['type']}")
            init = fn(*[a - 1 for a in con["atoms"]])
            out.append([init + i * con["step"] for i in range(con["steps"] + 1)])
        return out

    def _build_fix_internals(self, current_values: List[float]) -> FixInternals:
        groups = {"distance": [], "angle": [], "dihedral": []}
        for val, con in zip(current_values, self.constraints):
            groups[con["type"]].append([val, [a - 1 for a in con["atoms"]]])
        return FixInternals(bonds=groups["distance"] or None, angles_deg=groups["angle"] or None,
                            dihedrals_deg=groups["dihedral"] or None)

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
        job = Optimization(params=params, output=self.output, atoms=atoms)
        atoms = job.run()
        self._opt_results = job.results
        return atoms

    def _record_result(self, atoms: Atoms, coord: List[float], coords_list: list, energies: list):
        if self.mode == "relaxed":
            e = float(self._opt_results["energy"])
            forces, iterations, converged = self._opt_results["forces"], self._opt_results["iterations"], self._opt_results["converged"]
        else:
            e = float(atoms.get_potential_energy(force_consistent=True))
            forces, iterations, converged = None, 0, None
        coord_str = "[" + ", ".join(f"{v:.4f}" for v in coord) + "]"
        prefix = f"Scanning combination {self._current_index}/{self._total_combinations}: {coord_str}"
        output_pdb = atoms.info.get("pdb_template")
        if output_pdb:
            self._pdb_model_index += 1
            write_pdb_model(self.xyz_file, atoms, output_pdb, model_index=self._pdb_model_index,
                            remark=f"{prefix}  Energy = {e:.10f}")
        else:
            write_xyz(self.xyz_file, [atoms], energies=[e], forces=[forces] if forces is not None else None, comments=[prefix])
        self.xyz_file.flush()
        coords_list.append(coord[:]); energies.append(e)
        self.results["iterations"].append(iterations); self.results["converged"].append(converged)
        if self.mode == "relaxed" and not converged:
            self.log_info([f"Scan point {self._current_index}: NOT converged after {iterations} iterations.\n"])
        if self.mode == "rigid":
            info = [f'\n{"Coordinates".center(70)}\n', "-" * 70 + "\n"]
            info.extend(f"{i:<4} {at.symbol:<2} {at.position[0]:>20.4f} {at.position[1]:>20.4f} {at.position[2]:>20.4f}\n"
                        for i, at in enumerate(atoms))
            info.append(f"\n\nEnergy:                {e:>12.6f}\n")
            self.log_info(info)

    def _eval_point(self, atoms_current: Atoms, coord: List[float], coords_list: list, energies: list) -> Atoms:
        self._current_index += 1
        self._print_progress(self._current_index, self._total_combinations, coord)
        atoms_current = self._apply_rigid_geometry(atoms_current, coord) if self.mode == "rigid" else self._apply_constraints(atoms_current, coord)
        atoms_current = self._run_optimizer(atoms_current)
        self._record_result(atoms_current, coord, coords_list, energies)
        return atoms_current

    def _scan_1d(self, scan_values: List[List[float]]):
        coords_list, energies, cur = [], [], self._safe_copy(self.atoms)
        for xv in scan_values[0]:
            cur = self._eval_point(cur, [xv], coords_list, energies)
        return coords_list, energies

    def _scan_2d(self, scan_values: List[List[float]]):
        x_vals, y_vals = scan_values[0], scan_values[1]
        coords_list, energies, grid = [], [], {}
        cur = self._safe_copy(self.atoms)
        for ix, xv in enumerate(x_vals):
            cur = self._eval_point(cur, [xv, y_vals[0]], coords_list, energies)
            grid[(ix, 0)] = self._safe_copy(cur)
        for ix, xv in enumerate(x_vals):
            cur = self._safe_copy(grid[(ix, 0)])
            for yv in y_vals[1:]:
                cur = self._eval_point(cur, [xv, yv], coords_list, energies)
        return coords_list, energies

    def _scan_3d(self, scan_values: List[List[float]]):
        x_vals, y_vals, z_vals = scan_values[0], scan_values[1], scan_values[2]
        coords_list, energies, grid = [], [], {}
        cur = self._safe_copy(self.atoms)
        for ix, xv in enumerate(x_vals):
            cur = self._eval_point(cur, [xv, y_vals[0], z_vals[0]], coords_list, energies)
            grid[(ix, 0)] = self._safe_copy(cur)
        for ix, xv in enumerate(x_vals):
            cur = self._safe_copy(grid[(ix, 0)])
            for iy, yv in enumerate(y_vals[1:], start=1):
                cur = self._eval_point(cur, [xv, yv, z_vals[0]], coords_list, energies)
                grid[(ix, iy)] = self._safe_copy(cur)
        for ix, xv in enumerate(x_vals):
            for iy, yv in enumerate(y_vals):
                cur = self._safe_copy(grid.pop((ix, iy)))
                for zv in z_vals[1:]:
                    cur = self._eval_point(cur, [xv, yv, zv], coords_list, energies)
        return coords_list, energies

    def run_scan(self):
        scan_values = self._generate_scan_values()
        self.results = dict(coords_list=[], energies=[], iterations=[], converged=[], trajectory=None)
        dim = len(scan_values)
        total = 1
        for v in scan_values:
            total *= len(v)
        self._total_combinations, self._current_index = total, 0
        base, _ = os.path.splitext(self.output)
        output_pdb = self.atoms.info.get("pdb_template")
        xyz_filename = base + ("_scan_final.pdb" if output_pdb else "_scan_final.xyz")
        self.results["trajectory"] = xyz_filename
        self._pdb_model_index = 0
        runners = {1: self._scan_1d, 2: self._scan_2d, 3: self._scan_3d}
        try:
            self.xyz_file = open(xyz_filename, "w")
            if dim not in runners:
                raise ValueError(f"Only 1D, 2D, 3D scans are supported, got {dim}D")
            coords_list, energies = runners[dim](scan_values)
            self.results.update(coords_list=coords_list, energies=energies)
            self.log_info(["\n", "=" * 70, f"\nScan completed! Total points: {len(energies)}",
                           f"Results saved to: {xyz_filename}\n",
                           f"Energy range: {min(energies):.6f} to {max(energies):.6f} Hartree\n"])
        finally:
            if self.xyz_file is not None:
                if output_pdb:
                    self.xyz_file.write("END\n")
                self.xyz_file.close()

    def run(self):
        with timer("Scan"):
            self.run_scan()
            self._cleanup_opt_files(self.output)

    @staticmethod
    def _cleanup_opt_files(output_path):
        base, _ = os.path.splitext(str(output_path))
        for suf in ("_opt.xyz", "_opt_traj.xyz", "_opt.pdb", "_opt_traj.pdb"):
            Path(base + suf).unlink(missing_ok=True)

    def _build_connectivity(self, atoms: Atoms):
        nl = NeighborList(natural_cutoffs(atoms), self_interaction=False, bothways=True)
        nl.update(atoms)
        adj = [set() for _ in range(len(atoms))]
        for i in range(len(atoms)):
            for j in nl.get_neighbors(i)[0]:
                j = int(j); adj[i].add(j); adj[j].add(i)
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
                    seen.add(j); stack.append(j)
        return seen

    def _mask_from_set(self, n, idx_set):
        return [i in idx_set for i in range(n)]

    def _get_rigid_mask(self, con):
        n, idx, ctype = len(self.atoms), [a - 1 for a in con["atoms"]], con["type"]
        if ctype == "distance":
            a0, a1 = idx; edge, start = (a0, a1), a1
        elif ctype == "angle":
            _, a2, a3 = idx; edge, start = (a2, a3), a3
        elif ctype == "dihedral":
            _, a2, a3, a4 = idx; edge, start = (a2, a3), a4
        else:
            raise ValueError(ctype)
        blocked = edge if edge[1] in self._adj[edge[0]] else None
        return (self._mask_from_set(n, self._fragment(start=start, blocked_edge=blocked)), *idx)
