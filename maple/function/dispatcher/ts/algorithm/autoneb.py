# -*- coding: utf-8 -*-
"""AutoNEB: Automated Nudged Elastic Band for multi-step reaction pathway exploration."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from ase import Atoms

from maple.function.utility import Molecules
from ...jobABC import JobABC
from ._common import (
    LBFGSDriver,
    check_endpoint_updates_3pt,
    compute_distances,
    copy_atoms_with_calc,
    determine_insertion_plan,
    eval_images_ef,
    insert_images_by_plan,
    kabsch_align,
    pack_internal,
    rms_force,
    run_idpp_smoothing,
    to_numpy_f64,
    unpack_internal,
    vec1d,
    write_all_images_xyz,
    write_xyz,
)
from .logger import log_info
from .neb import NEB, NEBParams, compute_dynamic_k, neb_forces


@dataclass
class AutoNEBParams:
    """Parameters for AutoNEB algorithm."""
    n_images: int = 20
    k_min: float = 0.03
    k_max: float = 0.3
    use_dynamic_k: bool = True
    k_decay: float = 0.5
    max_iter: int = 256
    lbfgs_m: int = 10
    step0: float = 2e-2
    ifidpp: int = 1
    ang_max: float = 0.3
    ang_iter: int = 20
    path_iter: int = 50
    min_e_drop: float = 0.001
    ep_iter: int = 30
    ep_e_drop: float = 0.0005
    autoneb_f_max_th: float = 9.5e-3
    autoneb_f_rms_th: float = 5e-3
    max_depth: int = 5
    max_paths: int = 10
    do_final_refine: bool = True
    final_refine_factor: float = 2.0
    final_refine_max_iter: int = 200
    final_refine_ep_iter: int = 20
    verbose: int = 1


@dataclass
class PathNode:
    """Node in the AutoNEB binary path tree."""
    path_id: str
    images: List[Atoms] = field(default_factory=list)
    energies: List[float] = field(default_factory=list)
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    status: str = "pending"
    depth: int = 0
    start_is_shared: bool = False
    end_is_shared: bool = False
    iteration: int = 0
    hei_idx: int = -1
    lbfgs_S: List[np.ndarray] = field(default_factory=list)
    lbfgs_Y: List[np.ndarray] = field(default_factory=list)
    lbfgs_rhos: List[float] = field(default_factory=list)


class AutoNEB(JobABC):
    """Automated NEB managing adaptive insertion, intermediate detection, and tree splitting."""

    def __init__(self, output: str, atoms_or_molecules, paras: Optional[dict] = None):
        super().__init__(output)
        if isinstance(atoms_or_molecules, Molecules):
            self.input_images = atoms_or_molecules.multiatoms
        elif isinstance(atoms_or_molecules, list):
            self.input_images = atoms_or_molecules
        else:
            raise ValueError("Please provide Molecules object or list of Atoms")
        if len(self.input_images) < 2:
            raise ValueError("Need at least 2 images (reactant + product)")
        self.params = self._init_params(AutoNEBParams, paras, ("autoneb", "AutoNEB", "ts"))
        self.path_tree: Dict[str, PathNode] = {}
        self.root_path_id = "root"
        self.global_iteration = 0
        self.all_intermediates: List[Atoms] = []
        self.all_ts: List[Atoms] = []
        self._log_params()

    _copy_atoms_with_calc = staticmethod(copy_atoms_with_calc)
    _compute_distances = staticmethod(compute_distances)
    _determine_insertion_plan = staticmethod(determine_insertion_plan)
    _insert_images_by_plan = staticmethod(insert_images_by_plan)
    _run_idpp_smoothing = staticmethod(run_idpp_smoothing)

    def _log_params(self):
        p = self.params
        log_info([
            "\n" + "=" * 70 + "\nAutoNEB Parameters\n" + "=" * 70 + "\n",
            f"n_images:            {p.n_images}\nang_max:             {p.ang_max} Angstrom\n",
            f"ang_iter:            {p.ang_iter}\npath_iter:           {p.path_iter}\n",
            f"min_e_drop:          {p.min_e_drop} Eh\nep_iter:             {p.ep_iter}\n",
            f"ep_e_drop:           {p.ep_e_drop} Eh\nautoneb_f_max_th:    {p.autoneb_f_max_th}\n",
            f"autoneb_f_rms_th:    {p.autoneb_f_rms_th}\nmax_depth:           {p.max_depth}\n",
            f"max_paths:           {p.max_paths}\ndo_final_refine:     {p.do_final_refine}\n",
            f"final_refine_factor: {p.final_refine_factor}\nfinal_refine_max_iter: {p.final_refine_max_iter}\n",
            "=" * 70 + "\n\n",
        ], self.output)

    def _get_energies(self, images: List[Atoms]) -> List[float]:
        return [float(at.get_potential_energy(force_consistent=True)) for at in images]

    def _springs(self, energies: List[float]) -> List[float]:
        p = self.params
        return compute_dynamic_k(energies, p.k_min, p.k_max, p.k_decay) if p.use_dynamic_k else [p.k_max] * len(energies)

    def _neb_step(
        self, images: List[Atoms], driver: LBFGSDriver, f_max_th: float, f_rms_th: float
    ) -> Tuple[bool, List[float], float, float, int]:
        """Run one batched L-BFGS NEB iteration; returns (converged, energies, maxfp, rmsfp, hei_idx)."""
        Es, raw_f = eval_images_ef(images)
        Fp_list, maxfp, hei_idx = neb_forces(images, Es, k_springs=self._springs(Es), raw_forces=raw_f)
        rmsfp = rms_force(Fp_list)
        if maxfp < f_max_th and rmsfp < f_rms_th:
            return True, Es, maxfp, rmsfp, hei_idx

        grads = [(-Fp_list[i]).reshape(-1) for i in range(1, len(images) - 1)]
        g = np.concatenate(grads) if grads else np.zeros(0)
        x = pack_internal(images)
        x_new = x + driver.step_limit(driver.two_loop(g))
        unpack_internal(x_new, images)

        new_Es, new_raw_f = eval_images_ef(images, endpoint_e0=Es[0], endpoint_e1=Es[-1])
        new_Fp, new_maxfp, new_hei = neb_forces(images, new_Es, k_springs=self._springs(new_Es), raw_forces=new_raw_f)
        new_grads = [(-new_Fp[i]).reshape(-1) for i in range(1, len(images) - 1)]
        g_new = np.concatenate(new_grads) if new_grads else np.zeros(0)
        if g.size:
            driver.update(x_new - x, g_new - g)
        return False, new_Es, new_maxfp, rms_force(new_Fp), new_hei

    def _init_root_path(self):
        images = [copy_atoms_with_calc(img) for img in self.input_images]
        ref = to_numpy_f64(images[0].get_positions())
        for i in range(1, len(images)):
            Qa, _, _, _ = kabsch_align(ref, to_numpy_f64(images[i].get_positions()))
            images[i].set_positions(Qa)
        n_required = self.params.n_images + 2
        if len(images) < n_required:
            images = self._interpolate_images(images, n_required)
        energies = self._get_energies(images)
        self.path_tree[self.root_path_id] = PathNode(path_id=self.root_path_id, images=images, energies=energies)
        log_info([
            f"\nInitialized root path with {len(images)} images.\n",
            f"Energy range: {min(energies):.6f} to {max(energies):.6f} Eh\n",
        ], self.output)

    def _interpolate_images(self, images: List[Atoms], n_target: int) -> List[Atoms]:
        if len(images) >= n_target:
            return images
        plan = determine_insertion_plan(compute_distances(images), n_target - len(images))
        new_images = insert_images_by_plan(images, plan)
        if self.params.ifidpp == 1 and len(new_images) > 2:
            new_images = run_idpp_smoothing(new_images)
        return new_images

    def _reset_driver(self, node: PathNode) -> None:
        node._driver = None
        node.lbfgs_S, node.lbfgs_Y, node.lbfgs_rhos = [], [], []

    def _run_single_path_iteration(self, path_id: str) -> Tuple[bool, float, float]:
        node = self.path_tree[path_id]
        p = self.params
        if not getattr(node, "_driver", None):
            node._driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
            if node.lbfgs_S:
                node._driver.S, node._driver.Y, node._driver.rhos = node.lbfgs_S, node.lbfgs_Y, node.lbfgs_rhos
        converged, Es, maxfp, rmsfp, hei_idx = self._neb_step(
            node.images, node._driver, p.autoneb_f_max_th, p.autoneb_f_rms_th
        )
        node.energies, node.hei_idx = Es, hei_idx
        if not converged:
            node.lbfgs_S = list(node._driver.S)
            node.lbfgs_Y = list(node._driver.Y)
            node.lbfgs_rhos = list(node._driver.rhos)
            node.iteration += 1
        return converged, maxfp, rmsfp

    def _check_adaptive_insertion(self, path_id: str) -> bool:
        node = self.path_tree[path_id]
        p = self.params
        plan = [
            (i, int(math.ceil(d / p.ang_max)) - 1)
            for i, d in enumerate(compute_distances(node.images))
            if d > p.ang_max and int(math.ceil(d / p.ang_max)) - 1 > 0
        ]
        if not plan:
            return False
        log_info([f"\n[Path {path_id}] Adaptive insertion: adding {sum(n for _, n in plan)} image(s)\n"], self.output)
        new_images = insert_images_by_plan(node.images, plan)
        if p.ifidpp == 1:
            new_images = run_idpp_smoothing(new_images)
        node.images = new_images
        node.energies = self._get_energies(new_images)
        self._reset_driver(node)
        return True

    def _detect_local_minima(self, path_id: str) -> List[int]:
        Es, drop = self.path_tree[path_id].energies, self.params.min_e_drop
        return [i for i in range(2, len(Es) - 2) if (Es[i - 1] - Es[i] > drop) and (Es[i + 1] - Es[i] > drop)]

    def _split_path(self, path_id: str, split_idx: int):
        parent = self.path_tree[path_id]
        if parent.depth >= self.params.max_depth:
            log_info([f"\n[Path {path_id}] Max depth reached, skipping split.\n"], self.output)
            return
        if len(self.path_tree) >= self.params.max_paths:
            log_info([f"\n[Path {path_id}] Max paths reached, skipping split.\n"], self.output)
            return
        parent.status = "split"
        c1_id, c2_id = f"{path_id}_L", f"{path_id}_R"
        c1 = PathNode(
            path_id=c1_id, images=[copy_atoms_with_calc(im) for im in parent.images[:split_idx + 1]],
            energies=parent.energies[:split_idx + 1], parent=path_id, depth=parent.depth + 1,
            start_is_shared=parent.start_is_shared, end_is_shared=True,
        )
        c2 = PathNode(
            path_id=c2_id, images=[copy_atoms_with_calc(im) for im in parent.images[split_idx:]],
            energies=parent.energies[split_idx:], parent=path_id, depth=parent.depth + 1,
            start_is_shared=True, end_is_shared=parent.end_is_shared,
        )
        parent.children = [c1_id, c2_id]
        self.path_tree[c1_id], self.path_tree[c2_id] = c1, c2
        self.all_intermediates.append(copy_atoms_with_calc(parent.images[split_idx]))
        log_info([
            f"\n{'='*70}\nPath Split: {path_id} at index {split_idx}\n{'='*70}\n",
            f"Intermediate energy: {parent.energies[split_idx]:.6f} Eh\n",
            f"Created paths: {c1_id} ({len(c1.images)} images), {c2_id} ({len(c2.images)} images)\n",
        ], self.output)

    def _check_endpoint_updates(self, path_id: str) -> Tuple[Optional[int], Optional[int]]:
        return check_endpoint_updates_3pt(self.path_tree[path_id].energies, self.params.ep_e_drop)

    def _check_endpoint_updates_global(self, images: List[Atoms], energies: List[float]) -> Tuple[Optional[int], Optional[int]]:
        return check_endpoint_updates_3pt(energies, self.params.ep_e_drop)

    def _update_endpoint(self, path_id: str, which_end: str, new_idx: int):
        node = self.path_tree[path_id]
        if which_end == "start":
            node.images, node.energies = node.images[new_idx:], node.energies[new_idx:]
            log_info([f"\n[Path {path_id}] Updated start point to index {new_idx}, energy: {node.energies[0]:.6f} Eh\n"], self.output)
            if node.start_is_shared and node.parent:
                self._sync_shared_endpoint(path_id, "start", node.images[0])
        elif which_end == "end":
            node.images, node.energies = node.images[:new_idx + 1], node.energies[:new_idx + 1]
            log_info([f"\n[Path {path_id}] Updated end point to index {new_idx}, energy: {node.energies[-1]:.6f} Eh\n"], self.output)
            if node.end_is_shared and node.parent:
                self._sync_shared_endpoint(path_id, "end", node.images[-1])
        self._reset_driver(node)

    def _sync_shared_endpoint(self, path_id: str, which_end: str, new_point: Atoms):
        node = self.path_tree[path_id]
        if not node.parent:
            return
        for sib_id in self.path_tree[node.parent].children:
            if sib_id == path_id:
                continue
            sib = self.path_tree[sib_id]
            idx = -1 if (which_end == "start" and sib.end_is_shared) else (0 if (which_end == "end" and sib.start_is_shared) else None)
            if idx is not None:
                sib.images[idx] = copy_atoms_with_calc(new_point)
                sib.energies[idx] = float(new_point.get_potential_energy(force_consistent=True))
                sib.status = "needs_reopt"
                log_info([f"[Path {sib_id}] Marked for re-optimization (shared endpoint updated)\n"], self.output)

    def _leaf_ids(self, path_id: Optional[str] = None) -> List[str]:
        pid = self.root_path_id if path_id is None else path_id
        node = self.path_tree[pid]
        if node.status == "split":
            out: List[str] = []
            for c in node.children:
                out.extend(self._leaf_ids(c))
            return out
        return [pid]

    def _select_next_path(self) -> Optional[str]:
        for pid in self._leaf_ids():
            if self.path_tree[pid].status in ("pending", "running", "needs_reopt"):
                return pid
        return None

    def _all_leaves_converged(self) -> bool:
        return all(self.path_tree[pid].status == "converged" for pid in self._leaf_ids())

    def _merge_global_mep(self) -> Tuple[List[Atoms], List[float]]:
        global_images: List[Atoms] = []
        global_energies: List[float] = []
        for i, lid in enumerate(self._leaf_ids()):
            node = self.path_tree[lid]
            start = 0 if i == 0 else 1
            global_images.extend(node.images[start:])
            global_energies.extend(node.energies[start:])
        return global_images, global_energies

    def _run_final_refinement(self, images: List[Atoms], energies: List[float]) -> Tuple[List[Atoms], List[float]]:
        p = self.params
        if len(images) < 4:
            return images, energies
        ref_images = [copy_atoms_with_calc(img) for img in images]
        f_max_th = p.autoneb_f_max_th * p.final_refine_factor
        f_rms_th = p.autoneb_f_rms_th * p.final_refine_factor
        log_info([
            f"Final refinement: {len(ref_images)} images\n",
            f"Convergence: f_max < {f_max_th:.6f}, f_rms < {f_rms_th:.6f}\n",
            f"Max iterations: {p.final_refine_max_iter}\n",
        ], self.output)

        driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
        converged = False
        cur_energies = energies
        for iteration in range(1, p.final_refine_max_iter + 1):
            converged, cur_energies, maxfp, rmsfp, hei_idx = self._neb_step(ref_images, driver, f_max_th, f_rms_th)
            if iteration % 10 == 0 or iteration == 1:
                log_info([
                    f"  Refine Iter {iteration:4d}  HEI={hei_idx}  dE={cur_energies[hei_idx] - cur_energies[0]:.6f}  "
                    f"max|Fp|={maxfp:.6f}  RMS(Fp)={rmsfp:.6f}\n"
                ], self.output)
            if converged:
                log_info([f"\nFinal refinement converged after {iteration} iterations.\n"], self.output)
                break
            if iteration % p.final_refine_ep_iter == 0:
                new_start, new_end = check_endpoint_updates_3pt(cur_energies, p.ep_e_drop)
                if new_start is not None:
                    log_info([f"\n[Final Refine] Updated start to index {new_start}, energy: {cur_energies[new_start]:.6f} Eh\n"], self.output)
                    ref_images = ref_images[new_start:]
                    driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
                if new_end is not None:
                    log_info([f"\n[Final Refine] Updated end to index {new_end}, energy: {cur_energies[new_end]:.6f} Eh\n"], self.output)
                    ref_images = ref_images[:new_end + 1]
                    driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)

        if not converged:
            log_info([f"\nFinal refinement reached max iterations ({p.final_refine_max_iter}).\n"], self.output)
        return ref_images, self._get_energies(ref_images)

    def _collect_all_ts(self):
        self.all_ts = [
            copy_atoms_with_calc(self.path_tree[lid].images[self.path_tree[lid].hei_idx])
            for lid in self._leaf_ids()
            if self.path_tree[lid].status == "converged" and self.path_tree[lid].hei_idx > 0
        ]

    def _write_outputs(self):
        base, _ = os.path.splitext(self.output)
        if getattr(self, "final_images", None):
            global_images, global_energies = self.final_images, self.final_energies
        else:
            global_images, global_energies = self._merge_global_mep()

        mep_file = base + "_autoneb_global_mep.xyz"
        write_xyz(mep_file, global_images, energies=global_energies)
        log_info([f"\nWrote global MEP to: {mep_file}\n"], self.output)

        if self.all_intermediates:
            int_file = base + "_autoneb_intermediates.xyz"
            write_xyz(int_file, self.all_intermediates, energies=self._get_energies(self.all_intermediates))
            log_info([f"Wrote intermediates to: {int_file}\n"], self.output)

        self._collect_all_ts()
        if self.all_ts:
            ts_file = base + "_autoneb_ts_list.xyz"
            write_xyz(ts_file, self.all_ts, energies=self._get_energies(self.all_ts))
            log_info([f"Wrote transition states to: {ts_file}\n"], self.output)

        tree_file = base + "_autoneb_tree.json"
        tree_data = {
            pid: {
                "status": node.status, "depth": node.depth, "n_images": len(node.images),
                "parent": node.parent, "children": node.children, "hei_idx": node.hei_idx,
                "iteration": node.iteration,
            }
            for pid, node in self.path_tree.items()
        }
        with open(tree_file, "w") as f:
            json.dump(tree_data, f, indent=2)
        log_info([f"Wrote path tree to: {tree_file}\n"], self.output)

        for lid in self._leaf_ids():
            node = self.path_tree[lid]
            if node.status == "converged":
                write_xyz(base + f"_autoneb_path_{lid}_mep.xyz", node.images, energies=node.energies)

    def _print_path_summary(self, path_id: str):
        node = self.path_tree[path_id]
        Es = node.energies
        hei_idx = node.hei_idx if node.hei_idx > 0 else max(range(1, len(Es) - 1), key=lambda i: Es[i])
        log_info([
            f"\n[Path {path_id}] Summary:\n  Images: {len(node.images)}, Iterations: {node.iteration}\n",
            f"  HEI index: {hei_idx}\n  Forward barrier: {(Es[hei_idx] - Es[0]) * 627.509:.2f} kcal/mol\n",
            f"  Reaction energy: {(Es[-1] - Es[0]) * 627.509:.2f} kcal/mol\n",
        ], self.output)

    def run(self):
        log_info(["\n" + "=" * 70 + "\nStarting AutoNEB Optimization\n" + "=" * 70 + "\n"], self.output)
        self._init_root_path()
        p = self.params
        while self.global_iteration < p.max_iter * p.max_paths:
            self.global_iteration += 1
            if self._all_leaves_converged():
                log_info(["\nAll paths converged!\n"], self.output)
                break
            path_id = self._select_next_path()
            if path_id is None:
                log_info(["\nNo more paths to optimize.\n"], self.output)
                break
            node = self.path_tree[path_id]
            if node.status in ("pending", "needs_reopt"):
                node.status = "running"
                log_info([f"\n{'-'*70}\nOptimizing path: {path_id} (depth={node.depth}, images={len(node.images)})\n{'-'*70}\n"], self.output)

            converged, maxfp, rmsfp = self._run_single_path_iteration(path_id)
            if node.iteration % 10 == 0 and node.iteration > 0:
                hei = node.hei_idx if node.hei_idx > 0 else 1
                log_info([
                    f"  Iter {node.iteration:4d}  HEI={hei}  dE={node.energies[hei] - node.energies[0]:.6f}  "
                    f"max|Fp|={maxfp:.6f}  RMS(Fp)={rmsfp:.6f}\n"
                ], self.output)
            if converged:
                node.status = "converged"
                log_info([f"\n[Path {path_id}] Converged after {node.iteration} iterations.\n"], self.output)
                self._print_path_summary(path_id)
                continue
            if node.iteration % p.ang_iter == 0 and node.iteration > 0:
                self._check_adaptive_insertion(path_id)
            if node.iteration % p.path_iter == 0 and node.iteration > 0:
                minima = self._detect_local_minima(path_id)
                if minima:
                    self._split_path(path_id, minima[0])
                    continue
            if node.iteration % p.ep_iter == 0 and node.iteration > 0:
                new_start, new_end = self._check_endpoint_updates(path_id)
                if new_start is not None:
                    self._update_endpoint(path_id, "start", new_start)
                if new_end is not None:
                    self._update_endpoint(path_id, "end", new_end)
            if node.iteration >= p.max_iter:
                log_info([f"\n[Path {path_id}] Reached max iterations ({p.max_iter}).\n"], self.output)
                node.status = "converged"
                self._print_path_summary(path_id)

        log_info([
            "\n" + "=" * 70 + "\nAutoNEB Tree Optimization Complete\n" + "=" * 70 + "\n",
            f"Total global iterations: {self.global_iteration}\nTotal paths: {len(self.path_tree)}\n",
            f"Intermediates found: {len(self.all_intermediates)}\n",
        ], self.output)
        global_images, global_energies = self._merge_global_mep()
        if p.do_final_refine and len(global_images) > 3:
            log_info(["\n" + "=" * 70 + "\nStarting Final Global MEP Refinement\n" + "=" * 70 + "\n"], self.output)
            global_images, global_energies = self._run_final_refinement(global_images, global_energies)
        self.final_images, self.final_energies = global_images, global_energies
        self._write_outputs()
        log_info([
            "\nGlobal MEP Summary:\n",
            f"  Total images: {len(global_images)}\n",
            f"  Energy range: {min(global_energies):.6f} to {max(global_energies):.6f} Eh\n",
            f"  Overall barrier: {(max(global_energies) - global_energies[0]) * 627.509:.2f} kcal/mol\n",
        ], self.output)
