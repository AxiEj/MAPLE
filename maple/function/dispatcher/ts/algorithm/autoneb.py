# -*- coding: utf-8 -*-
"""AutoNEB: automated multi-step reaction pathway exploration with adaptive insertion and splitting."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms

from maple.function.calculator._batch import energy_forces_images
from maple.function.utility import Molecules
from ...jobABC import JobABC
from .logger import log_info
from .neb import (
    LBFGSDriver,
    _compute_image_distances,
    _determine_insertion_plan,
    _insert_images_by_plan,
    compute_dynamic_k,
    kabsch_align,
    neb_forces,
    rms_force,
    run_idpp_smoothing,
    to_numpy_f64,
    write_xyz,
)


@dataclass
class AutoNEBParams:
    batch_size: Optional[int] = None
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
    path_id: str
    images: List[Atoms] = field(default_factory=list)
    energies: List[float] = field(default_factory=list)
    forces: List[np.ndarray] = field(default_factory=list)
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
        self.intermediate_energies, self.intermediate_forces = [], []
        self.ts_energies, self.ts_forces = [], []
        self._log_params()

    def _log_params(self):
        p = self.params
        log_info([
            f"\n{'='*70}\nAutoNEB Parameters\n{'='*70}\n",
            f"n_images:            {p.n_images}\nang_max:             {p.ang_max} Angstrom\nang_iter:            {p.ang_iter}\n",
            f"path_iter:           {p.path_iter}\nmin_e_drop:          {p.min_e_drop} Eh\nep_iter:             {p.ep_iter}\n",
            f"ep_e_drop:           {p.ep_e_drop} Eh\nautoneb_f_max_th:    {p.autoneb_f_max_th}\nautoneb_f_rms_th:    {p.autoneb_f_rms_th}\n",
            f"max_depth:           {p.max_depth}\nmax_paths:           {p.max_paths}\ndo_final_refine:     {p.do_final_refine}\n",
            f"final_refine_factor: {p.final_refine_factor}\nfinal_refine_max_iter: {p.final_refine_max_iter}\n{'='*70}\n\n",
        ], self.output)

    @staticmethod
    def _copy_atoms_with_calc(atoms: Atoms) -> Atoms:
        a = atoms.copy(); a.calc = atoms.calc
        return a

    def _k_springs(self, energies: List[float]) -> List[float]:
        p = self.params
        return compute_dynamic_k(energies, p.k_min, p.k_max, p.k_decay) if p.use_dynamic_k else [p.k_max] * len(energies)

    def _step_images(self, images: List[Atoms], driver: LBFGSDriver, f_max_th: float, f_rms_th: float):
        p = self.params
        energies, raw_forces = energy_forces_images(images, p.batch_size)
        energies = list(energies)
        Fp_list, maxfp, hei_idx = neb_forces(images, energies, k_springs=self._k_springs(energies), raw_forces=raw_forces)
        rmsfp = rms_force(Fp_list)
        if maxfp < f_max_th and rmsfp < f_rms_th:
            return True, energies, raw_forces, maxfp, rmsfp, hei_idx
        g = np.concatenate([(-Fp_list[i]).reshape(-1) for i in range(1, len(images) - 1)]) if len(images) > 2 else np.zeros(0)
        x = np.concatenate([to_numpy_f64(img.get_positions()).reshape(-1) for img in images[1:-1]]) if len(images) > 2 else np.zeros(0)
        x_new = x + driver.step_limit(driver.two_loop(g))
        off = 0
        for img in images[1:-1]:
            n = len(img) * 3
            img.set_positions(x_new[off:off + n].reshape(-1, 3))
            off += n
        new_e, new_f = energy_forces_images(images, p.batch_size)
        new_e = list(new_e)
        new_Fp, _, _ = neb_forces(images, new_e, k_springs=self._k_springs(new_e), raw_forces=new_f)
        g_new = np.concatenate([(-new_Fp[i]).reshape(-1) for i in range(1, len(images) - 1)]) if len(images) > 2 else np.zeros(0)
        if len(g) > 0:
            driver.update(x_new - x, g_new - g)
        return False, new_e, new_f, maxfp, rmsfp, hei_idx

    def _init_root_path(self):
        images = [self._copy_atoms_with_calc(img) for img in self.input_images]
        ref = to_numpy_f64(images[0].get_positions())
        for img in images[1:]:
            qa, _, _, _ = kabsch_align(ref, to_numpy_f64(img.get_positions()))
            img.set_positions(qa)
        n_req = self.params.n_images + 2
        if len(images) < n_req:
            images = self._interpolate_images(images, n_req)
        energies = energy_forces_images(images, self.params.batch_size)[0].tolist()
        self.path_tree[self.root_path_id] = PathNode(path_id=self.root_path_id, images=images, energies=energies)
        log_info([f"\nInitialized root path with {len(images)} images.\nEnergy range: {min(energies):.6f} to {max(energies):.6f} Eh\n"], self.output)

    def _interpolate_images(self, images: List[Atoms], n_target: int) -> List[Atoms]:
        if len(images) >= n_target:
            return images
        plan = _determine_insertion_plan(_compute_image_distances(images), n_target - len(images))
        new_images = _insert_images_by_plan(images, plan)
        if self.params.ifidpp == 1 and len(new_images) > 2:
            new_images = run_idpp_smoothing(new_images, use_lbfgs=False)
        return new_images

    def _run_single_path_iteration(self, path_id: str) -> bool:
        node, p = self.path_tree[path_id], self.params
        if not getattr(node, "_driver", None):
            node._driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
            if node.lbfgs_S:
                node._driver.S, node._driver.Y, node._driver.rhos = node.lbfgs_S, node.lbfgs_Y, node.lbfgs_rhos
        conv, energies, forces, _, _, hei = self._step_images(node.images, node._driver, p.autoneb_f_max_th, p.autoneb_f_rms_th)
        node.energies, node.forces, node.hei_idx = energies, forces, hei
        if conv:
            return True
        node.lbfgs_S, node.lbfgs_Y, node.lbfgs_rhos = list(node._driver.S), list(node._driver.Y), list(node._driver.rhos)
        node.iteration += 1
        return False

    def _check_adaptive_insertion(self, path_id: str) -> bool:
        node, p = self.path_tree[path_id], self.params
        plan = [(i, int(math.ceil(d / p.ang_max)) - 1) for i, d in enumerate(_compute_image_distances(node.images)) if d > p.ang_max and int(math.ceil(d / p.ang_max)) - 1 > 0]
        if not plan:
            return False
        log_info([f"\n[Path {path_id}] Adaptive insertion: adding {sum(n for _, n in plan)} image(s)\n"], self.output)
        new_imgs = _insert_images_by_plan(node.images, plan)
        if p.ifidpp == 1:
            new_imgs = run_idpp_smoothing(new_imgs, use_lbfgs=False)
        node.images = new_imgs
        es, node.forces = energy_forces_images(new_imgs, p.batch_size)
        node.energies = list(es)
        node._driver = None; node.lbfgs_S, node.lbfgs_Y, node.lbfgs_rhos = [], [], []
        return True

    def _detect_local_minima(self, path_id: str) -> List[int]:
        es, drop = self.path_tree[path_id].energies, self.params.min_e_drop
        return [i for i in range(2, len(es) - 2) if (es[i - 1] - es[i] > drop) and (es[i + 1] - es[i] > drop)]

    def _split_path(self, path_id: str, split_idx: int):
        parent = self.path_tree[path_id]
        if parent.depth >= self.params.max_depth or len(self.path_tree) >= self.params.max_paths:
            log_info([f"\n[Path {path_id}] Max depth/paths reached, skipping split.\n"], self.output)
            return
        parent.status = "split"
        c1_id, c2_id = f"{path_id}_L", f"{path_id}_R"
        c1 = PathNode(c1_id, [self._copy_atoms_with_calc(x) for x in parent.images[:split_idx + 1]],
                      parent.energies[:split_idx + 1], parent.forces[:split_idx + 1], path_id, [], "pending", parent.depth + 1, parent.start_is_shared, True)
        c2 = PathNode(c2_id, [self._copy_atoms_with_calc(x) for x in parent.images[split_idx:]],
                      parent.energies[split_idx:], parent.forces[split_idx:], path_id, [], "pending", parent.depth + 1, True, parent.end_is_shared)
        parent.children = [c1_id, c2_id]
        self.path_tree[c1_id], self.path_tree[c2_id] = c1, c2
        self.all_intermediates.append(self._copy_atoms_with_calc(parent.images[split_idx]))
        self.intermediate_energies.append(parent.energies[split_idx])
        self.intermediate_forces.append(parent.forces[split_idx].copy())
        log_info([f"\n{'='*70}\nPath Split: {path_id} at index {split_idx}\n{'='*70}\nIntermediate energy: {parent.energies[split_idx]:.6f} Eh\nCreated paths: {c1_id} ({len(c1.images)} images), {c2_id} ({len(c2.images)} images)\n"], self.output)

    def _check_endpoint_updates_energies(self, energies: List[float]) -> Tuple[Optional[int], Optional[int]]:
        n, drop = len(energies), self.params.ep_e_drop
        if n < 4:
            return None, None
        new_start = (2 if energies[2] < energies[1] - drop else 1) if energies[1] < energies[0] - drop else None
        new_end = (n - 3 if energies[-3] < energies[-2] - drop else n - 2) if energies[-2] < energies[-1] - drop else None
        return new_start, new_end

    def _update_endpoint(self, path_id: str, which_end: str, new_idx: int):
        node = self.path_tree[path_id]
        if which_end == "start":
            node.images, node.energies, node.forces = node.images[new_idx:], node.energies[new_idx:], node.forces[new_idx:]
            log_info([f"\n[Path {path_id}] Updated start point to index {new_idx}, energy: {node.energies[0]:.6f} Eh\n"], self.output)
            if node.start_is_shared and node.parent:
                self._sync_shared_endpoint(path_id, "start", node.images[0])
        elif which_end == "end":
            node.images, node.energies, node.forces = node.images[:new_idx + 1], node.energies[:new_idx + 1], node.forces[:new_idx + 1]
            log_info([f"\n[Path {path_id}] Updated end point to index {new_idx}, energy: {node.energies[-1]:.6f} Eh\n"], self.output)
            if node.end_is_shared and node.parent:
                self._sync_shared_endpoint(path_id, "end", node.images[-1])
        node._driver = None; node.lbfgs_S, node.lbfgs_Y, node.lbfgs_rhos = [], [], []

    def _sync_shared_endpoint(self, path_id: str, which_end: str, new_point: Atoms):
        node = self.path_tree[path_id]
        for sib_id in [c for c in self.path_tree[node.parent].children if c != path_id]:
            sib = self.path_tree[sib_id]
            if which_end == "start" and sib.end_is_shared:
                sib.images[-1], sib.energies[-1], sib.forces[-1], sib.status = self._copy_atoms_with_calc(new_point), node.energies[0], node.forces[0].copy(), "needs_reopt"
                log_info([f"[Path {sib_id}] Marked for re-optimization (shared endpoint updated)\n"], self.output)
            elif which_end == "end" and sib.start_is_shared:
                sib.images[0], sib.energies[0], sib.forces[0], sib.status = self._copy_atoms_with_calc(new_point), node.energies[-1], node.forces[-1].copy(), "needs_reopt"
                log_info([f"[Path {sib_id}] Marked for re-optimization (shared endpoint updated)\n"], self.output)

    def _leaves(self, pid: str = None) -> List[str]:
        node = self.path_tree[self.root_path_id if pid is None else pid]
        return [leaf for c in node.children for leaf in self._leaves(c)] if node.status == "split" else [node.path_id]

    def _select_next_path(self) -> Optional[str]:
        return next((pid for pid in self._leaves() if self.path_tree[pid].status in ("pending", "running", "needs_reopt")), None)

    def _all_leaves_converged(self) -> bool:
        return all(self.path_tree[pid].status == "converged" for pid in self._leaves())

    def _merge_global_mep(self) -> Tuple[List[Atoms], List[float]]:
        imgs, es = [], []
        for i, lid in enumerate(self._leaves()):
            n = self.path_tree[lid]
            imgs.extend(n.images if i == 0 else n.images[1:])
            es.extend(n.energies if i == 0 else n.energies[1:])
        return imgs, es

    def _run_final_refinement(self, images: List[Atoms], energies: List[float]) -> Tuple[List[Atoms], List[float]]:
        p = self.params
        if len(images) < 4:
            return images, energies
        ref = [self._copy_atoms_with_calc(img) for img in images]
        f_max_th, f_rms_th = p.autoneb_f_max_th * p.final_refine_factor, p.autoneb_f_rms_th * p.final_refine_factor
        log_info([f"Final refinement: {len(ref)} images\nConvergence: f_max < {f_max_th:.6f}, f_rms < {f_rms_th:.6f}\nMax iterations: {p.final_refine_max_iter}\n"], self.output)
        driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
        converged = False
        for it in range(1, p.final_refine_max_iter + 1):
            conv, es, _, maxfp, rmsfp, hei = self._step_images(ref, driver, f_max_th, f_rms_th)
            if it % 10 == 0 or it == 1:
                log_info([f"  Refine Iter {it:4d}  HEI={hei}  dE={es[hei] - es[0]:.6f}  max|Fp|={maxfp:.6f}  RMS(Fp)={rmsfp:.6f}\n"], self.output)
            if conv:
                log_info([f"\nFinal refinement converged after {it} iterations.\n"], self.output)
                converged = True
                break
            if it % p.final_refine_ep_iter == 0:
                ns, ne = self._check_endpoint_updates_energies(es)
                if ns is not None:
                    ref = ref[ns:]; driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
                if ne is not None:
                    ref = ref[:ne + 1]; driver = LBFGSDriver(m=p.lbfgs_m, curvature=70.0, maxstep=p.step0)
        if not converged:
            log_info([f"\nFinal refinement reached max iterations ({p.final_refine_max_iter}).\n"], self.output)
        return ref, energy_forces_images(ref, p.batch_size)[0].tolist()

    def _write_outputs(self):
        base, _ = os.path.splitext(self.output)
        g_imgs, g_es = (self.final_images, self.final_energies) if getattr(self, "final_images", None) else self._merge_global_mep()
        _ext = lambda imgs: ".pdb" if imgs and imgs[0].info.get("pdb_template") else ".xyz"
        mep_file = base + "_autoneb_global_mep" + _ext(g_imgs)
        write_xyz(mep_file, g_imgs, energies=g_es, forces=self.final_forces)
        log_info([f"\nWrote global MEP to: {mep_file}\n"], self.output)
        if self.all_intermediates:
            f = base + "_autoneb_intermediates" + _ext(self.all_intermediates)
            write_xyz(f, self.all_intermediates, energies=self.intermediate_energies, forces=self.intermediate_forces)
            log_info([f"Wrote intermediates to: {f}\n"], self.output)
        self.all_ts, self.ts_energies, self.ts_forces = [], [], []
        for pid in self._leaves():
            n = self.path_tree[pid]
            if n.status == "converged":
                write_xyz(base + f"_autoneb_path_{pid}_mep" + _ext(n.images), n.images, energies=n.energies, forces=n.forces)
                if n.hei_idx > 0:
                    self.all_ts.append(self._copy_atoms_with_calc(n.images[n.hei_idx]))
                    self.ts_energies.append(n.energies[n.hei_idx]); self.ts_forces.append(n.forces[n.hei_idx])
        if self.all_ts:
            f = base + "_autoneb_ts_list" + _ext(self.all_ts)
            write_xyz(f, self.all_ts, energies=self.ts_energies, forces=self.ts_forces)
            log_info([f"Wrote transition states to: {f}\n"], self.output)
        tree_file = base + "_autoneb_tree.json"
        with open(tree_file, "w") as f:
            json.dump({pid: {"status": n.status, "depth": n.depth, "n_images": len(n.images), "parent": n.parent, "children": n.children, "hei_idx": n.hei_idx, "iteration": n.iteration} for pid, n in self.path_tree.items()}, f, indent=2)
        log_info([f"Wrote path tree to: {tree_file}\n"], self.output)

    def _print_path_summary(self, path_id: str):
        n = self.path_tree[path_id]
        es = n.energies
        hei = n.hei_idx if n.hei_idx > 0 else max(range(1, len(es) - 1), key=lambda i: es[i])
        log_info([f"\n[Path {path_id}] Summary:\n  Images: {len(n.images)}, Iterations: {n.iteration}\n  HEI index: {hei}\n",
                  f"  Forward barrier: {(es[hei] - es[0]) * 627.509:.2f} kcal/mol\n  Reaction energy: {(es[-1] - es[0]) * 627.509:.2f} kcal/mol\n"], self.output)

    def run(self):
        log_info([f"\n{'='*70}\nStarting AutoNEB Optimization\n{'='*70}\n"], self.output)
        self._init_root_path()
        p = self.params
        while self.global_iteration < p.max_iter * p.max_paths:
            self.global_iteration += 1
            if self._all_leaves_converged():
                log_info(["\nAll paths converged!\n"], self.output)
                break
            pid = self._select_next_path()
            if pid is None:
                log_info(["\nNo more paths to optimize.\n"], self.output)
                break
            node = self.path_tree[pid]
            if node.status in ("pending", "needs_reopt"):
                node.status = "running"
                log_info([f"\n{'-'*70}\nOptimizing path: {pid} (depth={node.depth}, images={len(node.images)})\n{'-'*70}\n"], self.output)
            if self._run_single_path_iteration(pid):
                node.status = "converged"
                log_info([f"\n[Path {pid}] Converged after {node.iteration} iterations.\n"], self.output)
                self._print_path_summary(pid)
                continue
            if node.iteration % 10 == 0:
                es, hei = node.energies, node.hei_idx if node.hei_idx > 0 else 1
                Fp, maxfp, _ = neb_forces(node.images, es, k_springs=self._k_springs(es), raw_forces=node.forces)
                log_info([f"  Iter {node.iteration:4d}  HEI={hei}  dE={es[hei] - es[0]:.6f}  max|Fp|={maxfp:.6f}  RMS(Fp)={rms_force(Fp):.6f}\n"], self.output)
            if node.iteration > 0 and node.iteration % p.ang_iter == 0:
                self._check_adaptive_insertion(pid)
            if node.iteration > 0 and node.iteration % p.path_iter == 0:
                minima = self._detect_local_minima(pid)
                if minima:
                    self._split_path(pid, minima[0])
                    continue
            if node.iteration > 0 and node.iteration % p.ep_iter == 0:
                ns, ne = self._check_endpoint_updates_energies(node.energies)
                if ns is not None: self._update_endpoint(pid, "start", ns)
                if ne is not None: self._update_endpoint(pid, "end", ne)
            if node.iteration >= p.max_iter:
                log_info([f"\n[Path {pid}] Reached max iterations ({p.max_iter}).\n"], self.output)
                node.status = "converged"
                self._print_path_summary(pid)

        log_info([f"\n{'='*70}\nAutoNEB Tree Optimization Complete\n{'='*70}\nTotal global iterations: {self.global_iteration}\nTotal paths: {len(self.path_tree)}\nIntermediates found: {len(self.all_intermediates)}\n"], self.output)
        g_imgs, g_es = self._merge_global_mep()
        if p.do_final_refine and len(g_imgs) > 3:
            log_info([f"\n{'='*70}\nStarting Final Global MEP Refinement\n{'='*70}\n"], self.output)
            g_imgs, g_es = self._run_final_refinement(g_imgs, g_es)
        self.final_images = g_imgs
        self.final_energies, self.final_forces = energy_forces_images(g_imgs, p.batch_size)
        self.results = {"images": g_imgs, "energy": self.final_energies, "forces": self.final_forces,
                        "iterations": self.global_iteration, "converged": all(n.status in ("converged", "split") for n in self.path_tree.values())}
        self._write_outputs()
        log_info([f"\nGlobal MEP Summary:\n  Total images: {len(g_imgs)}\n  Energy range: {min(g_es):.6f} to {max(g_es):.6f} Eh\n  Overall barrier: {(max(g_es) - g_es[0]) * 627.509:.2f} kcal/mol\n"], self.output)
        return g_imgs
