# -*- coding: utf-8 -*-
"""Batch L-BFGS optimizer with fixed padded dimension nmax and dynamic batch shrinking."""
from typing import List, Optional
import os
import numpy as np
import torch
from ase import Atoms
from .LBFGS import LBFGS
from ._common import batch_tensors, batch_results, store_batch_results, member_outputs, write_xyz

DTYPE = torch.float64


class BatchLBFGS:
    """Batched L-BFGS optimizer with per-member history and dynamic batch shrinking."""

    def __init__(self, output: str, memory: int = 5, curvature: float = 70.0, maxstep: float = 0.2,
                 maxiter: int = 256, device: str = "cuda", write_traj: bool = False,
                 traj_every: int = 1, verbose: int = 1, batch_size: Optional[int] = None,
                 calcs: Optional[list] = None):
        self.memory, self.curvature, self.maxstep, self.maxiter = memory, curvature, maxstep, maxiter
        self.device = torch.device(device)
        self.write_traj, self.traj_every, self.verbose, self.batch_size = write_traj, traj_every, verbose, batch_size
        self.calcs = list(calcs) if calcs else None
        self.output = os.path.abspath(output)
        self.out_dir = os.path.dirname(self.output) or "."
        os.makedirs(self.out_dir, exist_ok=True)
        self.log_fp = None
        self.xyz_paths, self.frame_counts = [], []
        self._L_vec = self._arange_n = self._real_mask = self._orig_index = self.history_valid = None
        self._nmax = self._B = 0
        self.S_history, self.Y_history, self.rho_history = [], [], []

    def run(self, mols) -> List[Atoms]:
        device = self.device
        all_atoms = list(mols.multiatoms)
        atoms_list = all_atoms.copy()
        calc, B0 = (self.calcs if self.calcs else atoms_list[0].calc), len(atoms_list)
        self.results = batch_results(all_atoms)
        self._orig_index = torch.arange(B0, dtype=torch.long, device=device)
        self._nmax = 3 * max(len(at) for at in atoms_list)
        self._arange_n = torch.arange(self._nmax, device=device)
        self._rebuild_topology(atoms_list)
        self.history_valid = torch.zeros((B0, self.memory), dtype=torch.bool, device=device)
        self.S_history, self.Y_history, self.rho_history = [], [], []
        self._init_xyz_paths(all_atoms)
        self._open_log()
        try:
            self._w("# Batch L-BFGS optimization start\n")
            E_old, F_old = self._get_ef(calc, atoms_list)
            store_batch_results(self.results, self._orig_index, atoms_list, E_old, F_old, 0,
                                torch.zeros(B0, dtype=torch.bool, device=device))
            if self.write_traj:
                self._dump_xyz_all(atoms_list, E_old, F_old)
            iteration = 0
            while iteration < self.maxiter and atoms_list:
                iteration += 1
                real_mask = self._real_mask
                g_cart = -F_old * real_mask.to(DTYPE)
                step_cart = self._clip_step_batched(self._two_loop_batched(g_cart))

                has_constraints = any(at.constraints for at in atoms_list)
                r_old = [at.positions.copy() for at in atoms_list]
                step_np = step_cart.detach().cpu().numpy()
                for b, atoms in enumerate(atoms_list):
                    delta = step_np[b, :3 * len(atoms)].reshape(-1, 3)
                    if atoms.constraints:
                        atoms.set_positions(r_old[b] + delta)
                    else:
                        atoms.positions += delta
                try:
                    E_new, F_new = self._get_ef(calc, atoms_list)
                except Exception:
                    for atoms, r in zip(atoms_list, r_old):
                        atoms.set_positions(r)
                    raise
                # Guard against catastrophic uphill energy blowups (e.g. atomic clashes / cliff jumps):
                # backtrack only the affected members up to 4 times, else restore r_old and reset history.
                bad_mask = (~torch.isfinite(E_new)) | ((E_new - E_old) > 0.1)
                if bool(bad_mask.any()):
                    bad_ids = bad_mask.nonzero(as_tuple=False).flatten().cpu().tolist()
                    for scale_bt in (0.5, 0.25, 0.125, 0.0625):
                        if not bad_ids:
                            break
                        sub_atoms = []
                        for b in bad_ids:
                            atoms = atoms_list[b]
                            delta = scale_bt * step_np[b, :3 * len(atoms)].reshape(-1, 3)
                            atoms.set_positions(r_old[b] + delta)
                            sub_atoms.append(atoms)
                        E_bt, F_bt = self._get_ef(calc, sub_atoms)
                        still_bad = []
                        for slot, b in enumerate(bad_ids):
                            eb = E_bt[slot]
                            if bool(torch.isfinite(eb)) and float(eb - E_old[b]) <= 0.1:
                                E_new[b] = eb
                                F_new[b] = F_bt[slot]
                                step_cart[b] = scale_bt * step_cart[b]
                                step_np[b] *= scale_bt
                            else:
                                still_bad.append(b)
                        bad_ids = still_bad
                    for b in bad_ids:
                        atoms_list[b].set_positions(r_old[b])
                        E_new[b] = E_old[b]
                        F_new[b] = F_old[b]
                        step_cart[b].zero_()
                        step_np[b] = 0.0
                        self.history_valid[b] = False
                g_new = -F_new * real_mask.to(DTYPE)
                if has_constraints:
                    s_np = np.zeros_like(step_np)
                    for b, atoms in enumerate(atoms_list):
                        s_np[b, :3 * len(atoms)] = (atoms.positions - r_old[b]).reshape(-1)
                    s_vec = torch.as_tensor(s_np, dtype=DTYPE, device=device)
                else:
                    s_vec = step_cart
                self._update_history_batched(s_vec, g_new - g_cart)
                step_cart = s_vec

                self._log_iteration(iteration, E_new, step_cart, F_new, real_mask)
                done = self._check_convergence(iteration, E_new, atoms_list, step_cart, F_new, real_mask)
                if self.verbose > 0 or bool(done.any()) or iteration == self.maxiter:
                    self._log_members(iteration, E_new, F_new, step_cart, done=done)
                if self.write_traj and iteration % self.traj_every == 0:
                    self._dump_xyz_all(atoms_list, E_new, F_new)
                store_batch_results(self.results, self._orig_index, atoms_list, E_new, F_new, iteration, done)

                survive = (~done).nonzero(as_tuple=False).flatten()
                if survive.numel() < len(atoms_list):
                    atoms_list = [atoms_list[i] for i in survive.cpu().tolist()]
                    self._orig_index = self._orig_index[survive]
                    self._shrink_history(survive)
                    self._rebuild_topology(atoms_list)
                E_old, F_old = E_new[survive], F_new[survive]

            for idx, logger in enumerate(self._loggers):
                conv, iters = self.results["converged"][idx], self.results["iterations"][idx]
                summary = (f"LBFGS converged at iteration {iters}." if conv
                           else f"LBFGS did NOT converge after {iters} iterations.")
                logger._finalize_run(self.results["energy"][idx], summary, self.xyz_paths[idx], self.results["forces"][idx])
                self._w(f"Member {idx + 1}: {summary} Energy = {self.results['energy'][idx]:.10f} Hartree\n")
            return all_atoms
        finally:
            self._close_log()

    def _get_ef(self, calc, atoms_list):
        return batch_tensors(calc, atoms_list, self._nmax, self.device, self.batch_size)

    def _two_loop_batched(self, grad: torch.Tensor) -> torch.Tensor:
        device, B = self.device, grad.shape[0]
        q, alphas = grad.clone(), []
        nh = len(self.S_history)
        for t in range(nh - 1, -1, -1):
            a = torch.where(self.history_valid[:, t], self.rho_history[t] * (self.S_history[t] * q).sum(-1), 0.0)
            alphas.append(a)
            q = q - a.unsqueeze(-1) * self.Y_history[t]
        alphas.reverse()
        if nh > 0:
            counts = self.history_valid[:, :nh].sum(dim=1)
            latest, members = counts.clamp(min=1) - 1, torch.arange(B, device=device)
            s_last = torch.stack(self.S_history, dim=1)[members, latest]
            y_last = torch.stack(self.Y_history, dim=1)[members, latest]
            gamma = (y_last * s_last).sum(-1) / ((y_last * y_last).sum(-1) + 1e-20)
            gamma = torch.where(counts > 0, gamma, torch.full_like(gamma, 1.0 / self.curvature))
        else:
            gamma = torch.full((B,), 1.0 / self.curvature, dtype=DTYPE, device=device)
        z = gamma.unsqueeze(-1) * q
        for t in range(nh):
            b = torch.where(self.history_valid[:, t], self.rho_history[t] * (self.Y_history[t] * z).sum(-1), 0.0)
            z = z + self.S_history[t] * (alphas[t] - b).unsqueeze(-1)
        direction = -z
        bad = ~torch.isfinite(direction).all(dim=1) | ((direction * grad).sum(-1) >= 0)
        return torch.where(bad[:, None], -grad / self.curvature, direction)

    def _clip_step_batched(self, step: torch.Tensor) -> torch.Tensor:
        scale = torch.clamp(self.maxstep / (step.abs().amax(dim=-1) + 1e-20), max=1.0)
        return step * scale.unsqueeze(-1)

    def _update_history_batched(self, s_vec: torch.Tensor, y_vec: torch.Tensor):
        ys = (y_vec * s_vec).sum(-1)
        valid = torch.isfinite(ys) & (ys > 1e-12)
        rho = 1.0 / torch.where(valid, ys, torch.ones_like(ys))
        counts = self.history_valid.sum(dim=1)
        size = len(self.S_history)
        if size < self.memory and (valid & (counts == size)).any():
            self.S_history.append(torch.zeros_like(s_vec))
            self.Y_history.append(torch.zeros_like(y_vec))
            self.rho_history.append(torch.zeros_like(rho))
            size += 1
        shift = valid & (counts == self.memory)
        for t in range(size - 1):
            self.S_history[t] = torch.where(shift[:, None], self.S_history[t + 1], self.S_history[t])
            self.Y_history[t] = torch.where(shift[:, None], self.Y_history[t + 1], self.Y_history[t])
            self.rho_history[t] = torch.where(shift, self.rho_history[t + 1], self.rho_history[t])
        slots = counts.clamp(max=self.memory - 1)
        for t in range(size):
            w = valid & (slots == t)
            self.S_history[t] = torch.where(w[:, None], s_vec, self.S_history[t])
            self.Y_history[t] = torch.where(w[:, None], y_vec, self.Y_history[t])
            self.rho_history[t] = torch.where(w, rho, self.rho_history[t])
            self.history_valid[:, t] |= w

    def _shrink_history(self, survive_idx: torch.Tensor):
        self.S_history = [t[survive_idx] for t in self.S_history]
        self.Y_history = [t[survive_idx] for t in self.Y_history]
        self.rho_history = [t[survive_idx] for t in self.rho_history]
        self.history_valid = self.history_valid[survive_idx]

    def _batch_metrics(self, step_cart, F):
        L = self._L_vec.clamp(min=1).to(DTYPE)
        return F.abs().amax(-1), torch.sqrt((F ** 2).sum(-1) / L), step_cart.abs().amax(-1), torch.sqrt((step_cart ** 2).sum(-1) / L)

    def _check_convergence(self, it, E, atoms_list, step_cart, F, real_mask):
        def _th(name, default):
            return torch.tensor([getattr(at, name, default) for at in atoms_list], dtype=DTYPE, device=self.device)
        f_max_th, f_rms_th = _th("f_max_th", 2e-3), _th("f_rms_th", 1e-3)
        dp_max_th, dp_rms_th = _th("dp_max_th", 1e-3), _th("dp_rms_th", 5e-4)
        max_f, rms_f, max_dp, rms_dp = self._batch_metrics(step_cart, F)
        done = (max_f <= f_max_th) & (rms_f <= f_rms_th) & (max_dp <= dp_max_th) & (rms_dp <= dp_rms_th)
        if self.verbose > 0:
            self._w(self._fmt_convergence_table(it, E, max_f, rms_f, max_dp, rms_dp, f_max_th, f_rms_th, dp_max_th, dp_rms_th, done))
        return done

    def _rebuild_topology(self, atoms_list):
        self._B = len(atoms_list)
        self._L_vec = torch.tensor([3 * len(at) for at in atoms_list], dtype=torch.int64, device=self.device)
        self._real_mask = self._arange_n[None, :] < self._L_vec[:, None]

    def _open_log(self):
        self.log_fp = open(self.output, "a", encoding="utf-8")

    def _close_log(self):
        if self.log_fp:
            self.log_fp.close(); self.log_fp = None

    def _w(self, s):
        if self.log_fp:
            self.log_fp.write(s); self.log_fp.flush()

    def _log_iteration(self, it, E, step_cart, F, real_mask):
        if self.verbose == 0:
            return
        max_f, rms_f, max_dp, rms_dp = self._batch_metrics(step_cart, F)
        self._w(f"\nIter {it}: E_mean={E.mean().item():.6f} max|F|_mean={max_f.mean().item():.6f} "
                f"rms|F|_mean={rms_f.mean().item():.6f} max|dX|_mean={max_dp.mean().item():.6f} "
                f"rms|dX|_mean={rms_dp.mean().item():.6f}\n")

    def _fmt_convergence_table(self, it, E, max_f, rms_f, max_dp, rms_dp,
                               f_max_th, f_rms_th, dp_max_th, dp_rms_th, done):
        lines = ["-" * 70 + "\n", f"{('Batch L-BFGS Iteration ' + str(it)).center(70)}\n", "-" * 70 + "\n",
                 "Batch   Energy(Ha)   Max|F|(H/A)  RMS|F|  Max|dX|(A)  RMS|dX|  Conv\n", "-" * 70 + "\n"]
        E, max_f, rms_f, max_dp, rms_dp = torch.stack((E, max_f, rms_f, max_dp, rms_dp)).detach().cpu().numpy()
        done_np, indices = done.detach().cpu().numpy(), self._orig_index.detach().cpu().tolist()
        for b, idx in enumerate(indices):
            lines.append(f"[{idx:2d}] {E[b].item():14.6f} {max_f[b].item():12.6f} {rms_f[b].item():10.6f} "
                         f"{max_dp[b].item():12.6f} {rms_dp[b].item():10.6f} {'YES' if bool(done_np[b]) else 'NO'}\n")
        lines.append("\n")
        return "".join(lines)

    def _init_xyz_paths(self, atoms_list):
        outputs = member_outputs(self.output, atoms_list, ("_opt", "_opt_traj"))
        self.xyz_paths, self._loggers = [], []
        paras = {"memory": self.memory, "curvature": self.curvature, "max_step": self.maxstep,
                 "max_iter": self.maxiter, "verbose": self.verbose, "log_final_paths": self.write_traj}
        for atoms, out in zip(atoms_list, outputs):
            ext = ".pdb" if atoms.info.get("pdb_template") else ".xyz"
            self.xyz_paths.append(os.path.splitext(out)[0] + "_opt_traj" + ext)
            self._loggers.append(LBFGS(atoms, output=out, paras=paras))
        self.frame_counts = [0] * len(atoms_list)

    def _dump_xyz_all(self, atoms_list, E, F):
        energies, forces = E.detach().cpu().numpy(), F.detach().cpu().numpy()
        for b, (atoms, idx) in enumerate(zip(atoms_list, self._orig_index.detach().cpu().tolist())):
            write_xyz(self.xyz_paths[idx], [atoms], energies=[energies[b]],
                      forces=[forces[b, :3 * len(atoms)].reshape(-1, 3)], mode="a", start_index=self.frame_counts[idx])
            self.frame_counts[idx] += 1

    def _log_members(self, iteration, E, F, step_cart, done=None):
        energies, forces, steps = E.detach().cpu().numpy(), F.detach().cpu().numpy(), step_cart.detach().cpu().numpy()
        done_np = done.detach().cpu().numpy() if done is not None else None
        for b, idx in enumerate(self._orig_index.detach().cpu().tolist()):
            if self.verbose == 0 and done_np is not None and not bool(done_np[b]) and iteration < self.maxiter:
                continue
            lg = self._loggers[idx]
            n = len(lg.atoms)
            info = lg._build_iter_message(iteration, energies[b], steps[b, :3 * n].reshape(n, 3), forces[b, :3 * n].reshape(n, 3))
            lg._last_iter_info = info
            lg._log_iter(info)
