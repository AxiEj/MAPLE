# -*- coding: utf-8 -*-
"""Batched RS-PRFO TS search with fixed padded dimension nmax."""
import os
from typing import List, Optional

import numpy as np
import torch
from ase import Atoms

from ...optimization.algorithm._common import batch_results, batch_tensors, compute_metrics, member_outputs, store_batch_results
from .PRFO import PRFO, append_xyz_trajectory, write_xyz

DTYPE = torch.float64
BIG = 1e8


def _masses_flat(at_list, nmax, device):
    mass = torch.ones((len(at_list), nmax), dtype=DTYPE, device=device)
    for b, at in enumerate(at_list):
        m = np.asarray(at.get_masses(), dtype=np.float64)
        mass[b, :3 * len(at)] = torch.from_numpy(np.repeat(m, 3)).to(device=device, dtype=DTYPE)
    return mass


class BatchPRFO:
    def __init__(self, output: str, trust_init: float = 0.20, trust_min: float = 1e-3, trust_max: float = 1.00,
                 eta_shrink: float = 0.75, eta_expand: float = 1.75, max_inner_attempts: int = 10,
                 max_outer_iter: int = 256, device: str = "cuda", recalc: int = 4, hessian_update: str = "bofill",
                 batch_size: Optional[int] = None, evals_eps: float = 1e-10, mu_margin: float = 1e-8, max_bisect_it: int = 60):
        self.trust_init, self.trust_min, self.trust_max = trust_init, trust_min, trust_max
        self.eta_shrink, self.eta_expand = eta_shrink, eta_expand
        self.max_inner_attempts, self.max_outer_iter = max_inner_attempts, max_outer_iter
        self.batch_size, self.evals_eps, self.mu_margin, self.max_bisect_it = batch_size, evals_eps, mu_margin, max_bisect_it
        self.device = torch.device(device)
        self.recalc = max(1, int(recalc))
        self.hessian_update = str(hessian_update).lower()
        if self.hessian_update not in {"bofill", "bfgs"}:
            raise ValueError("hessian_update must be 'bofill' or 'bfgs'.")
        self.output = os.path.abspath(output)
        self.out_dir = os.path.dirname(self.output) or "."
        os.makedirs(self.out_dir, exist_ok=True)
        self.log_fp = None
        self.xyz_paths, self.frame_counts = [], []
        self.tracked_mode_vec_mw = self.tracked_mode_idx = None
        self._L_vec = self._arange_n = self._real_mask = self._D = self._orig_index = self._H_work = self._g_cart_prev = None
        self._nmax = self._B = 0

    def run(self, mols) -> List[Atoms]:
        device = self.device
        all_atoms = list(mols.multiatoms)
        atoms_list, calc, B0 = all_atoms.copy(), all_atoms[0].calc, len(all_atoms)
        self.results = batch_results(all_atoms)
        self._orig_index = torch.arange(B0, dtype=torch.long, device=device)
        self._nmax = 3 * max(len(at) for at in atoms_list)
        self._arange_n = torch.arange(self._nmax, device=device)
        self._rebuild_topology(atoms_list)
        self._init_xyz_paths(all_atoms)
        self.tracked_mode_vec_mw = self.tracked_mode_idx = None
        self.log_fp = open(self.output, "a", encoding="utf-8")
        try:
            self._w("# RS-PRFO batched TS search start\n")
            E_old, F_old, H_old = self._compute_efh(calc, atoms_list)
            store_batch_results(self.results, self._orig_index, atoms_list, E_old, F_old, 0, torch.zeros(B0, dtype=torch.bool, device=device))
            self._dump_xyz_subset(atoms_list, torch.ones(B0, dtype=torch.bool, device=device), 0, E_old, F_old)
            trust_r = torch.full((B0,), self.trust_init, dtype=DTYPE, device=device)
            last_step = torch.zeros((B0, self._nmax), dtype=DTYPE, device=device)
            outer_it = 0
            while outer_it < self.max_outer_iter and atoms_list:
                outer_it += 1
                real_mask = self._real_mask
                last_step.zero_()
                need_recalc = (outer_it == 1) or ((outer_it - 1) % self.recalc == 0)
                if need_recalc:
                    if outer_it > 1:
                        E_old, F_old, H_old = self._compute_efh(calc, atoms_list)
                    H_cart, g_cart = self._build_cartesian_hg(F_old, H_old, real_mask)
                    self._H_work = H_cart.clone()
                else:
                    H_cart, g_cart = self._H_work, -F_old * real_mask.to(DTYPE)
                self._g_cart_prev = g_cart.clone()
                H_mw, g_mw = self._mass_weight_hg(H_cart, g_cart, real_mask)
                w, V, gp = self._eigh_and_track_modes(H_mw, g_mw)
                self._last_ef = (E_old.clone(), F_old.clone())
                trust_r, last_step, last_rho, step_acc = self._inner_rs_prfo_loop(outer_it, calc, atoms_list, w, V, gp, H_cart, g_cart, trust_r, last_step, real_mask, E_old)
                E_fin, F_fin = self._last_ef
                if not need_recalc and step_acc.any():
                    upd = self._bfgs_update_batched if self.hessian_update == "bfgs" else self._bofill_update_batched
                    self._H_work = upd(self._H_work, last_step, self._g_cart_prev, -F_fin * real_mask.to(DTYPE), real_mask, step_acc)
                done = self._check_convergence(outer_it, E_fin, F_fin, atoms_list, trust_r, last_step, real_mask, last_rho) & step_acc
                store_batch_results(self.results, self._orig_index, atoms_list, E_fin, F_fin, outer_it, done)
                surv = (~done).nonzero(as_tuple=False).flatten()
                if surv.numel() < len(atoms_list):
                    atoms_list = [atoms_list[i] for i in surv.cpu().tolist()]
                    self._orig_index, trust_r, last_step = self._orig_index[surv], trust_r[surv], last_step[surv]
                    self.tracked_mode_idx, self.tracked_mode_vec_mw, self._H_work = self.tracked_mode_idx[surv], self.tracked_mode_vec_mw[surv], self._H_work[surv]
                    self._rebuild_topology(atoms_list)
                E_old, F_old = E_fin[surv], F_fin[surv]

            for idx, atoms in enumerate(all_atoms):
                E_i, F_i, it_i = self.results["energy"][idx], self.results["forces"][idx], self.results["iterations"][idx]
                write_xyz(self.ts_paths[idx], atoms, energy=E_i, iteration=it_i, forces=F_i)
                status = "converged" if self.results["converged"][idx] else "NOT converged"
                text = f"PRFO {status} after {it_i} iterations. Energy = {E_i:.10f} Hartree\n"
                self._loggers[idx].log_info([text])
                self._w(f"Member {idx + 1}: {text}")
            return all_atoms
        finally:
            if self.log_fp:
                self.log_fp.close()
                self.log_fp = None

    def _get_ef(self, calc, atoms_list):
        return batch_tensors(calc, atoms_list, self._nmax, self.device, self.batch_size)

    def _rebuild_topology(self, atoms_list):
        self._B = len(atoms_list)
        self._L_vec = torch.tensor([3 * len(at) for at in atoms_list], dtype=torch.int64, device=self.device)
        self._real_mask = self._arange_n[None, :] < self._L_vec[:, None]
        self._D = 1.0 / torch.sqrt(torch.clamp(_masses_flat(atoms_list, self._nmax, self.device), min=1e-12))

    def _compute_efh(self, calc, atoms_list):
        E, F, H = batch_tensors(calc, atoms_list, self._nmax, self.device, self.batch_size, hessian=True)
        return E, F, 0.5 * (H + H.transpose(-1, -2))

    def _build_cartesian_hg(self, F_raw, H_raw, real_mask):
        return H_raw * (real_mask.unsqueeze(-1) & real_mask.unsqueeze(-2)).to(DTYPE), -F_raw * real_mask.to(DTYPE)

    def _mass_weight_hg(self, H, g_cart, real_mask):
        g_mw = self._D * g_cart
        H_mw = self._D.unsqueeze(-1) * H * self._D.unsqueeze(-2)
        pad = ~real_mask
        if pad.any():
            H_mw = H_mw.clone()
            H_mw[..., self._arange_n, self._arange_n] += pad.to(DTYPE) * BIG
            g_mw = g_mw * real_mask.to(DTYPE)
        return H_mw, g_mw

    def _eigh_and_track_modes(self, H_mw, g_mw):
        B = g_mw.shape[0]
        w, V = torch.linalg.eigh(H_mw)
        gp = (V.transpose(-1, -2) @ g_mw.unsqueeze(-1)).squeeze(-1)
        w = torch.where(w.abs() < self.evals_eps, torch.where(w < 0, -self.evals_eps, self.evals_eps), w)
        ar = torch.arange(B, device=V.device)
        if self.tracked_mode_vec_mw is None:
            neg = torch.argmin(w, dim=1)
            idx = torch.where(w.gather(1, neg[:, None]).squeeze(1) < -1e-6, neg, torch.argmax(gp.abs(), dim=1))
            self.tracked_mode_idx, self.tracked_mode_vec_mw = idx, V.transpose(1, 2)[ar, idx]
        else:
            ov = torch.matmul(V.transpose(-1, -2), self.tracked_mode_vec_mw.unsqueeze(-1)).squeeze(-1)
            idx = torch.argmax(ov.abs(), dim=-1)
            s = torch.sign(ov.gather(1, idx[:, None]).squeeze(1))
            s = torch.where(s == 0, torch.ones_like(s), s)
            self.tracked_mode_idx, self.tracked_mode_vec_mw = idx, V.transpose(1, 2)[ar, idx] * s[:, None]
        return w, V, gp

    def _inner_rs_prfo_loop(self, it, calc, atoms_list, w, V, gp, H, g_cart, trust_r, last_step, real_mask, E_old):
        device, (B, n) = self.device, gp.shape
        minus_mask = torch.nn.functional.one_hot(self.tracked_mode_idx, num_classes=n).to(torch.bool)
        plus_mask = ~minus_mask
        accepted = torch.zeros(B, dtype=torch.bool, device=device)
        step_acc = torch.zeros(B, dtype=torch.bool, device=device)
        last_rho = torch.full((B,), float("nan"), dtype=DTYPE, device=device)
        r_old = [at.get_positions() for at in atoms_list]
        attempts_used = 0

        for _try in range(self.max_inner_attempts):
            attempts_used = _try + 1
            pend = ~accepted
            if not pend.any():
                break
            sm0, sp0 = torch.zeros_like(gp), torch.zeros_like(gp)
            dm = -w.masked_select(minus_mask)
            sm0[minus_mask] = gp[minus_mask] / torch.where(dm.abs() < 1e-10, torch.sign(dm) * 1e-10, dm)
            dp = w.masked_select(plus_mask)
            sp0[plus_mask] = -gp[plus_mask] / torch.where(dp.abs() < 1e-10, torch.sign(dp) * 1e-10, dp)
            n2m, n2p = (sm0 ** 2).sum(-1), (sp0 ** 2).sum(-1)
            tot = n2m + n2p
            alpha = torch.where(tot > 0, n2m / tot, torch.full_like(tot, 0.5)).clamp(0.05, 0.95)
            R2 = trust_r ** 2
            within = tot <= R2
            constr = pend & ~within
            _, sm = self._solve_mu_batched(w, gp, minus_mask, alpha * R2, -1, constr, self.evals_eps, self.mu_margin, self.max_bisect_it)
            _, sp_ = self._solve_mu_batched(w, gp, plus_mask, (1.0 - alpha) * R2, +1, constr, self.evals_eps, self.mu_margin, self.max_bisect_it)
            sp = torch.where(within[:, None], sm0 + sp0, sm + sp_)
            norm_mw = torch.linalg.norm(sp, dim=-1)
            s_cart = self._D * ((V @ sp.unsqueeze(-1)).squeeze(-1) * real_mask)
            s_try = torch.zeros_like(s_cart); s_try[pend] = s_cart[pend]

            pending = pend.nonzero(as_tuple=False).flatten().cpu().tolist()
            step_np = s_try.detach().cpu().numpy()
            for b in pending:
                at = atoms_list[b]
                at.set_positions(r_old[b] + step_np[b, :3 * len(at)].reshape(-1, 3))
                step_np[b, :3 * len(at)] = (at.positions - r_old[b]).reshape(-1)
            s_try = torch.as_tensor(step_np, dtype=DTYPE, device=device)
            try:
                E_trial, F_trial = self._get_ef(calc, [atoms_list[b] for b in pending])
            except Exception:
                for b in pending:
                    atoms_list[b].set_positions(r_old[b])
                raise
            E_new = self._last_ef[0].clone(); E_new[pend] = E_trial
            model_ch = (g_cart * s_try).sum(-1) + 0.5 * (s_try * torch.einsum("bij,bj->bi", H, s_try)).sum(-1)
            actual_ch = E_new - E_old
            rho = torch.full_like(model_ch, float("nan"))
            ok = (model_ch.abs() > 1e-16) & pend
            rho[ok] = actual_ch[ok] / model_ch[ok]
            last_rho = torch.where(pend, rho, last_rho)
            on_bnd = (norm_mw - trust_r).abs() <= 1e-6 * torch.clamp(trust_r, min=1.0)
            bad = pend & ((~torch.isfinite(rho)) | (rho < self.eta_shrink))
            acc = pend & (~bad | (trust_r <= self.trust_min * 1.000000000001))
            rej = pend & ~acc

            if acc.any():
                self._last_ef[0][acc], self._last_ef[1][acc] = E_new[acc], F_trial[acc[pend]]
                trust_r = torch.where((rho > self.eta_expand) & on_bnd & acc, torch.clamp(2 * trust_r, max=self.trust_max), trust_r)
                last_step[acc] = s_try[acc]
                step_acc |= acc
                al = acc.nonzero(as_tuple=False).flatten()
                store_batch_results(self.results, self._orig_index[al], [atoms_list[b] for b in al.cpu().tolist()],
                                    self._last_ef[0][acc], self._last_ef[1][acc], it, torch.zeros_like(al, dtype=torch.bool))
                self._dump_xyz_subset(atoms_list, acc, it, *self._last_ef)
                self._log_members(atoms_list, acc, it, model_ch, actual_ch, rho, trust_r, norm_mw, on_bnd, last_step)
            for b in rej.nonzero(as_tuple=False).flatten().cpu().tolist():
                atoms_list[b].set_positions(r_old[b])
            trust_r = torch.where(rej, torch.clamp(0.5 * trust_r, min=self.trust_min), trust_r)
            self._w(self._fmt_iter_head(it, acc, rej, rho, trust_r, E_new))
            accepted |= acc
        if attempts_used < self.max_inner_attempts:
            self._w(f"  [Efficiency] Used {attempts_used}/{self.max_inner_attempts} attempts\n")
        return trust_r, last_step, last_rho, step_acc

    def _check_convergence(self, it, E_fin, F_fin, atoms_list, trust_r, last_step, real_mask, last_rho):
        g_last = -F_fin.to(DTYPE) * real_mask.to(DTYPE)
        ths = [torch.tensor([getattr(at, k, d) for at in atoms_list], dtype=DTYPE, device=self.device)
               for k, d in (("f_max_th", 2e-3), ("f_rms_th", 1e-3), ("dp_max_th", 1e-3), ("dp_rms_th", 5e-4))]
        L_eff = self._L_vec.clamp(min=1).to(DTYPE)
        mf, rf = g_last.abs().amax(-1), torch.sqrt((g_last ** 2).sum(-1) / L_eff)
        md, rd = last_step.abs().amax(-1), torch.sqrt((last_step ** 2).sum(-1) / L_eff)
        done = (mf <= ths[0]) & (rf <= ths[1]) & (md <= ths[2]) & (rd <= ths[3])
        self._w(self._fmt_orca_cycle_table(it, E_fin.to(DTYPE), last_rho, trust_r, mf, rf, md, rd, *ths, done))
        return done

    @staticmethod
    @torch.no_grad()
    def _solve_mu_batched(w, gp, mask, R2, sigma, only, evals_eps=1e-10, mu_margin=1e-8, max_bisect_it=60):
        device, (B, n) = w.device, w.shape
        lam_all, num_all = sigma * w, sigma * gp
        mu_out = torch.zeros(B, dtype=DTYPE, device=device)
        s_part = torch.zeros((B, n), dtype=DTYPE, device=device)
        for b in range(B):
            if not only[b]:
                continue
            m_b = mask[b]
            lam_b, num_b = lam_all[b][m_b], num_all[b][m_b]
            if lam_b.numel() == 0:
                continue
            R2_b = float(R2[b].item())
            d0 = torch.where(lam_b.abs() < evals_eps, torch.sign(lam_b) * evals_eps, lam_b)
            s_unc = -num_b / d0
            if float((s_unc * s_unc).sum().item()) <= R2_b:
                s_tmp = s_unc
            else:
                def F(mv):
                    d = lam_b - torch.tensor(mv, dtype=DTYPE, device=device)
                    d = torch.where(d.abs() < 1e-12, torch.sign(d) * 1e-12, d)
                    return float(((num_b / d) ** 2).sum().item())
                wt_min = float(lam_b.min().item())
                hi = wt_min - (1e-4 if not np.isfinite(F(wt_min - mu_margin)) else mu_margin)
                lo = hi - 1.0
                for _ in range(60):
                    if F(lo) <= R2_b: break
                    lo -= max(1.0, abs(lo) * 0.5)
                for _ in range(max_bisect_it):
                    mid = 0.5 * (lo + hi); Fm = F(mid)
                    if abs(Fm - R2_b) <= 1e-12 * max(1.0, R2_b) or abs(hi - lo) < 1e-12:
                        lo = hi = mid; break
                    if Fm > R2_b: hi = mid
                    else: lo = mid
                mu_star = 0.5 * (lo + hi)
                mu_out[b] = mu_star
                d = lam_b - torch.tensor(mu_star, dtype=DTYPE, device=device)
                s_tmp = -num_b / torch.where(d.abs() < 1e-12, torch.sign(d) * 1e-12, d)
            s_part[b, m_b] = s_tmp
        return mu_out, s_part

    @staticmethod
    @torch.no_grad()
    def _bfgs_update_batched(H, s_cart, g_prev, g_new, real_mask, step_accepted=None, step_tol=1e-8, grad_tol=1e-8, curvature_tol=1e-12):
        dt = H.dtype
        rm, mask_ij = real_mask.to(dt), (real_mask.unsqueeze(-1) & real_mask.unsqueeze(-2)).to(dt)
        s, y = s_cart.to(dt) * rm, (g_new - g_prev).to(dt) * rm
        upd = ((s * s).sum(-1) > step_tol ** 2) & ((y * y).sum(-1) > grad_tol ** 2)
        if step_accepted is not None: upd &= step_accepted
        if not bool(upd.any()): return H
        H_new = H.clone()
        for b in upd.nonzero(as_tuple=False).flatten().tolist():
            ys = torch.dot(y[b], s[b])
            if ys <= curvature_tol: continue
            Hs = H[b].matmul(s[b]); sHs = torch.dot(s[b], Hs)
            if sHs <= curvature_tol: continue
            Hb = H[b] + torch.outer(y[b], y[b]) / ys - torch.outer(Hs, Hs) / sHs
            Hb = 0.5 * (Hb + Hb.transpose(-1, -2))
            H_new[b] = Hb * mask_ij[b] + H_new[b] * (1.0 - mask_ij[b])
        return H_new

    @staticmethod
    @torch.no_grad()
    def _bofill_update_batched(H, s_cart, g_prev, g_new, real_mask, step_accepted=None, step_tol=1e-8, grad_tol=1e-8, sr1_tol=1e-8):
        dt = H.dtype
        rm, mask_ij = real_mask.to(dt), (real_mask.unsqueeze(-1) & real_mask.unsqueeze(-2)).to(dt)
        dq, dg = s_cart.to(dt) * rm, (g_new - g_prev).to(dt) * rm
        upd = ((dq * dq).sum(-1) > step_tol ** 2) & ((dg * dg).sum(-1) > grad_tol ** 2)
        if step_accepted is not None: upd &= step_accepted
        if not bool(upd.any()): return H
        H_new = H.clone()
        idx = upd.nonzero(as_tuple=False).flatten()
        dq_m, dg_m, HH, m_ij = dq[idx], dg[idx], H_new[idx], mask_ij[idx]
        Z = dg_m - torch.einsum("mij,mj->mi", HH, dq_m)
        dq2, zz, qz = (dq_m * dq_m).sum(-1), (Z * Z).sum(-1), (dq_m * Z).sum(-1)
        dH_psb = (
            (torch.einsum("mi,mj->mij", Z, dq_m) + torch.einsum("mi,mj->mij", dq_m, Z)) / dq2.view(-1, 1, 1)
            - (qz / (dq2 * dq2)).view(-1, 1, 1) * torch.einsum("mi,mj->mij", dq_m, dq_m)
        ) * m_ij
        use_sr1 = (qz.abs() > sr1_tol) & (zz > sr1_tol ** 2)
        dH_sr1 = torch.zeros_like(dH_psb)
        if bool(use_sr1.any()):
            dH_sr1[use_sr1] = torch.einsum("mi,mj->mij", Z[use_sr1], Z[use_sr1]) * m_ij[use_sr1] / qz[use_sr1].view(-1, 1, 1)
        phi = torch.ones_like(qz)
        good = (dq2 > sr1_tol ** 2) & (zz > sr1_tol ** 2)
        if bool(good.any()):
            phi[good] = (1.0 - (qz[good] ** 2) / (dq2[good] * zz[good])).clamp(0.0, 1.0)
        phi = torch.where(use_sr1, phi, torch.ones_like(phi))
        HH = HH + (1.0 - phi).view(-1, 1, 1) * dH_sr1 + phi.view(-1, 1, 1) * dH_psb
        H_new[idx] = 0.5 * (HH + HH.transpose(-1, -2))
        return H_new

    def _w(self, s):
        self.log_fp.write(s); self.log_fp.flush()

    def _init_xyz_paths(self, atoms_list):
        outputs = member_outputs(self.output, atoms_list, ("_prfo_traj", "_prfo_ts"))
        self.xyz_paths, self.ts_paths, self._loggers = [], [], []
        for atoms, out in zip(atoms_list, outputs):
            ext = ".pdb" if atoms.info.get("pdb_template") else ".xyz"
            base = os.path.splitext(out)[0]
            self.xyz_paths.append(base + "_prfo_traj" + ext)
            self.ts_paths.append(base + "_prfo_ts" + ext)
            self._loggers.append(PRFO(output=out, atoms=atoms, paras={"max_iter": self.max_outer_iter, "recalc": self.recalc, "hessian_update": self.hessian_update}))
        self.frame_counts = [0] * len(atoms_list)

    def _dump_xyz_subset(self, atoms_list, accept_mask, it, E, F):
        energies, forces, indices = E.detach().cpu().numpy(), F.detach().cpu().numpy(), self._orig_index.detach().cpu().tolist()
        for b in accept_mask.nonzero(as_tuple=False).flatten().cpu().tolist():
            idx, at = indices[b], atoms_list[b]
            append_xyz_trajectory(self.xyz_paths[idx], at, energy=energies[b], forces=forces[b, :3 * len(at)].reshape(-1, 3), iteration=self.frame_counts[idx])
            self.frame_counts[idx] += 1

    def _log_members(self, atoms_list, accepted, it, mc, ac, rho, tr, nmw, bnd, last_step):
        E, F, steps = self._last_ef[0].detach().cpu().numpy(), self._last_ef[1].detach().cpu().numpy(), last_step.detach().cpu().numpy()
        vals = torch.stack((mc, ac, rho, tr, nmw, bnd)).detach().cpu().numpy()
        indices = self._orig_index.detach().cpu().tolist()
        for b in accepted.nonzero(as_tuple=False).flatten().cpu().tolist():
            at = atoms_list[b]
            compute_metrics(at, steps[b, :3 * len(at)], F[b, :3 * len(at)])
            self._loggers[indices[b]].log_iteration(it, at, float(E[b]), float(vals[0, b]), float(vals[1, b]), float(vals[2, b]), float(vals[3, b]), float(vals[4, b]), bool(vals[5, b]))

    def _fmt_iter_head(self, it, acc, rej, rho, trust_r, E_new):
        indices = self._orig_index.detach().cpu().tolist()
        al = [indices[i] for i in acc.nonzero(as_tuple=False).flatten().cpu().tolist()]
        rl = [indices[i] for i in rej.nonzero(as_tuple=False).flatten().cpu().tolist()]
        head = lambda t, f="{:.3f}": "[" + ", ".join(f.format(float(v)) for v in t.detach().cpu().numpy()[:3]) + "]"
        return f"Iter {it}: accepted={al} rejected={rl} rho_head={head(rho)} R_head={head(trust_r)} E_head={head(E_new, '{:.6f}')}\n"

    def _fmt_orca_cycle_table(self, it, E, rho, R, mf, rf, md, rd, fmx, frm, dmx, drm, done):
        arr = torch.stack((E, rho, R, mf, rf, md, rd, fmx, frm, dmx, drm)).detach().cpu().numpy()
        done_np, indices = done.detach().cpu().numpy(), self._orig_index.detach().cpu().tolist()
        lines = ["-" * 70 + "\n", f"{('RS-PRFO Cycle ' + str(it)).center(70)}\n", "-" * 70 + "\n",
                 "Batch   Energy(Ha)      rho      R(MW)   Max|F|(H/A)  RMS|F|  Max|dX|(A)  RMS|dX|  Conv\n", "-" * 70 + "\n"]
        for b in range(arr.shape[1]):
            lines.append(f"[{indices[b]:2d}] {arr[0,b]:>14.6f} {arr[1,b]:>8.3f} {arr[2,b]:>8.3f} {arr[3,b]:>12.6f} {arr[4,b]:>10.6f} {arr[5,b]:>12.6f} {arr[6,b]:>10.6f} {'YES' if bool(done_np[b]) else 'NO'}\n")
        lines.append(f"\n Convergence criteria:\n   f_max={arr[7,0]:.2e}  f_rms={arr[8,0]:.2e}  dp_max={arr[9,0]:.2e}  dp_rms={arr[10,0]:.2e}\n" + "-" * 70 + "\n")
        return "".join(lines)
