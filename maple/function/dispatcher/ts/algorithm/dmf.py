# -*- coding: utf-8 -*-
"""Direct MaxFlux (DMF) variational transition-state search with FB-ENM/CFB-ENM initial paths."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
import os
from typing import Any, List, Optional

import cyipopt
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.mixing import SumCalculator
from ase.data import covalent_radii
from ase.data.vdw_alvarez import vdw_radii
from numpy.polynomial import polynomial as P
from scipy.interpolate import BSpline, interp1d
from scipy.spatial.transform import Rotation

from maple.function.calculator._batch import energy_forces_images, energy_forces_single
from maple.function.utility import Molecules
from ..._shared import KCAL_PER_EH, atoms_to_xyz as _atoms_to_xyz, write_xyz as _write_xyz
from ...jobABC import JobABC

EV_PER_HARTREE = 27.211386245988
EV2HARTREE = 1.0 / EV_PER_HARTREE


def _load_torch_backend():
    try:
        from . import _dmf_torch_backend
    except ImportError as exc:
        raise ImportError("The Direct MaxFlux torch backend needs PyTorch and the vendored DMF torch backend.") from exc
    return _dmf_torch_backend


def _to_f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _load_array_param(value: Any, name: str, allow_txt: bool = True) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, (np.ndarray, list, tuple)):
        return np.asarray(value, dtype=np.float64)
    if isinstance(value, str):
        text = value.strip()
        low = text.lower()
        if low.endswith(".npy"):
            return np.load(text).astype(np.float64, copy=False)
        if low.endswith(".txt"):
            if not allow_txt:
                raise ValueError(f"DMF {name}: file input only supports .npy.")
            return np.loadtxt(text, dtype=np.float64)
        if "," in text:
            arr = np.fromstring(text, sep=",", dtype=np.float64)
            if arr.size == 0:
                raise ValueError(f"DMF {name}: could not parse comma-separated values.")
            return arr
    raise ValueError(f"DMF {name}: expected a numpy array/list, comma-separated string, or {'.npy/.txt' if allow_txt else '.npy'} file.")


def _validate_t_eval(t_eval: Optional[np.ndarray], nmove: int) -> Optional[np.ndarray]:
    if t_eval is None:
        return None
    t_eval = np.asarray(t_eval, dtype=np.float64)
    exp = int(nmove) + 2
    if t_eval.ndim != 1:
        raise ValueError("DMF t_eval must be a 1D array.")
    if t_eval.size != exp:
        raise ValueError(f"DMF t_eval must have length nmove + 2 ({exp}), got {t_eval.size}.")
    if not np.all(np.diff(t_eval) > 0.0):
        raise ValueError("DMF t_eval must be strictly increasing.")
    if not (np.isclose(t_eval[0], 0.0) and np.isclose(t_eval[-1], 1.0)):
        raise ValueError("DMF t_eval endpoints must be 0.0 and 1.0.")
    return t_eval


def _validate_w_eval(w_eval: Optional[np.ndarray], n_eval: int) -> Optional[np.ndarray]:
    if w_eval is None:
        return None
    w_eval = np.asarray(w_eval, dtype=np.float64)
    if w_eval.ndim != 1:
        raise ValueError("DMF w_eval must be a 1D array.")
    if w_eval.size != n_eval:
        raise ValueError(f"DMF w_eval must have length {n_eval}, got {w_eval.size}.")
    return w_eval


class FB_ENM(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, d_min, d_max, delta_min=None, delta_max=None, delta_scale=0.2):
        Calculator.__init__(self)
        ident = np.identity(len(d_min), dtype=bool)
        self.d_min = np.asarray(d_min, dtype=np.float64).copy()
        self.d_max = np.asarray(d_max, dtype=np.float64).copy()
        self.delta_min = np.asarray(delta_min, dtype=np.float64).copy() if delta_min is not None else delta_scale * self.d_min
        self.delta_max = np.asarray(delta_max, dtype=np.float64).copy() if delta_max is not None else delta_scale * self.d_max
        self.d_min[ident] = self.d_max[ident] = 0.0
        self.delta_min[ident] = self.delta_max[ident] = 1.0

    def copy(self):
        return FB_ENM(self.d_min, self.d_max, delta_min=self.delta_min, delta_max=self.delta_max)

    def calculate(self, atoms, properties, system_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        r = atoms.get_positions()
        dr = r[:, None, :] - r
        d = np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
        d_rep, d_att = np.fmin(0.0, d - self.d_min), np.fmax(0.0, d - self.d_max)
        e_rep, e_att = d_rep ** 2 / self.delta_min ** 2, d_att ** 2 / self.delta_max ** 2
        f1 = 2.0 * (d_rep / self.delta_min ** 2 + d_att / self.delta_max ** 2)
        self.results = {
            "energy": 0.5 * (e_rep + e_att).sum(),
            "forces": -np.einsum("ij,ijk->ik", f1 / (d + np.identity(len(d))), dr),
            "emat_rep": e_rep, "emat_att": e_att,
        }


class FB_ENM_Bonds(FB_ENM):
    implemented_properties = ["energy", "forces"]

    def __init__(self, images, addA=None, delA=None, delta_scale=0.2, bond_scale=1.25, fix_planes=True,
                 d_min_overwrite=None, d_max_overwrite=None, A_overwrite=None):
        nums = images[0].arrays["numbers"]
        r_cov = covalent_radii[nums] + covalent_radii[nums][:, None]
        r_vdw = vdw_radii[nums] + vdw_radii[nums][:, None]
        nimg, nat = len(images), len(images[0])
        d_mins, d_maxs = np.zeros((nimg, nat, nat)), np.zeros((nimg, nat, nat))
        addA_p = np.zeros((nat, nat), dtype=bool)
        if fix_planes:
            for pl in _get_planes(images, bond_scale=bond_scale):
                addA_p[np.ix_(pl, pl)] = True
        for i, img in enumerate(images):
            d = img.get_all_distances()
            A = ((d / r_cov) < bond_scale)
            A = A @ A
            if fix_planes: A |= addA_p
            if addA is not None: A |= addA
            if delA is not None: A &= ~delA
            d_mins[i] = np.where(A, d, np.fmin(d, r_vdw))
            d_maxs[i] = np.where(A, d, 2.0 * np.max(d))
        d_min, d_max = np.min(d_mins, axis=0), np.max(d_maxs, axis=0)
        if d_min_overwrite is not None: d_min[A_overwrite] = d_min_overwrite[A_overwrite]
        if d_max_overwrite is not None: d_max[A_overwrite] = d_max_overwrite[A_overwrite]
        super().__init__(d_min, d_max, delta_scale=delta_scale)


class CFB_ENM(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, images, d_bond=None, bond_scale=1.25, d_corr0=None, corr0_scale=1.10, d_corr1=None, corr1_scale=1.50,
                 d_corr2=None, corr2_scale=1.60, eps=0.05, quartets=None, pivotal=True, single=True, remove_fourmembered=True):
        Calculator.__init__(self)
        nimg, nat = len(images), len(images[0])
        cov = covalent_radii[images[0].arrays["numbers"]]
        r_cov = cov + cov[:, None]
        Js = None
        if d_bond is None or quartets is None:
            Js = []
            for img in images:
                J = (img.get_all_distances() / r_cov) < bond_scale
                np.fill_diagonal(J, False)
                Js.append(J)
        if d_bond is not None:
            self.d_bond = np.asarray(d_bond, dtype=np.float64).copy()
        else:
            self.d_bond = np.max([np.where(J, img.get_all_distances(), 0.0) for img, J in zip(images, Js)], axis=0)
        self.quartets = quartets if quartets is not None else self._get_quartets(Js[0] & ~Js[-1], Js[-1] & ~Js[0], Js[0] & Js[-1], pivotal, single, remove_fourmembered)
        self.d_corr0 = np.asarray(d_corr0, dtype=np.float64).copy() if d_corr0 is not None else corr0_scale * self.d_bond
        self.d_corr1 = np.asarray(d_corr1, dtype=np.float64).copy() if d_corr1 is not None else corr1_scale * self.d_bond
        self.d_corr2 = np.asarray(d_corr2, dtype=np.float64).copy() if d_corr2 is not None else corr2_scale * self.d_bond
        self.eps = eps
        ident = np.identity(nat, dtype=bool)
        for arr in (self.d_bond, self.d_corr0, self.d_corr1, self.d_corr2):
            arr[ident] = 0.0

    def copy(self, images):
        return type(self)(images, d_bond=self.d_bond, d_corr0=self.d_corr0, d_corr1=self.d_corr1, d_corr2=self.d_corr2, eps=self.eps, quartets=self.quartets)

    def _get_quartets(self, J_r, J_p, J_both, pivotal=True, single=True, remove_fourmembered=True):
        J2, quartets = J_both @ J_both, []
        if pivotal:
            pivs = np.where((J_r.sum(1) == 1) & (J_p.sum(1) == 1))[0] if single else np.where(J_r.any(1) & J_p.any(1))[0]
            for i in pivs:
                for j in np.where(J_r[i])[0]:
                    for k in np.where(J_p[i])[0]:
                        if not (remove_fourmembered and J2[j, k]):
                            quartets.append([int(i), int(j), int(i), int(k)])
        else:
            pr = [[i, j] for i in range(len(J_r)) for j in range(i) if J_r[i, j]]
            pp = [[i, j] for i in range(len(J_p)) for j in range(i) if J_p[i, j]]
            for a in pr:
                for b in pp:
                    q = a + b
                    if remove_fourmembered:
                        u = [x for x in q if q.count(x) == 1]
                        is4 = ((J_both[q[0], q[2]] and J_both[q[1], q[3]]) or (J_both[q[0], q[3]] and J_both[q[1], q[2]])) if len(u) == 4 else J2[u[0], u[1]]
                        if is4: continue
                    quartets.append(q)
        return quartets

    def calculate(self, atoms, properties, system_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        r = atoms.get_positions()
        dr = r[:, None, :] - r
        d = np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
        energy, forces = 0.0, np.zeros((len(atoms), 3))
        d_d0, d1_d0, d2_d0 = d - self.d_corr0, self.d_corr1 - self.d_corr0, self.d_corr2 - self.d_corr0
        for a, b, c, e in self.quartets:
            pp = d_d0[a, b] * d_d0[c, e] - d1_d0[a, b] * d1_d0[c, e]
            if d_d0[a, b] > 0.0 and d_d0[c, e] > 0.0 and pp > 0.0:
                dnm = d2_d0[a, b] * d2_d0[c, e] - d1_d0[a, b] * d1_d0[c, e]
                v1 = (d_d0[c, e] / d[a, b] * (r[a] - r[b])) / dnm
                v2 = (d_d0[a, b] / d[c, e] * (r[c] - r[e])) / dnm
                pp /= dnm
                sq = np.sqrt(pp ** 2 + self.eps ** 2)
                al = pp / sq
                energy += sq - self.eps
                forces[a] -= al * v1; forces[b] += al * v1; forces[c] -= al * v2; forces[e] += al * v2
        self.results = {"energy": energy, "forces": forces}


def _get_planes(images, bond_scale=1.25, tol_rmsd=0.05, tol_ang=10.0):
    def rmsd(pos, c4):
        x = pos[c4]; xc = x - x.mean(0)
        return float(np.sqrt(np.mean((xc @ np.linalg.svd(xc)[2][-1]) ** 2)))
    not_lin = lambda at, c4: 180.0 - at.get_angle(*c4[:3]) > tol_ang and 180.0 - at.get_angle(*c4[1:]) > tol_ang
    is_cis = lambda at, c4: np.cos(np.pi / 180.0 * at.get_dihedral(*c4)) >= 0.0
    conn = lambda nghs, c4: c4[0] in nghs[c4[1]] and c4[1] in nghs[c4[2]] and c4[2] in nghs[c4[3]]
    conn_c = lambda nghs, c4: c4[0] in nghs[c4[1]] and c4[0] in nghs[c4[2]] and c4[0] in nghs[c4[3]]

    for iimg, atoms in enumerate(images):
        pos = atoms.get_positions()
        cov = covalent_radii[atoms.arrays["numbers"]]
        A = (atoms.get_all_distances() / (cov + cov[:, None])) < bond_scale
        np.fill_diagonal(A, False)
        nghs = [np.where(row)[0] for row in A]
        if iimg == 0:
            path, c4s = [], []
            def nxt(i):
                if i not in path:
                    path.append(i)
                    if len(path) == 4:
                        if path[0] < path[3]: c4s.append(list(path))
                    else:
                        for j in nghs[i]: nxt(j)
                    path.pop()
            for i in range(len(atoms)): nxt(i)
            c4c = [[i0, nghs[i0][a], nghs[i0][b], nghs[i0][c]] for i0 in range(len(atoms)) if len(nghs[i0]) >= 3
                   for a in range(len(nghs[i0])) for b in range(a + 1, len(nghs[i0])) for c in range(b + 1, len(nghs[i0]))]
            p_cis = [c for c in c4s if rmsd(pos, c) < tol_rmsd and not_lin(atoms, c) and is_cis(atoms, c)]
            p_tr = [c for c in c4s if rmsd(pos, c) < tol_rmsd and not_lin(atoms, c) and not is_cis(atoms, c)]
            p_cen = [c for c in c4c if rmsd(pos, c) < tol_rmsd]
        else:
            p_cis = [c for c in p_cis if rmsd(pos, c) < tol_rmsd and not_lin(atoms, c) and is_cis(atoms, c) and conn(nghs, c)]
            p_tr = [c for c in p_tr if rmsd(pos, c) < tol_rmsd and not_lin(atoms, c) and not is_cis(atoms, c) and conn(nghs, c)]
            p_cen = [c for c in p_cen if rmsd(pos, c) < tol_rmsd and conn_c(nghs, c)]

    pels, planes, p_del = [set(p) for p in p_cis + p_tr + p_cen], [], []
    while pels:
        if not p_del:
            planes.append(pels.pop())
        p_del = [p for p in pels if len(planes[-1] & p) >= 3]
        pels = [p for p in pels if len(planes[-1] & p) < 3]
        planes[-1] = planes[-1].union(*p_del)
    return [sorted(p) for p in planes]


def interpolate_fbenm(ref_images, nmove=10, output_file=None, correlated=True, sequential=True,
                      fbenm_only_endpoints=False, copy_calc0=True, fbenm_options=None,
                      cfbenm_options=None, dmf_options=None, ipopt_options=None):
    fb_o, cfb_o = dict(fbenm_options or {}), dict(cfbenm_options or {})
    dmf_o, ip_o = dict(dmf_options or {}), dict(ipopt_options or {})
    fb_imgs = [ref_images[0].copy(), ref_images[-1].copy()] if fbenm_only_endpoints else [im.copy() for im in ref_images]
    if copy_calc0:
        cf = FB_ENM_Bonds(fb_imgs, **fb_o)
        cc = CFB_ENM(fb_imgs, **cfb_o) if correlated else None
        make_calc = (lambda _i: SumCalculator([cf.copy(), cc.copy(fb_imgs)])) if correlated else (lambda _i: cf.copy())
    else:
        make_calc = (lambda _i: SumCalculator([FB_ENM_Bonds(fb_imgs, **fb_o), CFB_ENM(fb_imgs, **cfb_o)])) if correlated else (lambda _i: FB_ENM_Bonds(fb_imgs, **fb_o))

    mxflx = DirectMaxFlux(ref_images, nmove=nmove, update_teval=False, calc_factory=make_calc, **dmf_o)
    opts = {
        "tol": 0.1, "dual_inf_tol": 0.01, "constr_viol_tol": 0.01, "compl_inf_tol": 0.01,
        "nlp_scaling_method": "user-scaling", "obj_scaling_factor": 0.1,
        "limited_memory_initialization": "constant", "limited_memory_init_val": 2.5,
        "accept_every_trial_step": "yes", "max_iter": 200,
    }
    if output_file: opts["output_file"] = output_file
    opts.update(ip_o)
    mxflx.add_ipopt_options(opts)
    if sequential:
        w0 = mxflx.w_eval.copy()
        for i in range((nmove + 1) // 2):
            mxflx.get_forces()
            ens, we = mxflx.energies.copy(), w0.copy()
            ens[i + 2:nmove - i] = we[i + 2:nmove - i] = 0.0
            mxflx.beta = 3.0 / np.amax(ens) if np.amax(ens) > 0.0 else 1.0
            mxflx.set_w_eval(we)
            mxflx.solve(tol=0.1)
    for _ in range(5):
        mxflx.get_forces()
        ens = mxflx.energies.copy()
        mxflx.beta = 5.0 / np.amax(ens) if np.amax(ens) > 0.0 else 1.0
        mxflx.solve(tol=0.1)
    return mxflx


@dataclass
class DMFParams:
    batch_size: Optional[int] = None
    backend: str = "numpy"
    beta: float = 10.0
    nmove: int = 10
    nsegs: int = 6
    dspl: int = 3
    update_teval: bool = False
    coefs: Optional[Any] = None
    t_eval: Optional[Any] = None
    w_eval: Optional[Any] = None
    init_path: str = "fbenm"
    fbenm_correlated: bool = True
    ipopt_out: bool = False
    mass_weighted: bool = False
    remove_rotation_and_translation: bool = True
    tol: str = "tight"
    max_iter: int = 200
    refine: Optional[str] = None


class DMF(JobABC):
    def __init__(self, output: str, atoms_or_molecules, paras: Optional[dict] = None):
        super().__init__(output)
        if isinstance(atoms_or_molecules, Molecules):
            self.input_images = atoms_or_molecules.multiatoms
        elif isinstance(atoms_or_molecules, list):
            self.input_images = atoms_or_molecules
        else:
            raise ValueError("DMF: please provide a Molecules object or list containing the path structures.")
        self._paras = paras
        self.params = self._init_params(DMFParams, paras, ("dmf", "DMF", "ts"))
        if self.params.nmove < 1:
            raise ValueError("DMF: nmove must be >= 1")
        if str(self.params.init_path).strip().lower() not in {"fbenm", "linear"}:
            raise ValueError("DMF: init_path must be 'fbenm' or 'linear'.")
        backend = str(self.params.backend).strip().lower()
        if backend not in {"numpy", "torch"}:
            raise ValueError("DMF: backend must be 'numpy' or 'torch'.")
        self.params.backend = backend

    @staticmethod
    def _load_optional_array(value: Any, name: str, allow_txt: bool = True) -> Optional[np.ndarray]:
        try:
            return _load_array_param(value, name, allow_txt=allow_txt)
        except Exception as exc:
            raise ValueError(f"DMF {name}: {exc}") from exc

    @staticmethod
    def _validate_coefs(coefs: Optional[np.ndarray], expected_shape: tuple) -> Optional[np.ndarray]:
        if coefs is None:
            return None
        coefs = np.asarray(coefs, dtype=np.float64)
        if coefs.shape != expected_shape:
            raise ValueError(f"DMF coefs must have shape {expected_shape}, got {coefs.shape}.")
        return coefs

    def _prepare_path_parameters(self, natoms: int):
        p = self.params
        coefs = self._validate_coefs(self._load_optional_array(p.coefs, "coefs", allow_txt=False), (int(p.nsegs) + int(p.dspl), natoms, 3))
        t_eval = _validate_t_eval(self._load_optional_array(p.t_eval, "t_eval", allow_txt=True), int(p.nmove))
        w_eval = self._load_optional_array(p.w_eval, "w_eval", allow_txt=True)
        if w_eval is not None and p.update_teval:
            raise ValueError("DMF custom w_eval requires update_teval=False.")
        return coefs, t_eval, _validate_w_eval(w_eval, int(p.nmove) + 2 if t_eval is None else len(t_eval))

    def _resolve_backend(self, base_calc):
        if str(self.params.backend).strip().lower() == "numpy":
            return None, None
        tb = _load_torch_backend()
        return tb, tb.resolve_torch_device_from_calc(base_calc)

    def run(self):
        n_in = len(self.input_images)
        if n_in < 2:
            raise ValueError(f"DMF needs at least 2 structures (reactant + product), got {n_in}.")
        ref_images = list(self.input_images)
        base_calc = ref_images[0].calc
        if base_calc is None:
            raise ValueError("DMF requires a calculator attached to the input structures.")
        p = self.params
        base, _ = os.path.splitext(self.output)
        ext = ".pdb" if ref_images[0].info.get("pdb_template") else ".xyz"
        coefs, t_eval, w_eval = self._prepare_path_parameters(len(ref_images[0]))
        init_path, backend = str(p.init_path).strip().lower(), str(p.backend).strip().lower()
        tb, dev = self._resolve_backend(base_calc)
        dmf_cls = tb.TorchDirectMaxFlux if backend == "torch" else DirectMaxFlux
        fb_fn = tb.interpolate_fbenm_torch if backend == "torch" else interpolate_fbenm
        b_label = f"torch (device={dev}, dtype={tb.TORCH_DTYPE_LABEL})" if backend == "torch" else "numpy"

        self.log_info([
            f"\n{'='*70}\nDirect MaxFlux (DMF) transition-state search\n{'='*70}\n",
            f"Input structures : {n_in} (2 endpoints + {max(n_in - 2, 0)} intermediate guess)\n",
            f"beta             : {p.beta:.4f} 1/eV\nmovable points   : {p.nmove}  (total eval points = {p.nmove + 2})\n",
            f"B-spline         : nsegs={p.nsegs}, degree={p.dspl}\nbackend          : {b_label}\n",
            f"update_teval     : {p.update_teval}\ninitial path     : {'coefs' if coefs is not None else init_path}\n",
            f"ipopt output     : {p.ipopt_out}\nmass weighted    : {p.mass_weighted}\nconvergence      : {p.tol}\n",
        ])

        if coefs is None and init_path == "fbenm":
            self.log_info(["\nGenerating initial DMF path with FB-ENM...\n"])
            fb_opts = {"nsegs": int(p.nsegs), "dspl": int(p.dspl), "mass_weighted": bool(p.mass_weighted),
                       "remove_rotation_and_translation": bool(p.remove_rotation_and_translation), "energy_force_scale": 1.0}
            fb_kw = {"device": dev} if backend == "torch" else {}
            fb_res = fb_fn(ref_images, nmove=int(p.nmove), output_file=(base + "_dmf_fbenm_ipopt.out") if p.ipopt_out else None,
                           correlated=bool(p.fbenm_correlated), fbenm_only_endpoints=False, dmf_options=fb_opts,
                           ipopt_options={"max_iter": int(p.max_iter)}, **fb_kw)
            coefs = self._validate_coefs(np.asarray(fb_res.coefs, dtype=np.float64), (int(p.nsegs) + int(p.dspl), len(ref_images[0]), 3))
            self.log_info(["FB-ENM initial path completed.\n"])
        else:
            self.log_info(["\nUsing linear B-spline initial path.\n" if coefs is None else "\nUsing user-provided B-spline coefficients.\n"])

        dmf_kw = dict(coefs=coefs, nsegs=int(p.nsegs), dspl=int(p.dspl), beta=float(p.beta), nmove=int(p.nmove),
                      update_teval=bool(p.update_teval), mass_weighted=bool(p.mass_weighted),
                      remove_rotation_and_translation=bool(p.remove_rotation_and_translation),
                      energy_force_scale=EV_PER_HARTREE, t_eval=t_eval, w_eval=w_eval)
        if backend == "torch":
            dmf_kw["device"] = dev
        mxflx = dmf_cls(ref_images, **dmf_kw)
        mxflx.batch_size = p.batch_size
        for img in mxflx.images:
            img.calc = base_calc
        ip_opts = {"max_iter": int(p.max_iter)}
        if p.ipopt_out:
            ip_opts["output_file"] = base + "_dmf_ipopt.out"
        mxflx.add_ipopt_options(ip_opts)

        ep_E, _ = energy_forces_images([mxflx.images[0], mxflx.images[-1]], p.batch_size, force_consistent=False)
        E_R, E_P = ep_E
        self.log_info([f"\nFixed endpoints:\n    Reactant  E = {E_R: .8f} Eh\n    Product   E = {E_P: .8f} Eh\n    dE(P-R)     = {(E_P - E_R) * KCAL_PER_EH: .4f} kcal/mol\n",
                       "\nSolving the direct MaxFlux variational problem (IPOPT)...\n"])
        try:
            _, info = mxflx.solve(tol=p.tol)
        except Exception as e:
            self.log_error(f"DMF optimization failed: {e}")
            raise
        msg = info.get("status_msg", b"")
        msg = msg.decode(errors="ignore") if isinstance(msg, bytes) else msg
        self.log_info([f"\nIPOPT status : {info.get('status')}  ({msg})\nobjective    : {info.get('obj_val', float('nan')): .8f} eV  (internal soft-max barrier estimate)\n",
                       f"IPOPT log    : {(base + '_dmf_ipopt.out') if p.ipopt_out else 'disabled'}\n"])

        mxflx.get_forces()
        e0_ev = float(mxflx.e0)
        _, tmax, _ = mxflx.interpolate_energies()
        ts_atoms = mxflx.images[0].copy()
        ts_atoms.set_positions(mxflx.get_positions(t=np.array([tmax]))[0])
        ts_atoms.calc = base_calc
        E_ts, F_ts = energy_forces_single(base_calc, ts_atoms, force_consistent=False)
        maxF_ts = float(np.max(np.linalg.norm(F_ts, axis=1)))
        E_path = (_to_f64(mxflx.energies) + e0_ev) * EV2HARTREE
        F_path = np.asarray(mxflx.forces) * EV2HARTREE

        path_f, tmax_f, traj_f = base + "_dmf_mep" + ext, base + "_dmf_tmax" + ext, base + "_dmf_tmax_traj" + ext
        _write_xyz(path_f, list(mxflx.images), energies=list(E_path), forces=F_path)
        _write_xyz(tmax_f, [ts_atoms], energies=[E_ts], forces=[F_ts])
        if mxflx.history.images_tmax:
            _write_xyz(traj_f, list(mxflx.history.images_tmax))
        ref_res = self._refine_ts(ts_atoms, base_calc, base) if p.refine else None

        tmax_idx = int(np.argmin(np.abs(_to_f64(mxflx.t_eval) - float(tmax))))
        summary = [
            "\n---------------------------------------------------------------\n                         DMF PATH SUMMARY\n---------------------------------------------------------------\n",
            "Energies in Eh (dE vs reactant in kcal/mol).\n\nPoint   t_eval        E(Eh)       dE(kcal/mol)\n",
            *(f"{i:3d}   {t:8.4f}   {E: 13.6f}   {(E - E_R) * KCAL_PER_EH: 10.3f}{' <= tmax / TS guess' if i == tmax_idx else ''}\n" for i, (t, E) in enumerate(zip(mxflx.t_eval, E_path))),
            "\n---------------------------------------------------------------\n              DMF TMAX / TS GUESS (highest point of path)\n---------------------------------------------------------------\n",
            f"t_max                       ....  {tmax: .4f}\nE(t_max)                    ....  {E_ts: .8f} Eh\n",
            f"Forward barrier (t_max - R) ....  {(E_ts - E_R) * KCAL_PER_EH: .3f} kcal/mol\nReverse barrier (t_max - P) ....  {(E_ts - E_P) * KCAL_PER_EH: .3f} kcal/mol\n",
            f"max|F| at t_max guess       ....  {maxF_ts: .6f} Eh/Angstrom\n\nt_max / TS guess XYZ (Angstrom):\n", _atoms_to_xyz(ts_atoms),
        ]
        if ref_res is not None:
            summary.extend([
                f"\n---------------------------------------------------------------\n                      DMF-{ref_res['method_label']} REFINEMENT\n---------------------------------------------------------------\n",
                f"Energy (refined TS)                  ....  {ref_res['energy']: .8f} Eh\nmax|F| (refined TS)                  ....  {ref_res['max_force']: .6f} Eh/Angstrom\nRMS |F| (refined TS)                 ....  {ref_res['rms_force']: .6f} Eh/Angstrom\n",
                "\n-----------------------------------------\n  REFINED TS STRUCTURE (ANGSTROEM)\n-----------------------------------------\n", _atoms_to_xyz(ref_res["atoms"]),
            ])
        self.log_info(summary + [f"\nWrote DMF MEP to          : {path_f}\nWrote DMF t_max to        : {tmax_f}\nWrote t_max trajectory to : {traj_f}\n"]
                      + ([f"Wrote refined TS structure to:  {ref_res['ts_file']}\n"] if ref_res is not None else []))
        self.results = {"images": list(mxflx.images), "energy": E_path, "forces": F_path, "ts_atoms": ts_atoms,
                        "ts_energy": E_ts, "ts_forces": F_ts, "iterations": max(0, len(mxflx.history.energies) - 1),
                        "converged": bool(info["status"] in (0, 1))}
        return self.results["images"]

    def _refine_ts(self, ts_atoms: Atoms, base_calc, base: str):
        method = (self.params.refine or "").strip().lower()
        if method not in ("prfo", "dimer"):
            self.log_info([f"\nUnknown refine method '{self.params.refine}', skipping refinement.\n"])
            return None
        ext = ".pdb" if ts_atoms.info.get("pdb_template") else ".xyz"
        refine_ts = base + f"_dmf_refine_{method}_ts" + ext
        guess = ts_atoms.copy(); guess.calc = base_calc
        self.log_info([f"\n---------------------------------------------------------------\nStarting DMF TS refinement with {method.upper()} from t_max guess\n---------------------------------------------------------------\n"])
        try:
            if method == "prfo":
                from .PRFO import PRFO
                job = PRFO(atoms=guess, output=self.output, paras=self._paras)
            else:
                from .dimer import Dimer
                job = Dimer(output=self.output, atoms_init=guess, paras=self._paras)
            refined = job.run()
            E_ref, F_ref = float(job.results["energy"]), _to_f64(job.results["forces"])
            fn = np.linalg.norm(F_ref, axis=1)
            _write_xyz(refine_ts, [refined], energies=[E_ref], forces=[F_ref])
            return {"atoms": refined, "energy": E_ref, "forces": F_ref, "max_force": float(np.max(fn)),
                    "rms_force": float(np.sqrt(np.mean(fn ** 2))), "method_label": method.upper(), "ts_file": refine_ts}
        except Exception as e:
            self.log_error(f"DMF TS refinement with '{method}' failed: {e}")
            self.log_info([f"Refinement ({method}) failed: {e}\n"])
            return None


class HistoryBase:
    def __init__(self):
        self.forces, self.energies, self.coefs, self.angs, self.tmax, self.images_tmax, self.duals = [], [], [], [], [], [], []


class HistoryDMF(HistoryBase):
    def __init__(self):
        super().__init__()
        self.t_eval = []


class VariationalPathOpt(ABC, cyipopt.Problem):
    def __init__(self, ref_images, coefs=None, nsegs=4, dspl=3, remove_rotation_and_translation=True, mass_weighted=False,
                 calc_factory=None, energy_force_scale=1.0, parallel=False, t_eval=None, w_eval=None,
                 n_vel=None, n_trans=None, n_rot=None, eps_vel=0.01, eps_rot=0.01):
        self.parallel, self.batch_size, self.energy_force_scale = parallel, None, float(energy_force_scale)
        if t_eval is None:
            self._nimages = 2 * nsegs + 1
        else:
            t_eval = np.asarray(t_eval, dtype=np.float64)
            if t_eval.ndim != 1:
                raise ValueError("DMF t_eval must be a 1D array.")
            self._nimages = len(t_eval)
        self.images = [ref_images[0].copy() for _ in range(self._nimages)]
        self.calc_factory = calc_factory
        if calc_factory is not None:
            for i, img in enumerate(self.images):
                img.calc = calc_factory(i)
        self.natoms = len(ref_images[0])
        self._masses = ref_images[0].get_masses() if mass_weighted else np.ones(self.natoms)
        self._mass_fracs = self._masses / np.sum(self._masses)
        self.remove_rotation_and_translation, self.eps_vel, self.eps_rot = remove_rotation_and_translation, eps_vel, eps_rot

        self.nsegs, self.dspl, self.nbasis = nsegs, dspl, nsegs + dspl
        self._t_knot = np.concatenate([np.zeros(dspl), np.linspace(0.0, 1.0, nsegs + 1), np.ones(dspl)])
        basis = [BSpline(self._t_knot, np.identity(self.nbasis)[i], dspl) for i in range(self.nbasis)]
        self._basis = [basis, [b.derivative(1) for b in basis], [b.derivative(2) for b in basis]]

        self.set_t_eval(np.linspace(0.0, 1.0, 2 * nsegs + 1) if t_eval is None else t_eval)
        self.set_w_eval(w_eval)
        self.n_vel = 4 * nsegs if n_vel is None else n_vel
        self.t_vel = np.linspace(0.0, 1.0, self.n_vel + 1)
        self.n_trans = 2 * nsegs if n_trans is None else n_trans
        self.t_trans = np.linspace(0.0, 1.0, self.n_trans + 1)[1:-1]
        self.n_rot = 2 * nsegs if n_rot is None else n_rot
        self.t_rot = np.linspace(0.0, 1.0, self.n_rot + 1)
        self._P_vel, self._P_trans, self._P_rot = self._get_basis_values(self.t_vel), self._get_basis_values(self.t_trans), self._get_basis_values(self.t_rot)

        self.angs = np.zeros(3)
        if coefs is not None:
            coefs = np.asarray(coefs, dtype=np.float64)
            if coefs.shape != (self.nbasis, self.natoms, 3):
                raise ValueError(f"DMF coefs must have shape {(self.nbasis, self.natoms, 3)}, got {coefs.shape}.")
            self.coefs = coefs
        else:
            self.coefs = self._get_coefs_from_ref_images(ref_images)
        self._coefs0 = self.coefs.copy()
        self.set_positions()
        self._jac_trans = np.einsum("a,bi,st->isbat", self._mass_fracs, self._P_trans[0], np.identity(3))
        self.forces = self.energies = None
        self.history = HistoryBase()

        nvar = (self.nbasis - 2) * 3 * self.natoms + (3 if remove_rotation_and_translation else 0)
        self.var_scales = 1.0
        cl = np.full(self.t_vel.size - 1, 1.0 - eps_vel)
        cu = np.full(self.t_vel.size - 1, 1.0 + eps_vel)
        if remove_rotation_and_translation:
            zt, mr = np.zeros(3 * self.t_trans.size), 3 * (self.t_rot.size - 1)
            cl = np.hstack([cl, zt, np.full(mr, -eps_rot)])
            cu = np.hstack([cu, zt, np.full(mr, eps_rot)])
        cyipopt.Problem.__init__(self, n=nvar, m=len(cl), lb=np.full(nvar, -2.0e19), ub=np.full(nvar, 2.0e19), cl=cl, cu=cu)
        self.ipopt_options = {}
        self.add_ipopt_options({
            "tol": 1.0, "dual_inf_tol": 0.04, "constr_viol_tol": 0.01, "compl_inf_tol": 0.01,
            "nlp_scaling_method": "user-scaling", "obj_scaling_factor": 0.1,
            "limited_memory_initialization": "constant", "limited_memory_init_val": 2.5, "accept_every_trial_step": "yes",
        })

    def _get_basis_values(self, t_seq):
        return np.array([[[b(t) for t in t_seq] for b in self._basis[nu]] for nu in range(3)])

    def set_t_eval(self, t_eval):
        self.t_eval = t_eval
        self._P_eval = self._get_basis_values(t_eval)

    def set_w_eval(self, w_eval=None):
        if w_eval is not None:
            w_eval = _validate_w_eval(w_eval, self.t_eval.size)
            self.w_eval = w_eval
        else:
            w = np.zeros_like(self.t_eval)
            w[0] = 0.5 * (self.t_eval[1] - self.t_eval[0])
            w[-1] = 0.5 * (self.t_eval[-1] - self.t_eval[-2])
            w[1:-1] = 0.5 * (self.t_eval[2:] - self.t_eval[:-2])
            self.w_eval = w

    def _get_coefs_from_ref_images(self, ref_images):
        copies = [img.copy() for img in ref_images]
        if self.remove_rotation_and_translation:
            prev = None
            for img in copies:
                img.translate(-self._mass_fracs @ img.get_positions())
                if prev is not None:
                    r = Rotation.align_vectors(prev.get_positions(), img.get_positions(), weights=self._masses)[0]
                    img.set_positions(r.apply(img.get_positions()))
                prev = img
        pos_ref = np.array([img.get_positions() for img in copies])
        diff = pos_ref[1:] - pos_ref[:-1]
        l = np.sqrt((self._masses[None, :, None] * diff ** 2).sum(axis=(1, 2)))
        t_ref = np.concatenate(([0.0], np.cumsum(l) / np.sum(l)))
        t_int = np.linspace(0.0, 1.0, 4 * self.nsegs + 1)[1:-1]
        pos_int = interp1d(t_ref, pos_ref, axis=0)(t_int)
        P0 = self._get_basis_values(t_int)[0]
        x = pos_int - np.tensordot(P0[0], pos_ref[0], 0) - np.tensordot(P0[-1], pos_ref[-1], 0)
        y = np.tensordot(P0[1:-1], x, 1).reshape(-1, 3 * self.natoms)
        coefs = np.empty((self.nbasis, self.natoms, 3))
        coefs[0], coefs[-1] = pos_ref[0], pos_ref[-1]
        coefs[1:-1] = np.linalg.solve(P0[1:-1] @ P0[1:-1].T, y).reshape(-1, self.natoms, 3)
        return coefs

    def get_positions(self, t=None, P=None, nu=0):
        Pt = self._get_basis_values(self.t_eval if t is None else t) if P is None else P
        return np.tensordot(Pt[nu].T, self.coefs, 1)

    def _get_rot_mats(self, deriv: bool = False):
        M = np.zeros((3, 3, 3))
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            c, s = np.cos(self.angs[i]), np.sin(self.angs[i])
            if not deriv:
                M[i, i, i], M[i, j, j], M[i, j, k], M[i, k, j], M[i, k, k] = 1.0, c, -s, s, c
            else:
                M[i, j, j], M[i, j, k], M[i, k, j], M[i, k, k] = -s, -c, c, -s
        return M

    def set_coefs_angs(self, coefs=None, angs=None):
        if coefs is not None: self.coefs = coefs
        if angs is not None: self.angs = angs
        R = self._get_rot_mats()
        self.coefs[-1] = self._coefs0[-1] @ R[0] @ R[1] @ R[2]

    def set_positions(self, coefs=None, angs=None):
        self.set_coefs_angs(coefs, angs)
        pos = self.get_positions()
        for i in range(self.t_eval.size):
            self.images[i].set_positions(pos[i])

    def _get_consts_trans(self):
        return self._mass_fracs @ self.get_positions(P=self._P_trans)

    def _get_jac_trans(self):
        return self._jac_trans

    def _get_consts_rot(self):
        pos = self.get_positions(P=self._P_rot)
        return self._mass_fracs @ np.cross(pos[:-1], pos[1:])

    def _get_jac_rot(self):
        pos = self.get_positions(P=self._P_rot)
        y = np.cross(np.identity(3), pos[..., None, :])
        return np.einsum("a,bi,iats->isbat", self._mass_fracs, self._P_rot[0, :, :-1], y[1:]) - np.einsum("a,bi,iats->isbat", self._mass_fracs, self._P_rot[0, :, 1:], y[:-1])

    def _get_consts_vel(self):
        diffs = np.diff(self.get_positions(P=self._P_vel), axis=0)
        d2s = (self._masses[None, :, None] * diffs ** 2).sum(axis=(1, 2))
        return d2s / np.average(d2s)

    def _get_jac_vel(self):
        diffs = np.diff(self.get_positions(P=self._P_vel), axis=0)
        d2s = (self._masses[None, :, None] * diffs ** 2).sum(axis=(1, 2))
        jac_d2s = 2.0 * np.einsum("a,bi,ias->ibas", self._masses, np.diff(self._P_vel[0], axis=1), diffs)
        ave = np.average(d2s)
        return jac_d2s / ave - np.tensordot(d2s, np.average(jac_d2s, axis=0), 0) / (ave ** 2)

    def _get_jac_fin_rot(self):
        R, dR = self._get_rot_mats(), self._get_rot_mats(deriv=True)
        out = np.empty((self.natoms, 3, 3))
        out[..., 0] = self._coefs0[-1] @ dR[0] @ R[1] @ R[2]
        out[..., 1] = self._coefs0[-1] @ R[0] @ dR[1] @ R[2]
        out[..., 2] = self._coefs0[-1] @ R[0] @ R[1] @ dR[2]
        return out

    def _reshape_jacs(self, jacs):
        aligned = np.vstack([j.reshape(-1, self.nbasis, self.natoms, 3) for j in jacs])
        nc = len(aligned)
        jc = aligned[:, 1:-1].reshape(nc, -1)
        out = np.hstack([jc, np.tensordot(aligned[:, -1], self._get_jac_fin_rot())]) if self.remove_rotation_and_translation else jc
        return out[0] if len(out) == 1 else out

    def _reshape_consts(self, consts):
        return np.hstack([np.ravel(c) for c in consts])

    @cached_property
    def _e_f_ends(self):
        f, e, idxs = np.empty((self._nimages, self.natoms, 3)), np.empty(self._nimages), [0, self._nimages - 1]
        self._get_forces_by_img_idxs(idxs, e, f)
        return e[idxs], f[idxs]

    @cached_property
    def _f_ends(self): return self._e_f_ends[1]

    @cached_property
    def _e_ends(self): return self._e_f_ends[0]

    @cached_property
    def e0(self): return np.amin(self._e_ends)

    def get_forces(self):
        forces, energies, idxs = np.empty((self._nimages, self.natoms, 3)), np.empty(self._nimages), []
        _ = self.e0
        for i in range(self._nimages):
            if self.t_eval[i] < 0.01:
                forces[i], energies[i] = self._f_ends[0], self._e_ends[0]
            elif self.t_eval[i] > 0.99:
                R = self._get_rot_mats()
                forces[i], energies[i] = self._f_ends[1] @ R[0] @ R[1] @ R[2], self._e_ends[1]
            else:
                idxs.append(i)
        self._get_forces_by_img_idxs(idxs, energies, forces)
        self.energies, self.forces = energies, forces
        return forces

    def _get_forces_by_img_idxs(self, idxs, energies, forces):
        E, F = energy_forces_images([self.images[i] for i in idxs], self.batch_size, force_consistent=False)
        for slot, i in enumerate(idxs):
            energies[i], forces[i] = E[slot] * self.energy_force_scale, F[slot] * self.energy_force_scale

    @abstractmethod
    def _get_objective(self): ...
    @abstractmethod
    def _get_grad_objective(self): ...
    @abstractmethod
    def _get_func_en(self, en): ...

    def _get_norm_vels(self, nu=0):
        diffs = np.diff(self.get_positions(P=self._P_vel), axis=0)
        norm_dx = np.sqrt(np.sum(self._masses[None, :, None] * diffs ** 2, axis=(1, 2)))
        dt = np.diff(self.t_vel)
        t_fd = np.concatenate(([0.0], 0.5 * (self.t_vel[1:] + self.t_vel[:-1]), [1.0]))
        if nu == 0:
            v = norm_dx / dt
            return interp1d(t_fd, np.concatenate(([v[0]], v, [v[-1]])))(self.t_eval)
        gv = np.einsum("i,bi,a,ias->ibas", 1.0 / (dt * norm_dx), np.diff(self._P_vel[0], axis=1), self._masses, diffs)
        gfd = np.concatenate((gv[:1], gv, gv[-1:]), axis=0)
        return interp1d(t_fd, gfd, axis=0)(self.t_eval)

    def _get_action(self):
        self.set_positions(); self.get_forces()
        fe, _ = self._get_func_en(self.energies)
        return np.sum(self.w_eval * self._get_norm_vels() * fe)

    def _get_grad_action(self):
        self.set_positions(); self.get_forces()
        fe, dfe = self._get_func_en(self.energies)
        return np.tensordot(self.w_eval * fe, self._get_norm_vels(nu=1), 1) - np.tensordot(self._P_eval[0] * self.w_eval * self._get_norm_vels() * dfe, self.forces, 1)

    def interpolate_energies(self, t_eval=None, energies=None, forces=None, coefs=None, delta_e=None):
        t_eval = self.t_eval if t_eval is None else t_eval
        i_fin = np.where(t_eval > 0.99)[0][0]
        t_eval = t_eval[:i_fin + 1]
        energies = (self.energies if energies is None else energies)[:i_fin + 1]
        forces = (self.forces if forces is None else forces)[:i_fin + 1]
        coefs = self.coefs if coefs is None else coefs
        d_en = -np.einsum("bi,bas,ias->i", self._get_basis_values(t_eval)[1], coefs, forces)

        t_pows = np.zeros((2 * len(t_eval), 4))
        for i in range(4):
            t_pows[::2, i] = t_eval ** i
            if i < 3: t_pows[1::2, i + 1] = (i + 1) * t_eval ** i
        ens_dens = np.empty(2 * len(t_eval))
        ens_dens[::2], ens_dens[1::2] = energies, d_en
        polys = np.array([np.linalg.solve(t_pows[2 * i:2 * i + 4], ens_dens[2 * i:2 * i + 4]) for i in range(len(t_eval) - 1)])

        imax = int(np.argmax(energies)) - (0 if d_en[np.argmax(energies)] > 0.0 else 1)
        if imax == -1:
            t_max, e_max = 0.0, energies[0]
        elif imax == i_fin:
            t_max, e_max = 1.0, energies[-1]
        else:
            c = polys[imax]
            t_max = -(c[2] + np.sqrt(c[2] ** 2 - 3.0 * c[1] * c[3])) / (3.0 * c[3])
            e_max = np.sum(np.array([t_max ** i for i in range(4)]) * c)

        if delta_e is not None:
            t_de = []
            for de in delta_e:
                tl = []
                for i in range(len(t_eval) - 1):
                    r = (P.Polynomial(polys[i]) - (e_max - de)).roots()
                    r = r.real[np.abs(r.imag) < 1e-5]
                    tl.append(r[(r >= t_eval[i]) & (r < t_eval[i + 1])])
                t_de.append(np.concatenate(tl) if tl else np.empty(0))
            return polys, t_max, e_max, t_de
        return polys, t_max, e_max

    def solve(self, tol="tight"):
        presets = {"TIGHT": 0.04, "MIDDLE": 0.1, "LOOSE": 0.2}
        if isinstance(tol, float):
            self.add_ipopt_options({"dual_inf_tol": tol})
        elif isinstance(tol, str) and tol.strip().upper() in presets:
            self.add_ipopt_options({"dual_inf_tol": presets[tol.strip().upper()]})
        x, info = super().solve(self.get_x())
        self.set_x(x)
        return x, info

    def add_ipopt_options(self, dict_options):
        self.ipopt_options.update(dict_options)
        for k, v in self.ipopt_options.items():
            self.add_option(k, v)

    def get_x(self):
        x = self.coefs[1:-1].flatten()
        return np.hstack([x, self.angs]) if self.remove_rotation_and_translation else x

    def set_x(self, x):
        nc = (self.nbasis - 2) * 3 * self.natoms
        coefs = self._coefs0.copy()
        coefs[1:-1] = x[:nc].reshape(-1, self.natoms, 3)
        self.set_positions(coefs, x[-3:] if self.remove_rotation_and_translation else np.zeros(3))

    def objective(self, x):
        self.set_x(x)
        return self._get_objective()

    def gradient(self, x):
        self.set_x(x)
        return self._reshape_jacs([self._get_grad_objective()]) * self.var_scales

    def constraints(self, x):
        self.set_x(x)
        cs = [self._get_consts_vel()] + ([self._get_consts_trans(), self._get_consts_rot()] if self.remove_rotation_and_translation else [])
        return self._reshape_consts(cs)

    def jacobian(self, x):
        self.set_x(x)
        js = [self._get_jac_vel()] + ([self._get_jac_trans(), self._get_jac_rot()] if self.remove_rotation_and_translation else [])
        return self._reshape_jacs(js) * self.var_scales

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials):
        self.history.forces.append(self.forces); self.history.energies.append(self.energies)
        self.history.coefs.append(self.coefs); self.history.angs.append(self.angs); self.history.duals.append(inf_du)
        _, tmax, _ = self.interpolate_energies()
        img_t = self.images[0].copy()
        img_t.set_positions(np.tensordot(np.array([b(tmax) for b in self._basis[0]]), self.coefs, 1))
        self.history.tmax.append(tmax); self.history.images_tmax.append(img_t)


class DirectMaxFlux(VariationalPathOpt):
    def __init__(self, ref_images, coefs=None, nsegs=4, dspl=3, remove_rotation_and_translation=True, mass_weighted=False,
                 calc_factory=None, energy_force_scale=1.0, parallel=False, t_eval=None, w_eval=None,
                 n_vel=None, n_trans=None, n_rot=None, eps_vel=0.01, eps_rot=0.01, beta=10.0, nmove=5, update_teval=False,
                 params_t_update=None):
        if params_t_update is None:
            params_t_update = {"max_alpha0": 0.1, "de": 0.15, "dia": 1.0, "mua": 5.0, "dib": 0.2, "mub": 5.0, "epsb": 0.02}
        self.beta, self.params_t_update, self._max_alpha = beta, params_t_update, params_t_update["max_alpha0"]
        self.update_teval, self.nmove = update_teval, nmove
        if w_eval is not None and update_teval:
            raise ValueError("DMF custom w_eval requires update_teval=False.")
        t_init = np.linspace(0.0, 1.0, nmove + 2) if t_eval is None else _validate_t_eval(t_eval, nmove)
        super().__init__(ref_images, coefs=coefs, nsegs=nsegs, dspl=dspl,
                         remove_rotation_and_translation=remove_rotation_and_translation, mass_weighted=mass_weighted,
                         calc_factory=calc_factory, energy_force_scale=energy_force_scale, parallel=parallel,
                         t_eval=t_init, w_eval=_validate_w_eval(w_eval, len(t_init)),
                         n_vel=n_vel, n_trans=n_trans, n_rot=n_rot, eps_vel=eps_vel, eps_rot=eps_rot)
        self.history = HistoryDMF()

    def get_forces(self):
        super().get_forces()
        self.energies -= self.e0
        return self.forces

    def _get_objective(self): return np.log(self._get_action()) / self.beta
    def _get_grad_objective(self): return self._get_grad_action() / self._get_action() / self.beta
    def _get_func_en(self, en):
        e = np.exp(self.beta * en)
        return e, self.beta * e

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials):
        super().intermediate(alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials)
        if not self.update_teval:
            return
        self.history.t_eval.append(self.t_eval)
        _, tmax, emax_i = self.interpolate_energies()
        un_di = inf_du / self.ipopt_options["obj_scaling_factor"] / np.amax(self.var_scales)
        pt = self.params_t_update
        ca = 0.5 * (1.0 + np.tanh(-2.0 * pt["mua"] * (un_di - pt["dia"])))
        cb = 1.0 - 0.5 * pt["epsb"] * (1.0 + np.tanh(-2.0 * pt["mub"] * (un_di - pt["dib"])))
        nmove = self.nmove
        de = min(2.0 / float(nmove + 1) * (emax_i - np.amax(self._e_ends) + self.e0), pt["de"])
        delta_e = de * np.arange(0.5 * (nmove % 2 + 1.0), 0.5 * (nmove + 1.0), 1.0)
        if delta_e.size:
            t_de = self.interpolate_energies(delta_e=delta_e)[3]
            tc_m = np.hstack([tl[tl < tmax] for tl in t_de]) if len(t_de) else np.empty(0)
            tc_p = np.hstack([tl[tl > tmax] for tl in t_de]) if len(t_de) else np.empty(0)
        else:
            tc_m = tc_p = np.empty(0)
        tm = tc_m[np.argsort(np.abs(tc_m - tmax))[:nmove // 2]]
        tp = tc_p[np.argsort(np.abs(tc_p - tmax))[:nmove // 2]]
        if nmove % 2 == 1:
            tp = np.append(tp, tmax)
        temp_t = np.sort(np.append(tm, tp))
        t_eval = self.t_eval.copy()
        if temp_t.size == t_eval[1:-1].size:
            alpha = ca * self._max_alpha
            t_eval[1:-1] = (1.0 - alpha) * t_eval[1:-1] + alpha * temp_t
            self.set_t_eval(t_eval)
            self.set_w_eval()
        self._max_alpha *= cb
