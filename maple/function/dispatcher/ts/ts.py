from typing import List, Union
import numpy as np
from ase import Atoms

from maple.function.timer import timer
from maple.function.utility import Molecules
from ..jobABC import JobABC


class TransitionState(JobABC):
    def __init__(self, output: str, atoms: Union[Atoms, Molecules, List[Atoms]], params: dict, method: str = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = params
        self.method = method

    def _as_molecules(self, label: str) -> Molecules:
        if isinstance(self.atoms, Molecules):
            return self.atoms
        if isinstance(self.atoms, list):
            if len(self.atoms) < 2:
                raise ValueError(f"For {label} method, you should provide at least two structures.")
            return Molecules(self.atoms)
        raise ValueError(f"For {label} method, you should provide a Molecules object or a list of at least two structures.")

    def run(self):
        if isinstance(self.atoms, (list, Molecules)) and self.method in ("prfo", "dimer"):
            return self._run_single_ended_batch()
        pairs = self._endpoint_pairs()
        if pairs is not None:
            if len(pairs) > 1:
                return self._run_paired_paths(pairs)
            self.atoms = list(pairs[0])

        with timer("Transition State Optimization"):
            if self.method is None:
                raise ValueError("Method is not provided.")
            if self.method == "prfo":
                from .algorithm import PRFO
                job = PRFO(atoms=self.atoms, output=self.output, paras=self.params)
            elif self.method == "neb":
                from .algorithm import NEB
                job = NEB(output=self.output, atoms_or_molecules=self._as_molecules("NEB"), paras=self.params)
            elif self.method == "string":
                imgs = self.atoms.multiatoms if isinstance(self.atoms, Molecules) else self.atoms
                if not isinstance(imgs, list) or len(imgs) < 2:
                    raise ValueError("For String method, you should provide at least two structures (initial and final states).")
                from .algorithm import GSM
                job = GSM(output=self.output, atoms_R=imgs[0], atoms_P=imgs[-1], paras=self.params, images=imgs if len(imgs) > 2 else None)
            elif self.method == "dimer":
                from .algorithm import Dimer
                atoms_in = self.atoms[0] if isinstance(self.atoms, list) else self.atoms
                job = Dimer(output=self.output, atoms_init=atoms_in, paras=self.params)
            elif self.method == "autoneb":
                from .algorithm import AutoNEB
                job = AutoNEB(output=self.output, atoms_or_molecules=self._as_molecules("AutoNEB"), paras=self.params)
            elif self.method == "dmf":
                try:
                    import cyipopt  # noqa: F401
                except ImportError as exc:
                    raise ImportError("The Direct MaxFlux needs cyipopt; you should run: conda install -c conda-forge cyipopt") from exc
                from .algorithm.dmf import DMF
                job = DMF(output=self.output, atoms_or_molecules=self._as_molecules("DMF"), paras=self.params)
            else:
                raise ValueError(f"Method {self.method} not recognized. Available methods are: prfo, neb, string, dimer, autoneb, dmf.")
            result = job.run()
            self.results = job.results
            return result

    def _endpoint_pairs(self):
        if self.method not in ("neb", "string", "autoneb", "dmf"):
            return None
        if not isinstance(self.atoms, Molecules) or len(self.atoms.input_groups) != 2:
            return None
        reactants, products = self.atoms.input_groups
        if len(reactants) != len(products):
            raise ValueError("The two endpoint groups must contain the same number of structures")
        pairs = list(zip(reactants, products))
        for i, (aR, aP) in enumerate(pairs, start=1):
            if not np.array_equal(aR.numbers, aP.numbers):
                raise ValueError(f"Endpoint pair {i}: atom numbers and element order must match")
            if any(aR.info.get(k, d) != aP.info.get(k, d) for k, d in (("charge", 0), ("mult", 1))):
                raise ValueError(f"Endpoint pair {i}: charge and multiplicity must match")
            if not np.array_equal(aR.pbc, aP.pbc):
                raise ValueError(f"Endpoint pair {i}: PBC must match")
            if aR.pbc.any() and not np.allclose(aR.cell, aP.cell):
                raise ValueError(f"Endpoint pair {i}: fixed-cell path endpoints must share a cell")
        return pairs

    def _run_single_ended_batch(self):
        from ..optimization.algorithm._common import batch_results, member_outputs
        atoms_list = self.atoms.multiatoms if isinstance(self.atoms, Molecules) else self.atoms
        if self.method == "prfo":
            from .algorithm.BPRFO import BatchPRFO
            from .algorithm.PRFO import PRFOParams
            p = self._init_params(PRFOParams, self.params, ("prfo", "ts"))
            calc = atoms_list[0].calc
            job = BatchPRFO(
                output=self.output, trust_init=p.trust_radius, trust_min=p.trust_min, trust_max=p.trust_max,
                eta_shrink=p.eta_shrink, eta_expand=p.eta_expand, max_outer_iter=p.max_iter,
                recalc=p.recalc, hessian_update=p.hessian_update, evals_eps=p.evals_eps, mu_margin=p.mu_margin,
                max_bisect_it=p.max_bisect_it, device=getattr(calc, "device", "cpu"), batch_size=self.params.get("batch_size"),
            )
            result = job.run(Molecules(atoms_list))
            self.results = job.results
            return result
        outputs = member_outputs(self.output, atoms_list, ("_dimer_traj", "_dimer_ts"))
        self.results = batch_results(atoms_list)
        for i, (atoms, out) in enumerate(zip(atoms_list, outputs)):
            job = TransitionState(output=out, atoms=atoms, params=self.params, method=self.method)
            job.run()
            for name in ("energy", "forces", "iterations", "converged"):
                self.results[name][i] = job.results[name]
            status = "converged" if job.results["converged"] else "NOT converged"
            self.log_info([f"Member {i + 1}: Dimer {status} after {job.results['iterations']} iterations.\n"])
        return atoms_list

    def _run_paired_paths(self, pairs):
        from ..optimization.algorithm._common import member_outputs
        suffixes = (
            "_image_traj", "_mep", "_hei", "_cineb_traj", "_cineb_mep", "_cineb_hei", "_nebts_mep", "_nebts_ts",
            "_reactant_min", "_product_min", "_gsm_grow_final", "_gsm_mep", "_gsm_hei", "_dmf_mep", "_dmf_tmax",
            "_dmf_tmax_traj", "_autoneb_global_mep", "_stringts_mep", "_stringts_ts", "_prfo_traj", "_prfo_ts",
            "_autoneb_intermediates", "_autoneb_ts_list", "_autoneb_tree.json", "_autoneb_path_*_mep",
            "_dmf_ipopt.out", "_dmf_fbenm_ipopt.out",
        )
        outputs = member_outputs(self.output, [pair[0] for pair in pairs], suffixes)
        self.results, result = [], []
        for i, (pair, out) in enumerate(zip(pairs, outputs), start=1):
            job = TransitionState(output=out, atoms=list(pair), params=self.params, method=self.method)
            result.append(job.run())
            self.results.append(job.results)
            self.log_info([f"Member {i}: {self.method.upper()} completed; output: {out}\n"])
        return result
