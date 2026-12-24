
from ase import Atoms

from ..jobABC import JobABC
from maple.function.utility import Molecules

from maple.function.timer import timer


class Optimization(JobABC):
    def __init__(self, params: dict, output: str, atoms: Atoms):
        super().__init__(output)
        self.atoms = atoms
        self.commandcontrol = params

    def run(self):
        with timer("Optimization"):
            method = str(self.commandcontrol.get('method') or 'lbfgs').lower()
            if isinstance(self.atoms, (list, Molecules)):
                return self._run_batch(method)
            return self._run_single(method)

    def _run_single(self, method):
        """One structure; no timer of its own (members of a batch reuse it)."""
        if method == 'lbfgs':
            from .algorithm import LBFGS
            job = LBFGS(self.atoms, output=self.output, paras=self.commandcontrol)
        elif method == 'rfo':
            from .algorithm import RFO
            job = RFO(self.atoms, output=self.output, paras=self.commandcontrol)
        elif method in ('sd', 'sdcg', 'cg'):
            from .algorithm import SDCG
            job = SDCG(self.atoms, output=self.output, paras=self.commandcontrol)
        elif method in ('tric', 'dlc'):
            from .algorithm import TRIC
            paras = dict(self.commandcontrol)
            paras.setdefault('coord_type', method)
            job = TRIC(self.atoms, output=self.output, paras=paras)
        else:
            raise NotImplementedError(f"Unknown opt method: {method!r}. "
                                      "Supported: lbfgs, rfo, sd, sdcg, cg, tric, dlc.")
        result = job.run()
        self.results = job.results
        return result

    def _run_batch(self, method):
        from .algorithm.LBFGS import LBFGSParams
        from .algorithm.blbfgs import BatchLBFGS
        mols = self.atoms if isinstance(self.atoms, Molecules) else Molecules(self.atoms)
        if method == 'lbfgs':
            params = self._init_params(LBFGSParams, self.commandcontrol, ('lbfgs', 'opt'))
            calc = mols.multiatoms[0].calc
            job = BatchLBFGS(
                output=self.output, memory=params.memory, curvature=params.curvature,
                maxstep=params.max_step, maxiter=params.max_iter,
                device=getattr(calc, 'device', 'cpu'), verbose=params.verbose,
                batch_size=self.commandcontrol.get('batch_size'),
            )
            result = job.run(mols)
            self.results = job.results
            self._write_combined_final_frames(mols.multiatoms)
            return result
        from .algorithm._common import member_outputs, batch_results
        outputs = member_outputs(self.output, mols.multiatoms, ('_opt', '_opt_traj'))
        if method in ('tric', 'dlc') and len(mols.multiatoms) > 1:
            from .algorithm.TRIC import BatchTRIC
            paras = dict(self.commandcontrol)
            paras.setdefault('coord_type', method)
            batch_job = BatchTRIC(
                mols.multiatoms,
                outputs,
                paras=paras,
                batch_size=self.commandcontrol.get('batch_size'),
            )
            result = batch_job.run()
            self.results = batch_job.results
            for i in range(len(mols.multiatoms)):
                self.log_info([f'Member {i + 1}: {method.upper()} '
                               f'{"converged" if self.results["converged"][i] else "NOT converged"} '
                               f'after {self.results["iterations"][i]} iterations.\n'])
            self._write_combined_final_frames(mols.multiatoms)
            return result
        result = []
        self.results = batch_results(mols.multiatoms)
        for i, (atoms, output) in enumerate(zip(mols.multiatoms, outputs)):
            job = Optimization(params=self.commandcontrol, output=output, atoms=atoms)
            # job.run() would start the "Optimization" timer a second time.
            result.append(job._run_single(method))
            for name in ('energy', 'forces', 'iterations', 'converged'):
                self.results[name][i] = job.results[name]
            self.log_info([f'Member {i + 1}: {method.upper()} '
                           f'{"converged" if job.results["converged"] else "NOT converged"} '
                           f'after {job.results["iterations"]} iterations.\n'])
        self._write_combined_final_frames(mols.multiatoms)
        return result

    def _write_combined_final_frames(self, atoms_list):
        """Concatenate member final frames into {base}_opt.xyz in input order.

        The file feeds a following multi-structure job directly
        (XYZTRAJ <charge> <mult> {base}_opt.xyz). Member names follow
        _common.member_outputs: {base}_{i:04d}_opt.xyz. PDB-template members
        keep their per-member .pdb files only.
        """
        import os
        from pathlib import Path
        from ..md.logger import _backup_file

        if any(atoms.info.get('pdb_template') for atoms in atoms_list):
            self.log_info(['PDB-template members: final frames stay in the per-member '
                           '_opt.pdb files; no combined XYZ file is written.\n'])
            return
        base = os.path.splitext(self.output)[0]
        members = [Path(f'{base}_{i:04d}_opt.xyz') for i in range(1, len(atoms_list) + 1)]
        missing = [str(path) for path in members if not path.is_file()]
        if missing:
            self.log_info([f'No combined final-frame file: member files missing ({", ".join(missing)}).\n'])
            return
        combined = Path(f'{base}_opt.xyz')
        _backup_file(combined)
        combined.write_text(''.join(path.read_text() for path in members))
        unconverged = int(len(atoms_list) - sum(bool(x) for x in self.results['converged']))
        note = (f' ({unconverged} member(s) did not converge; their last frames are included)'
                if unconverged else '')
        self.log_info([f'Final frames of all {len(atoms_list)} members written to {combined}{note}\n'])


# Backward compatibility for the historical misspelling.
Optmization = Optimization
