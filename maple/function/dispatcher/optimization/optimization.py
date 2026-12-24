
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
        method = str(self.commandcontrol.get('method') or 'lbfgs').lower()
        if isinstance(self.atoms, (list, Molecules)):
            # Own timer name: member-by-member methods run nested single
            # jobs, whose "Optimization" timer must not already be running.
            with timer("Batch Optimization"):
                return self._run_batch(method)
        with timer("Optimization"):
            if method == 'lbfgs':
                from .algorithm import LBFGS
                algorithm = LBFGS(self.atoms, output=self.output,
                                  paras=self.commandcontrol)
            elif method == 'rfo':
                from .algorithm import RFO
                algorithm = RFO(self.atoms, output=self.output,
                                paras=self.commandcontrol)
            elif method in ('sd', 'sdcg', 'cg'):
                from .algorithm import SDCG
                algorithm = SDCG(self.atoms, output=self.output,
                                 paras=self.commandcontrol)
            else:
                raise NotImplementedError(
                    f"Unknown opt method: {method!r}. "
                    f"Supported: lbfgs, rfo, sd, sdcg, cg.")
            from ..pure_nonmd_status import (
                is_route2_workflow_status_enabled, make_status, optimization_metrics,
            )
            try:
                atoms = algorithm.run()
                self.results = algorithm.results
            except Exception as exc:
                if not is_route2_workflow_status_enabled(self.atoms):
                    raise
                self.atoms._maple_nonmd_status = make_status(
                    workflow="opt", method=method, converged=False,
                    termination_class="execution_failure",
                    termination_reason="optimizer_execution_failed",
                    iterations=int(getattr(algorithm, "last_iterations", 0)),
                    final_metrics={"last_recorded_metrics": optimization_metrics(self.atoms)},
                    atoms=self.atoms, error_type=type(exc).__name__, error=str(exc),
                )
                return self.atoms
            if not is_route2_workflow_status_enabled(atoms):
                return atoms
            converged = bool(getattr(algorithm, "last_converged", False))
            status = make_status(
                workflow="opt",
                method=method,
                converged=converged,
                termination_reason=(
                    "convergence_criteria_satisfied" if converged
                    else "maximum_iterations_reached"
                ),
                iterations=int(getattr(algorithm, "last_iterations", 0)),
                final_metrics=optimization_metrics(atoms),
                atoms=atoms,
            )
            atoms._maple_nonmd_status = status
            return atoms

    def _run_batch(self, method):
        from .algorithm.LBFGS import LBFGSParams
        from .algorithm.blbfgs import BatchLBFGS
        mols = self.atoms if isinstance(self.atoms, Molecules) else Molecules(self.atoms)
        if self._route2_member_batch(mols.multiatoms):
            return self._run_route2_members(method, mols)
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
            return result
        from .algorithm._common import member_outputs, batch_results
        outputs = member_outputs(self.output, mols.multiatoms, ('_opt', '_opt_traj'))
        result = []
        self.results = batch_results(mols.multiatoms)
        for i, (atoms, output) in enumerate(zip(mols.multiatoms, outputs)):
            job = Optimization(params=self.commandcontrol, output=output, atoms=atoms)
            result.append(job.run())
            for name in ('energy', 'forces', 'iterations', 'converged'):
                self.results[name][i] = job.results[name]
            self.log_info([f'Member {i + 1}: {method.upper()} '
                           f'{"converged" if job.results["converged"] else "NOT converged"} '
                           f'after {job.results["iterations"]} iterations.\n'])
        return result

    @staticmethod
    def _route2_member_batch(members) -> bool:
        """Whether every structure uses one calculator of a member-batch profile."""
        from maple.function.route2_smd_profiles import route2_member_batch_allowed

        calc = members[0].calc
        if any(atoms.calc is not calc for atoms in members):
            return False
        raw = getattr(calc, "raw_calculator", calc)
        spec = getattr(raw, "profile_spec", None)
        return spec is not None and route2_member_batch_allowed(spec, "opt")

    def _run_route2_members(self, method, mols):
        """V5 member batch: every member is one single-structure Route-2 OPT.

        L-BFGS advances all members together (one native batch evaluation per
        iteration) and isolates a member whose evaluation fails.  The other
        methods run the single-structure job member by member.  Each member
        gets the internal status that the same single-structure job records.
        """
        from .algorithm.LBFGS import LBFGSParams
        from .algorithm.blbfgs import BatchLBFGS
        from .algorithm._common import member_output_paths, member_outputs
        from ..pure_nonmd_status import (
            MemberBatchResult, make_status, optimization_metrics,
        )
        members = list(mols.multiatoms)
        if method != 'lbfgs':
            outputs = member_outputs(self.output, members, ('_opt', '_opt_traj'))
            statuses = []
            for atoms, output in zip(members, outputs):
                Optimization(params=self.commandcontrol, output=output, atoms=atoms).run()
                statuses.append(atoms._maple_nonmd_status)
            return MemberBatchResult(tuple(outputs), tuple(statuses))
        params = self._init_params(LBFGSParams, self.commandcontrol, ('lbfgs', 'opt'))
        job = BatchLBFGS(
            output=self.output, memory=params.memory, curvature=params.curvature,
            maxstep=params.max_step, maxiter=params.max_iter,
            device=getattr(members[0].calc, 'device', 'cpu'), verbose=params.verbose,
            batch_size=self.commandcontrol.get('batch_size'), isolate_failures=True,
        )
        job.run(mols)
        self.results = job.results
        statuses = []
        for index, atoms in enumerate(members):
            failure = job.failures.get(index)
            if failure is not None:
                status = make_status(
                    workflow="opt", method=method, converged=False,
                    termination_class="execution_failure",
                    termination_reason="optimizer_execution_failed",
                    iterations=int(failure['iteration']),
                    final_metrics={"last_recorded_metrics": failure['metrics']},
                    atoms=atoms, error_type=failure['error_type'],
                    error=failure['error'],
                )
            else:
                converged = bool(job.results['converged'][index])
                status = make_status(
                    workflow="opt", method=method, converged=converged,
                    termination_reason=(
                        "convergence_criteria_satisfied" if converged
                        else "maximum_iterations_reached"
                    ),
                    iterations=int(job.results['iterations'][index]),
                    final_metrics=optimization_metrics(atoms),
                    atoms=atoms,
                )
            atoms._maple_nonmd_status = status
            statuses.append(status)
        outputs = member_output_paths(self.output, len(members))
        return MemberBatchResult(tuple(outputs), tuple(statuses))


# Backward compatibility for the historical misspelling.
Optmization = Optimization
