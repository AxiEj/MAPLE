from __future__ import annotations

from typing import cast

import numpy as np
from ase import Atoms

from maple.function.timer import timer
from maple.function.utility import Molecules

from ..jobABC import JobABC


def _analytic_solvent_admitted(calculator, correction, method_attr: str) -> bool:
    return (
        getattr(calculator, "analytic_implicit_derivatives_admitted", False) is True
        and getattr(correction, "analytic_task_derivatives_admitted", False) is True
        and callable(getattr(correction, method_attr, None))
    )


def _validate_implicit_ts_boundary(atoms: Atoms, method: str, params: dict) -> bool:
    """Validate the shared single-geometry, composed-force TS boundary."""
    corr = getattr(getattr(atoms, "calc", None), "solvent_correction", None)
    if corr is None:
        return False
    if method not in {"prfo", "dimer"}:
        raise ValueError("The initial experimental implicit-solvent TS path supports only method=prfo or dimer.")
    if np.any(atoms.get_pbc()):
        raise ValueError("Implicit-solvent TS is non-periodic; periodic boundary conditions are not supported.")
    charge_mode = getattr(corr, "mode", None)
    if charge_mode is None or str(charge_mode).lower() != "fixed":
        raise ValueError(
            "Route 1 implicit-solvent TS requires the correction to declare "
            "mode=fixed; polarizable or undeclared charge response is outside "
            "the initial experimental contract."
        )
    if getattr(corr, "inner_mode", None) is not None:
        raise ValueError("The experimental single-geometry implicit-solvent TS path supports a single solute geometry without inner=prebuilt.")
    if "forces" not in set(getattr(corr, "supported_properties", {"energy"})):
        raise ValueError("Implicit-solvent TS requires an energy-consistent solvent correction with force support.")

    calc = atoms.calc
    if getattr(calc, "SUPPORTS_IMPLICIT_SOLVATION", False) is not True:
        raise ValueError("The calculator must declare SUPPORTS_IMPLICIT_SOLVATION=True before it can enter the Route 1 TS composition path.")
    hessian_mode = str(getattr(calc, "hessian", "")).lower()
    if method == "prfo":
        if hessian_mode == "numerical":
            pass
        elif hessian_mode == "analytic" and _analytic_solvent_admitted(calc, corr, "get_hessian"):
            pass
        elif hessian_mode == "analytic":
            raise ValueError("Implicit-solvent analytic PRFO requires an admitted analytic solvent Hessian.")
        else:
            raise ValueError("Implicit-solvent PRFO requires hessian=numerical or an admitted hessian=analytic solvent derivative backend.")
    elif method == "dimer":
        dimer_params = JobABC._select_subdict(params, ("dimer", "ts"))
        if dimer_params.get("use_hvp") is True and not (
            hessian_mode == "analytic" and _analytic_solvent_admitted(calc, corr, "get_directional_derivatives")
        ):
            raise ValueError("Implicit-solvent Dimer use_hvp=true requires analytic gas and solvent directional derivatives from the same composed potential.")
    return True


class TransitionState(JobABC):
    def __init__(self, output: str, atoms: Atoms | Molecules | list[Atoms], params: dict, method: str | None = None):
        super().__init__(output)
        self.atoms = atoms
        self.params = params
        self.method = method

    def run(self):
        with timer("Transition State Optimization"):
            if self.method is None:
                raise ValueError("Method is not provided.")
            method = str(self.method).lower()

            implicit_ts = False
            if isinstance(self.atoms, Atoms):
                implicit_ts = _validate_implicit_ts_boundary(self.atoms, method, self.params)
            else:
                structures = self.atoms.multiatoms if isinstance(self.atoms, Molecules) else self.atoms
                if any(getattr(getattr(a, "calc", None), "solvent_correction", None) is not None for a in structures):
                    raise ValueError(
                        "The initial experimental implicit-solvent TS path requires "
                        "exactly one Atoms geometry and method=prfo or dimer."
                    )

            if implicit_ts:
                calc = cast(Atoms, self.atoms).calc
                if method == "prfo":
                    derivative = "analytic composed Hessian" if str(getattr(calc, "hessian", "")).lower() == "analytic" else "numerical Hessian"
                else:
                    dimer_params = JobABC._select_subdict(self.params, ("dimer", "DIMER", "ts"))
                    derivative = (
                        "direct analytic composed HVP"
                        if dimer_params.get("use_hvp") is True
                        else "finite-difference curvature from the complete composed forces"
                    )
                self.log_info([
                    f"\nEXPERIMENTAL IMPLICIT-SOLVENT {self.method.upper()} BOUNDARY\n",
                    (
                        "This single-geometry workflow uses the complete composed "
                        f"MLIP+implicit-solvent energy, force, and {derivative}. "
                        "It is a TS candidate-search capability, not a claim of "
                        "convergence or accuracy certification.\n"
                    ),
                ])

            if self.method == "prfo":
                from .algorithm import PRFO
                PRFO(atoms=cast(Atoms, self.atoms), output=self.output, paras=self.params).run()
            elif self.method in {"neb", "autoneb"}:
                if isinstance(self.atoms, list):
                    if len(self.atoms) < 2:
                        msg = (
                            "For NEB method, you should provide at least two structures (initial and final states)."
                            if self.method == "neb"
                            else "For AutoNEB method, you should provide at least two structures."
                        )
                        raise ValueError(msg)
                    target = Molecules(self.atoms) if self.method == "neb" else self.atoms
                elif isinstance(self.atoms, Molecules):
                    target = self.atoms
                else:
                    msg = (
                        "For NEB method, you should provide a Molecules object or a list of at least two structures."
                        if self.method == "neb"
                        else "For AutoNEB method, you should provide a Molecules object or a list of structures."
                    )
                    raise ValueError(msg)
                if self.method == "neb":
                    from .algorithm import NEB
                    NEB(output=self.output, atoms_or_molecules=target, paras=self.params).run()
                else:
                    from .algorithm import AutoNEB
                    AutoNEB(output=self.output, atoms_or_molecules=target, paras=self.params).run()
            elif self.method == "string":
                if not isinstance(self.atoms, list) or len(self.atoms) < 2:
                    raise ValueError("For String method, you should provide at least two structures (initial and final states).")
                from .algorithm import GSM
                GSM(output=self.output, atoms_R=self.atoms[0], atoms_P=self.atoms[1], paras=self.params).run()
            elif self.method == "dimer":
                from .algorithm import Dimer
                atoms_input = self.atoms[0] if isinstance(self.atoms, list) else self.atoms
                Dimer(output=self.output, atoms_init=cast(Atoms, atoms_input), paras=self.params).run()
            else:
                raise ValueError(f"Method {self.method} not recognized. Available methods are: prfo, neb, string, dimer, autoneb.")
