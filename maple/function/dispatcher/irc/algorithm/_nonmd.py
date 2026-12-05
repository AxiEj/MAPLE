"""Outcome preservation for the explicitly selected pure non-MD IRC path."""
from __future__ import annotations

import numpy as np

from ._terminal import is_v4_algorithm


class IRCIterationLimit(RuntimeError):
    """A bounded numerical subproblem stopped before a valid next step."""


def is_nonmd(algorithm):
    return getattr(algorithm, "preselected_mode_mw", None) is not None


def preselected_mode_message(label, diagnostic):
    if diagnostic.get("selection_kind") == "explicit_raw_negative_candidate":
        description = "explicit raw-negative candidate mode"
    elif diagnostic.get("selection_kind") == "computed_index_one_automatic":
        description = "automatic computed-index-one internal mode"
    else:
        description = "uncertainty-resolved internal negative mode"
    return f"\n[INFO] {label}: Using dispatcher-preselected {description}.\n"


def remember_initial(algorithm, energy, max_force, rms_force):
    if is_nonmd(algorithm):
        algorithm._active_direction_log["initial_evaluation"] = {
            "E": float(energy), "maxG": float(max_force), "rmsG": float(rms_force),
            "x": algorithm.atoms.get_positions().copy(),
        }


def finish_direction(algorithm, title, records, energy_ts, reason, converged):
    # Keys every IRC direction result carries (mainline batch/results contract);
    # Route-2 non-MD runs add their termination fields below.
    result = {"title": title, "records": records, "E_ts": energy_ts,
              "iterations": len(records) - 1, "converged": converged}
    if is_nonmd(algorithm):
        last = records[-1] if records else None
        result.update(
            converged=bool(converged), termination_reason=reason,
            termination_class="converged" if converged else "bounded_nonconvergence",
            iterations=max(0, len(records) - 1), endpoint_minimum_verified=False,
            final_metrics={} if last is None else {
                "energy_hartree": float(last["E"]),
                "max_force_hartree_per_angstrom": float(last["maxG"]),
                "rms_force_hartree_per_angstrom": float(last["rmsG"]),
            },
        )
        algorithm._active_direction_log = result
    return result


def run_directions(algorithm, positions_ts, mode_mw, energy_ts, **side_inputs):
    """Use one mode in both directions and retain each outcome, including errors.

    ``side_inputs`` are passed unchanged to every ``_one_side`` call (HPC and
    EulerPC also take the TS Hessian and forces, ``H_cart_ts``/``F_ts_cart``).
    """
    mode = np.asarray(mode_mw, dtype=float)
    if mode.shape != (3 * len(algorithm.atoms),) or not np.isfinite(mode).all() or not np.linalg.norm(mode):
        raise ValueError("preselected IRC mode must be a finite nonzero 3N vector")
    result = {}
    algorithm.completed_directions = result
    for name, sign in (("forward", 1.0), ("backward", -1.0)):
        algorithm.atoms.set_positions(np.asarray(positions_ts).reshape(-1, 3))
        algorithm._active_direction_log = {
            "title": name, "E_ts": energy_ts, "records": [],
            "termination_reason": "direction_execution_failed",
        }
        try:
            side = algorithm._one_side(
                forward=name == "forward", sign=sign, q_ts_cart=positions_ts,
                v_neg_mw=mode.copy(), E_ts=energy_ts, **side_inputs,
            )
        except Exception as exc:
            side = dict(algorithm._active_direction_log)
            if not side["records"] and "initial_evaluation" in side:
                side["records"] = [side["initial_evaluation"]]
            numerical_limit = isinstance(exc, IRCIterationLimit)
            side.update(
                converged=False,
                termination_reason=str(exc) if numerical_limit else side["termination_reason"],
                termination_class="bounded_nonconvergence" if numerical_limit else "execution_failure",
                iterations=max(0, len(side["records"]) - 1),
                endpoint_minimum_verified=False, error_type=type(exc).__name__, error=str(exc),
            )
        if is_v4_algorithm(algorithm) and side.get("records"):
            authoritative = side["records"][-1]
            algorithm.atoms.set_positions(authoritative["x"])
            if hasattr(algorithm, "_mw_from_cart"):
                algorithm.mw_coords = algorithm._mw_from_cart(
                    np.asarray(authoritative["x"]).reshape(-1)
                )
        result[name] = side
    forward, backward = result["forward"], result["backward"]
    result["summary"] = {}
    if forward["records"] and backward["records"]:
        result["summary"] = algorithm._merge_and_mark_ts(forward, backward)
        if algorithm.p.write_traj:
            algorithm._write_trajs(forward, backward)
    result["completed_directions"] = ["forward", "backward"]
    return result
