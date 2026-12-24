"""Torch automatic-differentiation backend for OpenMM's OBC-II/ACE model.

The OBC-II and ACE expressions in this file are derived from OpenMM 8.5.2
``openmm.app.internal.customgbforces`` (pinned source SHA256
``f96a49a9e9ef0528e937481b1c1331b43ad03e6ec3018b478c642b301f07391a``).

Portions copyright (c) 2012-2022 University of Virginia and the Authors.
Authors: Christoph Klein, Michael R. Shirts
Contributors: Jason M. Swails, Peter Eastman, Justin L. MacCallum

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._obc2_cuda import CudaOBC2, select_cuda
from ._obc2_native import (
    NATIVE_SERIAL_BATCH,
    get_obc2_native_lib,
    native_directional,
    native_ef,
    native_hessian,
    native_members_in_flight,
)
from .common import KJ_PER_MOL_PER_HARTREE
from .obc2_parameters import OBC_OFFSET_NM, OBC2Parameters
from .obc2_profile import OBC2_FORMULA_MANIFEST_ID, verify_obc2_profile_manifest
from .result import SolvationDirectionalResult, SolvationResult
from .torch_dense_budget import DEFAULT_DENSE_TORCH_BUDGET, DenseTorchBudget

KINK_MARGIN_NM = 1.0e-8
# In FP32, the non-C1 inner kink (r = s_j - o_i) can shift by ~1e-6 nm between
# FP32 and FP64 coordinates, causing a finite force jump if evaluated inside
# the gap. Guarding 1e-5 nm (1e-4 A) prevents FP32/FP64 split across the kink.
INNER_KINK_MARGIN_FP32_NM = 1.0e-5
# Forces from the hand-derived first derivative of the same scalar; Hessians
# and HVPs keep Torch automatic differentiation.
CLOSED_FORM_FORCE_PROFILE = "obc2-closed-form-gradient-v1"
COULOMB_KJ_MOL_NM_E2 = 138.935485
ACE_KJ_MOL_NM2 = 28.3919551

# Fail-closed domain checks in the priority order of the original sequential
# implementation.  They are evaluated on the model device and read back with
# the branch margins in one host transfer, so a GPU evaluation synchronizes
# once instead of once per check.  The first failing check raises the same
# message as before.
_DOMAIN_CHECK_MESSAGES = (
    "OBC-II atom collision lies within the branch margin.",
    "OBC-II geometry lies within the requested branch/kink margin.",
    "OBC-II effective Born-radius domain is invalid.",
    "OBC-II pair-function square-root domain is invalid.",
    "Torch OBC-II produced a non-finite energy.",
)


@dataclass(frozen=True)
class _KernelConstants:
    """Position-independent factors for one fixed atom set.

    Each value is the same operation, on the same operands, that the energy
    expression previously repeated on every call, so the energy graph and all
    of its derivatives are unchanged.
    """

    charge_squares: Any
    inverse_or: Any
    radius: Any
    sr_squared: Any
    ace_radius_factor: Any
    self_energy_prefactor: float
    pair_energy_prefactor: float
    diagonal: Any
    off_diagonal: Any
    upper_triangle: Any
    charge_products: Any
    one: Any
    zero: Any
    infinity: Any


@dataclass(frozen=True)
class _ForwardTerms:
    """Intermediates of one (possibly batched) energy evaluation.

    Kept only for the closed-form first derivative; every tensor is the same
    object the energy expression used, so the gradient differentiates exactly
    the reported scalar.
    """

    displacement: Any
    distance: Any
    difference: Any
    lower: Any
    upper: Any
    active_pairs: Any
    log_ratio: Any
    psi: Any
    tanh_term: Any
    born: Any
    born_product: Any
    squared_distance: Any
    exponential: Any
    pair_f: Any


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without optional extra
        raise ImportError(
            "Torch OBC-II requires PyTorch. Install a MAPLE MLIP extra that "
            "provides torch."
        ) from exc
    return torch


class TorchOBC2:
    """One zero-salt OBC-II scalar with explicitly identified FP32/FP64 arithmetic."""

    supported_properties = frozenset({"energy", "forces", "hessian", "hvp"})
    # Built lazily after the first pair-graph admission, so construction never
    # allocates N x N storage before the resource budget is checked.  The cache
    # is not keyed: ``_charges``, ``_or``, ``_sr`` and ``parameters`` are the
    # frozen identity of this scalar and must not change after the first call.
    _constant_cache: _KernelConstants | None = None
    _native_cache: tuple | None = None
    _use_native: bool = True

    def __init__(
        self,
        parameters: OBC2Parameters,
        *,
        device="cpu",
        dtype=None,
        resource_budget: DenseTorchBudget = DEFAULT_DENSE_TORCH_BUDGET,
    ):
        torch = _torch()
        if dtype is None:
            dtype = torch.float64
        elif isinstance(dtype, str):
            dtype = {'float32': torch.float32, 'float64': torch.float64}.get(dtype)
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Torch OBC-II dtype must be float32 or float64; half precision is unsupported.")
        if parameters.nonpolar not in {"ace", "none"}:
            raise ValueError("Torch OBC-II nonpolar must be 'ace' or 'none'.")
        self.parameters = parameters
        self.source_compatibility = verify_obc2_profile_manifest()
        self.device = torch.device(device)
        self.dtype = dtype
        if not isinstance(resource_budget, DenseTorchBudget):
            raise TypeError("resource_budget must be a DenseTorchBudget.")
        self.resource_budget = resource_budget
        self._charges = torch.as_tensor(
            np.array(parameters.charges, copy=True), dtype=dtype, device=self.device
        )
        self._or = torch.as_tensor(
            np.array(parameters.offset_radii_nm, copy=True),
            dtype=dtype,
            device=self.device,
        )
        self._sr = torch.as_tensor(
            np.array(parameters.scaled_offset_radii_nm, copy=True),
            dtype=dtype,
            device=self.device,
        )
        dielectric = 1.0 / parameters.solute_dielectric - 1.0 / parameters.solvent_dielectric
        self._c_pair = -COULOMB_KJ_MOL_NM_E2 * dielectric
        self._c_self = 0.5 * self._c_pair
        self._cuda = None
        selection = select_cuda(self._charges.device, dtype, self._charges.numel())
        if selection is not None:
            self._cuda = CudaOBC2(
                selection, self._charges, self._or, self._sr, self._c_self,
                self._c_pair, parameters.nonpolar == "ace", KINK_MARGIN_NM, resource_budget,
            )
        self._provenance = {
            "provider": "torch-obc2",
            "runtime_provider": "torch-obc2",
            "preparation_provider": parameters.provenance.get(
                "preparation_provider"
            ),
            "oracle_provider": None,
            "implementation_profile": "torch-obc2-v2",
            "method": "gb",
            "model": "obc2",
            "amber_igb": 5,
            "profile": "obc2-mbondi2",
            "nonpolar": parameters.nonpolar,
            "scalar_profile": parameters.provenance.get("scalar_profile"),
            "equation_profile": parameters.provenance.get("equation_profile"),
            "formula_manifest_id": OBC2_FORMULA_MANIFEST_ID,
            "formula_source_sha256": self.source_compatibility["source_sha256"],
            "canonical_payload_sha256": self.source_compatibility[
                "canonical_payload_sha256"
            ],
            "topology_sha256": parameters.provenance.get("topology_sha256"),
            "ordered_charge_sha256": parameters.provenance.get(
                "ordered_charge_sha256"
            ),
            "derivatives": "closed-form forces; native closed-form or Torch autograd Hessian/HVP",
            "source_compatibility": dict(self.source_compatibility),
            "dtype": str(dtype),
            "arithmetic_profile": "obc2-fp32-v1" if dtype == torch.float32 else "obc2-fp64-v1",
            "device": str(self.device),  # configured Torch device, part of the scalar identity
            "configured_device": str(self.device),
            "platform": "torch",
            "solvent_dielectric": parameters.solvent_dielectric,
            "solute_dielectric": parameters.solute_dielectric,
            "runtime_openmm_required": False,
        }
        self.last_derivative_provenance = None

    @property
    def _native_available(self) -> bool:
        return self._use_native and (self._cuda is not None or get_obc2_native_lib() is not None)

    @property
    def provenance(self):
        """Describe the selected backend, never a previous derivative request."""
        return self._execution_provenance(native=self._native_available)

    def _execution_provenance(
        self, *, native: bool, derivative_implementation: str | None = None,
    ) -> dict[str, Any]:
        receipt = {
            **self._provenance,
            "source_compatibility": dict(self.source_compatibility),
            "execution_backend": "native-cpp-cpu" if native else "torch",
            "execution_device": "cpu" if native else str(self.device),
        }
        if native and self._cuda is not None:
            receipt.update(
                execution_backend="native-cpp-cuda",
                execution_device=str(self._cuda.device),
                cuda_build=dict(self._cuda.identity),
            )
        elif self._cuda is not None:
            receipt["cuda_build"] = None
        if derivative_implementation is not None:
            receipt["derivative_implementation"] = derivative_implementation
        return receipt

    def _positions_numpy(self, atoms) -> np.ndarray:
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        expected = (self._charges.numel(), 3)
        if positions.shape != expected:
            raise ValueError(
                f"Torch OBC-II positions must have shape {expected}, got {positions.shape}."
            )
        if not np.isfinite(positions).all():
            raise ValueError("Torch OBC-II positions must be finite.")
        return positions

    def _positions(self, atoms, *, requires_grad: bool):
        torch = _torch()
        positions = self._positions_numpy(atoms)
        return torch.tensor(
            positions,
            dtype=self.dtype,
            device=self.device,
            requires_grad=requires_grad,
        )

    def _native_params(self):
        cache = getattr(self, "_native_cache", None)
        if cache is None:
            torch = _torch()
            is_fp32 = self.dtype == torch.float32
            np_dtype = np.float32 if is_fp32 else np.float64
            q = np.ascontiguousarray(self._charges.detach().cpu().numpy(), dtype=np_dtype)
            o = np.ascontiguousarray(self._or.detach().cpu().numpy(), dtype=np_dtype)
            s = np.ascontiguousarray(self._sr.detach().cpu().numpy(), dtype=np_dtype)
            use_ace = self.parameters.nonpolar == "ace"
            inner_margin = INNER_KINK_MARGIN_FP32_NM if is_fp32 else KINK_MARGIN_NM
            cache = (q, o, s, self._c_self, self._c_pair, use_ace, is_fp32, inner_margin)
            self._native_cache = cache
        return cache

    @staticmethod
    def _check_native_domain(failed_row, margins_row, *, member: int | None = None) -> dict[str, float]:
        for check_failed, message in zip(failed_row, _DOMAIN_CHECK_MESSAGES):
            if check_failed:
                if member is not None:
                    raise ValueError(f"{message} (batch member {member})")
                raise ValueError(message)
        return {
            "minimum_collision_margin_nm": float(margins_row[0]),
            "minimum_step_margin_nm": float(margins_row[1]),
            "minimum_max_switch_margin_nm": float(margins_row[2]),
            "rejection_margin_nm": KINK_MARGIN_NM,
        }

    def _constants(self) -> _KernelConstants:
        """Return position-independent factors, built once after admission."""
        constants = self._constant_cache
        if constants is None:
            torch = _torch()
            # Cached factors must stay ordinary tensors even if the first call
            # runs under inference mode; later force calls save them for backward.
            with torch.inference_mode(False):
                constants = self._build_constants()
            self._constant_cache = constants
        return constants

    def _build_constants(self) -> _KernelConstants:
        torch = _torch()
        count = self._charges.numel()
        diagonal = torch.eye(count, dtype=torch.bool, device=self.device)
        radius = self._or + OBC_OFFSET_NM
        dielectric = (
            1.0 / self.parameters.solute_dielectric
            - 1.0 / self.parameters.solvent_dielectric
        )
        return _KernelConstants(
            charge_squares=self._charges * self._charges,
            inverse_or=1.0 / self._or,
            radius=radius,
            sr_squared=self._sr[None, :] * self._sr[None, :],
            ace_radius_factor=(radius + 0.14) ** 2,
            self_energy_prefactor=-0.5 * COULOMB_KJ_MOL_NM_E2 * dielectric,
            pair_energy_prefactor=-COULOMB_KJ_MOL_NM_E2 * dielectric,
            diagonal=diagonal,
            off_diagonal=~diagonal,
            upper_triangle=torch.triu(
                torch.ones((count, count), dtype=torch.bool, device=self.device),
                diagonal=1,
            ),
            charge_products=self._charges[:, None] * self._charges[None, :],
            one=torch.ones((), dtype=self.dtype, device=self.device),
            zero=torch.zeros((), dtype=self.dtype, device=self.device),
            infinity=torch.full((), float("inf"), dtype=self.dtype, device=self.device),
        )

    def _pair_geometry(self, positions_angstrom, *, derivative_order: int):
        """Return pair tensors plus unread (collision, step, max-switch) margins.

        ``positions_angstrom`` is ``(N, 3)`` or ``(B, N, 3)``; pair tensors gain
        the same leading batch axis and margins have shape ``(3, *batch)``.
        """
        torch = _torch()
        self.resource_budget.admit_pair_graph(
            int(positions_angstrom.shape[-2]),
            derivative_order=derivative_order,
            label="OBC-II",
        )
        constants = self._constants()
        positions_nm = positions_angstrom * 0.1
        displacement = positions_nm[..., :, None, :] - positions_nm[..., None, :, :]
        squared = torch.sum(displacement * displacement, dim=-1)
        # The diagonal is excluded analytically.  Replacing it before sqrt keeps
        # both first and second autograd passes away from sqrt'(0).
        safe_squared = torch.where(constants.diagonal, constants.one, squared)
        distance = torch.sqrt(safe_squared)
        off_diagonal = constants.off_diagonal

        source_sr = self._sr[None, :]
        target_or = self._or[:, None]
        difference = torch.abs(distance - source_sr)
        lower = torch.maximum(target_or, difference)
        upper = distance + source_sr
        with torch.no_grad():
            # distance + sr - or: its sign selects the active descreening
            # branch; its magnitude is the step-branch margin.
            shifted = upper - target_or
            active = shifted >= 0.0
            # Masked minima replace boolean indexing, which needs a
            # device-to-host element count.  An empty mask still yields +inf.
            pair_axes = (-2, -1)
            margins = torch.stack(
                (
                    torch.amin(
                        torch.where(off_diagonal, distance, constants.infinity),
                        dim=pair_axes,
                    ),
                    torch.amin(
                        torch.where(
                            off_diagonal, torch.abs(shifted), constants.infinity
                        ),
                        dim=pair_axes,
                    ),
                    torch.amin(
                        torch.where(
                            off_diagonal & active,
                            torch.abs(target_or - difference),
                            constants.infinity,
                        ),
                        dim=pair_axes,
                    ),
                    torch.amin(
                        torch.where(
                            off_diagonal & active & (distance < source_sr),
                            torch.abs(target_or - difference),
                            constants.infinity,
                        ),
                        dim=pair_axes,
                    ),
                )
            )
        return (
            displacement,
            distance,
            off_diagonal,
            difference,
            lower,
            upper,
            active,
            margins,
        )

    @staticmethod
    def _branch_checks(margins, derivative_order: int, *, inner_kink_margin: float = KINK_MARGIN_NM):
        """Collision always fails closed; inner non-C1 kink gates order 1; all kinks gate order 2."""
        torch = _torch()
        collision = margins[0] <= KINK_MARGIN_NM
        if derivative_order == 2:
            branch = (margins[1] <= KINK_MARGIN_NM) | (margins[2] <= KINK_MARGIN_NM)
        elif derivative_order == 1 and margins.shape[0] >= 4:
            branch = margins[3] <= inner_kink_margin
        else:
            branch = torch.zeros_like(collision)
        return collision, branch

    @staticmethod
    def _read_checks(failed, margins) -> dict[str, float]:
        """Read checks and margins in one transfer; raise the first failed check."""
        torch = _torch()
        reported_margins = margins[:3]
        values = torch.cat((failed.to(reported_margins.dtype), reported_margins)).tolist()
        checks, (collision, step, max_switch) = values[:-3], values[-3:]
        for check_failed, message in zip(checks, _DOMAIN_CHECK_MESSAGES):
            if check_failed:
                raise ValueError(message)
        return {
            "minimum_collision_margin_nm": collision,
            "minimum_step_margin_nm": step,
            "minimum_max_switch_margin_nm": max_switch,
            "rejection_margin_nm": KINK_MARGIN_NM,
        }

    @staticmethod
    def _read_batch_checks(failed, margins, *, offset: int = 0) -> list[dict[str, float]]:
        """Batched ``_read_checks``: one transfer; the first failing member raises."""
        torch = _torch()
        reported_margins = margins[:3]
        rows = torch.cat((failed.to(reported_margins.dtype), reported_margins)).T.tolist()
        diagnostics = []
        for member, row in enumerate(rows):
            checks, (collision, step, max_switch) = row[:-3], row[-3:]
            for check_failed, message in zip(checks, _DOMAIN_CHECK_MESSAGES):
                if check_failed:
                    raise ValueError(f"{message} (batch member {offset + member})")
            diagnostics.append(
                {
                    "minimum_collision_margin_nm": collision,
                    "minimum_step_margin_nm": step,
                    "minimum_max_switch_margin_nm": max_switch,
                    "rejection_margin_nm": KINK_MARGIN_NM,
                }
            )
        return diagnostics

    def _geometry(self, positions_angstrom, *, derivative_order: int):
        torch = _torch()
        _displacement, distance, off_diagonal, _difference, lower, upper, active, margins = (
            self._pair_geometry(positions_angstrom, derivative_order=derivative_order)
        )
        inner_margin = (
            INNER_KINK_MARGIN_FP32_NM if self.dtype == torch.float32 else KINK_MARGIN_NM
        )
        diagnostics = self._read_checks(
            torch.stack(
                self._branch_checks(
                    margins, derivative_order, inner_kink_margin=inner_margin
                )
            ),
            margins,
        )
        return distance, off_diagonal, lower, upper, active, diagnostics

    def _forward(self, positions_angstrom, *, derivative_order=0):
        """Polar and nonpolar energies (kJ/mol) with unread domain checks.

        Shape-generic over one leading batch axis: ``(N, 3)`` positions give
        scalar energies, ``(B, N, 3)`` give ``(B,)`` energies of independent
        geometries of the same molecule. Returns
        ``(polar, nonpolar, failed, margins, terms)``.
        """
        torch = _torch()
        (
            displacement,
            distance,
            off_diagonal,
            difference,
            lower,
            upper,
            active,
            margins,
        ) = self._pair_geometry(positions_angstrom, derivative_order=derivative_order)
        constants = self._constants()
        # log(L/U) is bound inline so the autograd graph keeps the original
        # operation order (gradient accumulation order is part of the bitwise
        # Hessian/HVP contract).
        integral_expression = 0.5 * (
            1.0 / lower
            - 1.0 / upper
            + 0.25
            * (distance - constants.sr_squared / distance)
            * (1.0 / (upper * upper) - 1.0 / (lower * lower))
            + 0.5 * (log_ratio := torch.log(lower / upper)) / distance
        )
        active_pairs = off_diagonal & active
        pair_integrals = torch.where(
            active_pairs,
            integral_expression,
            constants.zero,
        )
        integral = torch.sum(pair_integrals, dim=-1)
        psi = integral * self._or
        radius = constants.radius
        tanh_term = torch.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi)
        denominator = constants.inverse_or - tanh_term / radius
        born = 1.0 / denominator

        self_energy = constants.self_energy_prefactor * torch.sum(
            constants.charge_squares / born, dim=-1
        )
        born_product = born[..., :, None] * born[..., None, :]
        squared_distance = distance * distance
        exponential = torch.exp(-squared_distance / (4.0 * born_product))
        f_squared = squared_distance + born_product * exponential
        # As above, exclude the diagonal before sqrt to avoid creating an
        # irrelevant diagonal branch in the autograd graph.
        safe_f_squared = torch.where(off_diagonal, f_squared, constants.one)
        pair_f = torch.sqrt(safe_f_squared)
        pair_energy = constants.pair_energy_prefactor * torch.sum(
            torch.where(
                constants.upper_triangle,
                constants.charge_products / pair_f,
                constants.zero,
            ),
            dim=(-2, -1),
        )
        polar = self_energy + pair_energy
        if self.parameters.nonpolar == "ace":
            nonpolar = ACE_KJ_MOL_NM2 * torch.sum(
                constants.ace_radius_factor * (radius / born) ** 6, dim=-1
            )
        else:
            nonpolar = torch.zeros_like(polar)
        inner_margin = (
            INNER_KINK_MARGIN_FP32_NM if self.dtype == torch.float32 else KINK_MARGIN_NM
        )
        collision, branch = self._branch_checks(
            margins, derivative_order, inner_kink_margin=inner_margin
        )
        with torch.no_grad():
            failed = torch.stack(
                (
                    collision,
                    branch,
                    ~torch.all(torch.isfinite(denominator), dim=-1)
                    | torch.any(denominator <= 0.0, dim=-1),
                    ~torch.all(torch.isfinite(safe_f_squared), dim=(-2, -1))
                    | torch.any(safe_f_squared <= 0.0, dim=(-2, -1)),
                    ~torch.isfinite(polar + nonpolar),
                )
            )
        terms = _ForwardTerms(
            displacement=displacement,
            distance=distance,
            difference=difference,
            lower=lower,
            upper=upper,
            active_pairs=active_pairs,
            log_ratio=log_ratio,
            psi=psi,
            tanh_term=tanh_term,
            born=born,
            born_product=born_product,
            squared_distance=squared_distance,
            exponential=exponential,
            pair_f=pair_f,
        )
        return polar, nonpolar, failed, margins, terms

    def _components_kj(self, positions_angstrom, *, derivative_order=0):
        polar, nonpolar, failed, margins, _terms = self._forward(
            positions_angstrom, derivative_order=derivative_order
        )
        diagnostics = self._read_checks(failed, margins)
        return polar, nonpolar, diagnostics

    def _closed_form_gradient(self, terms: _ForwardTerms):
        """dE/dx (Hartree/A) of the reported scalar, without autograd.

        With r_ij in nm, target radius o_i, scaled source radius s_j,
        L_ij = max(o_i, |r_ij - s_j|), U_ij = r_ij + s_j, the Born radii
        B_i = 1/(1/o_i - tanh(t_i)/R_i), t_i = psi_i - 0.8 psi_i^2 + 4.85 psi_i^3,
        psi_i = o_i sum_j I_ij, and P_ij = B_i B_j, f_ij^2 = r^2 + P e^{-r^2/4P}:

          dE/dB_i  = -c_self q_i^2/B_i^2
                     + sum_j (-c_pair q_i q_j / f_ij^2) df_ij/dP_ij B_j
                     - 6 A (R_i + 0.14)^2 R_i^6 / B_i^7          (ACE)
          dB_i/dI_i = B_i^2 sech^2(t_i) (1 - 1.6 psi_i + 14.55 psi_i^2) o_i/R_i
          df/dP = e^{-r^2/4P} (1 + r^2/4P) / (2 f),  df/dr = r (1 - e^{-r^2/4P}/4) / f
          dI_ij/dr = 1/2 [ -L'/L^2 + 1/U^2 + (1 + s^2/r^2)(1/U^2 - 1/L^2)/4
                           + (r - s^2/r)(-2/U^3 + 2 L'/L^3)/4
                           + ((L'/L - 1/U)/r - ln(L/U)/r^2)/2 ],
          L' = sign(r - s) where |r - s| > o, else 0.

        The symmetric pair weight G_ij = g_i dI_ij/dr + g_j dI_ji/dr
        + (dE/df_ij)(df_ij/dr), with g_i = dE/dB_i dB_i/dI_i, gives
        dE/dx_i = sum_j G_ij (x_i - x_j)/r_ij. Inactive descreening pairs and
        the diagonal contribute nothing, exactly as in the energy expression.
        """
        torch = _torch()
        constants = self._constants()
        radius = constants.radius
        distance = terms.distance
        squared_distance = terms.squared_distance
        born = terms.born
        born_product = terms.born_product
        exponential = terms.exponential
        pair_f = terms.pair_f
        off_diagonal = constants.off_diagonal

        pair_energy_derivative = torch.where(
            off_diagonal,
            -constants.pair_energy_prefactor
            * constants.charge_products
            / (pair_f * pair_f),
            constants.zero,
        )
        f_by_product = (
            exponential
            * (1.0 + squared_distance / (4.0 * born_product))
            / (2.0 * pair_f)
        )
        energy_by_born = -constants.self_energy_prefactor * constants.charge_squares / (
            born * born
        ) + torch.sum(
            pair_energy_derivative * f_by_product * born[..., None, :], dim=-1
        )
        if self.parameters.nonpolar == "ace":
            energy_by_born = energy_by_born - 6.0 * ACE_KJ_MOL_NM2 * (
                constants.ace_radius_factor * (radius / born) ** 6 / born
            )
        psi = terms.psi
        born_by_integral = (
            born
            * born
            * (1.0 - terms.tanh_term * terms.tanh_term)
            * (1.0 - 1.6 * psi + 14.55 * psi * psi)
            * self._or
            / radius
        )
        born_weight = energy_by_born * born_by_integral

        source_sr = self._sr[None, :]
        target_or = self._or[:, None]
        lower_slope = torch.where(
            terms.difference > target_or,
            torch.sign(distance - source_sr),
            constants.zero,
        )
        inverse_lower = 1.0 / terms.lower
        inverse_upper = 1.0 / terms.upper
        integral_slope = 0.5 * (
            -lower_slope * inverse_lower * inverse_lower
            + inverse_upper * inverse_upper
            + 0.25
            * (1.0 + constants.sr_squared / squared_distance)
            * (inverse_upper * inverse_upper - inverse_lower * inverse_lower)
            + 0.25
            * (distance - constants.sr_squared / distance)
            * (
                -2.0 * inverse_upper * inverse_upper * inverse_upper
                + 2.0 * lower_slope * inverse_lower * inverse_lower * inverse_lower
            )
            + 0.5
            * (
                (lower_slope * inverse_lower - inverse_upper) / distance
                - terms.log_ratio / squared_distance
            )
        )
        descreening = torch.where(
            terms.active_pairs,
            born_weight[..., :, None] * integral_slope,
            constants.zero,
        )
        pair_weight = (
            descreening
            + descreening.transpose(-1, -2)
            + pair_energy_derivative
            * distance
            * (1.0 - 0.25 * exponential)
            / pair_f
        )
        pair_weight = torch.where(off_diagonal, pair_weight / distance, constants.zero)
        gradient_nm = torch.sum(pair_weight[..., None] * terms.displacement, dim=-2)
        # positions_nm = 0.1 positions_A, and kJ/mol -> Hartree.
        return gradient_nm * (0.1 / KJ_PER_MOL_PER_HARTREE)

    def _energy_hartree(self, positions_angstrom, *, derivative_order=0):
        polar, nonpolar, _diagnostics = self._components_kj(
            positions_angstrom, derivative_order=derivative_order
        )
        return (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE

    def branch_diagnostics(self, atoms) -> dict[str, float]:
        positions = self._positions(atoms, requires_grad=False)
        *_geometry, diagnostics = self._geometry(positions, derivative_order=0)
        return diagnostics

    def evaluate(self, atoms, need_forces: bool = False, calculator=None):
        """Energy and, when requested, closed-form forces of one geometry."""
        return self._evaluate_positions(self._positions_numpy(atoms), need_forces)

    def _evaluate_positions(self, positions_np, need_forces, *, member=None):
        order = 1 if need_forces else 0
        if self._native_available:
            self.resource_budget.admit_pair_graph(
                int(positions_np.shape[0]), derivative_order=order, label="OBC-II",
                native=True,
            )
            if self._cuda is not None:
                out = self._cuda.evaluate(positions_np, need_forces)
            else:
                q, o, s, c_self, c_pair, use_ace, is_fp32, inner_margin = self._native_params()
                out = native_ef(
                    positions_np, q, o, s,
                    c_self=c_self, c_pair=c_pair, use_ace=use_ace,
                    need_forces=need_forces, is_fp32=is_fp32,
                    kink_margin=KINK_MARGIN_NM, inner_kink_margin=inner_margin,
                    kj_per_ha=KJ_PER_MOL_PER_HARTREE,
                )
            if out is not None:
                out_e, out_p, out_np, out_f, out_failed, out_margins = out
                diagnostics = self._check_native_domain(out_failed[0], out_margins[0], member=member)
                energy_value = float(out_e[0])
                polar_value = float(out_p[0])
                nonpolar_value = float(out_np[0])
                provenance = {
                    **self._execution_provenance(
                        native=True,
                        derivative_implementation=(
                            "native-cpp-closed-form-force"
                            if need_forces
                            else "native-cpp-scalar"
                        ),
                    ),
                    "branch_diagnostics": diagnostics,
                    "component_sum_roundoff_hartree": energy_value - (polar_value + nonpolar_value),
                }
                if need_forces:
                    provenance["force_derivative"] = CLOSED_FORM_FORCE_PROFILE
                return SolvationResult(
                    energy_hartree=energy_value,
                    forces_hartree_per_angstrom=None if out_f is None else out_f[0],
                    components_hartree={"polar": polar_value, "nonpolar": nonpolar_value},
                    provenance=provenance,
                )

        torch = _torch()
        positions = torch.tensor(
            positions_np, dtype=self.dtype, device=self.device, requires_grad=False
        )
        with torch.no_grad():
            polar, nonpolar, failed, margins, terms = self._forward(
                positions, derivative_order=order
            )
            diagnostics = self._read_checks(failed, margins)
            forces = None
            if need_forces:
                forces = (-self._closed_form_gradient(terms)).cpu().numpy()
            energy = (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE
            # One host transfer for the three reported scalars.
            energy_value, polar_value, nonpolar_value = (
                torch.stack(
                    (
                        energy,
                        polar / KJ_PER_MOL_PER_HARTREE,
                        nonpolar / KJ_PER_MOL_PER_HARTREE,
                    )
                )
                .cpu()
                .tolist()
            )
        provenance = {
            **self._execution_provenance(
                native=False,
                derivative_implementation=(
                    "torch-closed-form-force" if need_forces else "torch-scalar"
                ),
            ),
            "branch_diagnostics": diagnostics,
            "component_sum_roundoff_hartree": energy_value
            - (polar_value + nonpolar_value),
        }
        if need_forces:
            provenance["force_derivative"] = CLOSED_FORM_FORCE_PROFILE
        return SolvationResult(
            energy_hartree=energy_value,
            forces_hartree_per_angstrom=forces,
            components_hartree={
                "polar": polar_value,
                "nonpolar": nonpolar_value,
            },
            provenance=provenance,
        )

    def _native_batch_results(self, part, need_forces, *, offset):
        out_e, out_p, out_np, out_f, out_failed, out_margins = part
        if need_forces and out_f is None:
            raise RuntimeError("OBC-II native batch omitted requested forces.")
        diagnostics_list = [
            self._check_native_domain(out_failed[i], out_margins[i], member=offset + i)
            for i in range(len(out_e))
        ]
        base_prov = self._execution_provenance(
            native=True,
            derivative_implementation=(
                "native-cpp-closed-form-force"
                if need_forces
                else "native-cpp-scalar"
            ),
        )
        if self._cuda is not None:
            base_prov["cuda_batch_width"] = len(out_e)
        results = []
        for i in range(len(out_e)):
            energy_value = float(out_e[i])
            polar_value = float(out_p[i])
            nonpolar_value = float(out_np[i])
            provenance = {
                **base_prov,
                "branch_diagnostics": diagnostics_list[i],
                "component_sum_roundoff_hartree": energy_value - (polar_value + nonpolar_value),
            }
            if need_forces:
                provenance["force_derivative"] = CLOSED_FORM_FORCE_PROFILE
            results.append(
                SolvationResult(
                    energy_hartree=energy_value,
                    forces_hartree_per_angstrom=None if out_f is None else out_f[i],
                    components_hartree={"polar": polar_value, "nonpolar": nonpolar_value},
                    provenance=provenance,
                )
            )
        return results

    def evaluate_batch(self, positions_angstrom, need_forces: bool = False):
        """Evaluate many geometries of this molecule in budgeted batched passes.

        Every member uses the same energy expression and closed-form forces as
        ``evaluate``; the pair graphs of a chunk share one set of kernels and
        one host transfer. A failed domain check names the first failing
        member and returns nothing for the batch.
        """
        positions = np.asarray(positions_angstrom, dtype=np.float64)
        count = self._charges.numel()
        if positions.ndim != 3 or positions.shape[0] == 0 or positions.shape[1:] != (count, 3):
            raise ValueError(
                f"Torch OBC-II batch positions must have shape (B, {count}, 3) with B > 0, "
                f"got {positions.shape}."
            )
        if not np.isfinite(positions).all():
            raise ValueError("Torch OBC-II positions must be finite.")
        order = 1 if need_forces else 0
        if self._use_native and self._cuda is not None:
            width = self._cuda.batch_width(need_forces)
            results = []
            for start in range(0, len(positions), width):
                chunk = positions[start : start + width]
                part = self._cuda.evaluate_batch(chunk, need_forces)
                # Validate this chunk before any later device work starts.
                results.extend(self._native_batch_results(part, need_forces, offset=start))
            return results
        if self._use_native and get_obc2_native_lib() is not None:
            # Every member is an independent native evaluation.  When the
            # OpenMP-resident members do not fit, run sub-batches of
            # NATIVE_SERIAL_BATCH members, which the kernel evaluates one at a
            # time (identical per-member results); one member must still fit.
            width = len(positions)
            try:
                self.resource_budget.admit_pair_graph(
                    count, derivative_order=order, label="OBC-II batch", native=True,
                    members=native_members_in_flight(width),
                )
            except RuntimeError:
                self.resource_budget.admit_pair_graph(
                    count, derivative_order=order, label="OBC-II batch", native=True
                )
                width = NATIVE_SERIAL_BATCH
            q, o, s, c_self, c_pair, use_ace, is_fp32, inner_margin = self._native_params()
            parts = [
                native_ef(
                    positions[start : start + width], q, o, s,
                    c_self=c_self, c_pair=c_pair, use_ace=use_ace,
                    need_forces=need_forces, is_fp32=is_fp32,
                    kink_margin=KINK_MARGIN_NM, inner_kink_margin=inner_margin,
                    kj_per_ha=KJ_PER_MOL_PER_HARTREE,
                )
                for start in range(0, len(positions), width)
            ]
            completed = [part for part in parts if part is not None]
            if len(completed) == len(parts):
                results = []
                offset = 0
                for part in completed:
                    results.extend(self._native_batch_results(part, need_forces, offset=offset))
                    offset += len(part[0])
                return results

        torch = _torch()
        members = self.resource_budget.pair_graph_members(count, derivative_order=order)
        results = []
        for start in range(0, len(positions), members):
            chunk = torch.tensor(
                positions[start : start + members], dtype=self.dtype, device=self.device
            )
            with torch.no_grad():
                polar, nonpolar, failed, margins, terms = self._forward(
                    chunk, derivative_order=order
                )
                diagnostics = self._read_batch_checks(failed, margins, offset=start)
                forces = (
                    (-self._closed_form_gradient(terms)).cpu().numpy()
                    if need_forces
                    else None
                )
                values = (
                    torch.stack(
                        (
                            (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE,
                            polar / KJ_PER_MOL_PER_HARTREE,
                            nonpolar / KJ_PER_MOL_PER_HARTREE,
                        )
                    )
                    .T.cpu()
                    .tolist()
                )
            for index, (energy_value, polar_value, nonpolar_value) in enumerate(values):
                provenance = {
                    **self._execution_provenance(
                        native=False,
                        derivative_implementation=(
                            "torch-closed-form-force" if need_forces else "torch-scalar"
                        ),
                    ),
                    "branch_diagnostics": diagnostics[index],
                    "component_sum_roundoff_hartree": energy_value
                    - (polar_value + nonpolar_value),
                }
                if need_forces:
                    provenance["force_derivative"] = CLOSED_FORM_FORCE_PROFILE
                results.append(
                    SolvationResult(
                        energy_hartree=energy_value,
                        forces_hartree_per_angstrom=(
                            None if forces is None else forces[index]
                        ),
                        components_hartree={
                            "polar": polar_value,
                            "nonpolar": nonpolar_value,
                        },
                        provenance=provenance,
                    )
                )
        return results

    def hessian(self, atoms) -> np.ndarray:
        """Return the analytic Cartesian Hessian in Hartree/A^2."""
        positions_np = self._positions_numpy(atoms)
        native = self._native_available
        self.resource_budget.admit_dense_hessian(
            len(atoms), label="OBC-II", reverse_sweeps=not native
        )
        if native:
            self.resource_budget.admit_pair_graph(
                len(atoms), derivative_order=2, label="OBC-II", native=True
            )
            if self._cuda is not None:
                out = self._cuda.hessian(positions_np)
            else:
                q, o, s, c_self, c_pair, use_ace, is_fp32, _ = self._native_params()
                out = native_hessian(
                    positions_np, q, o, s,
                    c_self=c_self, c_pair=c_pair, use_ace=use_ace,
                    is_fp32=is_fp32, kink_margin=KINK_MARGIN_NM,
                    kj_per_ha=KJ_PER_MOL_PER_HARTREE,
                )
            if out is not None:
                hessian, failed, margins = out
                diagnostics = self._check_native_domain(failed, margins)
                self.last_derivative_provenance = {
                    **self._execution_provenance(
                        native=True,
                        derivative_implementation="native-cpp-closed-form-hessian",
                    ),
                    "derivative": "hessian",
                    "branch_diagnostics": diagnostics,
                }
                return hessian

        torch = _torch()
        positions = torch.tensor(
            positions_np, dtype=self.dtype, device=self.device, requires_grad=True
        )
        polar, nonpolar, diagnostics = self._components_kj(
            positions, derivative_order=2
        )
        energy = (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE
        gradient = torch.autograd.grad(energy, positions, create_graph=True)[0].reshape(
            -1
        )
        size = gradient.numel()
        batch = self.resource_budget.hessian_row_batch(len(atoms))
        blocks = []
        for start in range(0, size, batch):
            rows = min(batch, size - start)
            basis = torch.zeros(
                (rows, size), dtype=gradient.dtype, device=gradient.device
            )
            basis[:, start : start + rows] = torch.eye(
                rows, dtype=gradient.dtype, device=gradient.device
            )
            blocks.append(
                torch.autograd.grad(
                    gradient,
                    positions,
                    grad_outputs=basis,
                    retain_graph=True,
                    is_grads_batched=True,
                )[0].reshape(rows, size)
            )
        hessian = torch.cat(blocks).detach().cpu().numpy()
        self.last_derivative_provenance = {
            **self._execution_provenance(
                native=False, derivative_implementation="torch-autograd-hessian"
            ),
            "derivative": "hessian",
            # Same positions and pair expressions as a separate diagnostic pass.
            "branch_diagnostics": diagnostics,
        }
        return hessian

    def hvp(self, atoms, direction) -> np.ndarray:
        """Apply the analytic Cartesian Hessian without materializing it."""
        return self.directional_derivatives(atoms, direction).hvp_hartree_per_angstrom2

    def directional_derivatives(self, atoms, direction) -> SolvationDirectionalResult:
        """Return solvent E/F/HVP from one scalar expression without materializing H."""
        size = 3 * self._charges.numel()
        values = np.asarray(direction, dtype=np.float64)
        if values.shape != (size,):
            raise ValueError(
                f"Torch OBC-II HVP direction shape must be ({size},), got {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError("Torch OBC-II HVP direction must be finite.")
        positions_np = self._positions_numpy(atoms)
        if self._native_available:
            self.resource_budget.admit_pair_graph(
                len(atoms), derivative_order=2, label="OBC-II", native=True
            )
            if self._cuda is not None:
                out = self._cuda.directional(positions_np, values)
            else:
                q, o, s, c_self, c_pair, use_ace, is_fp32, _ = self._native_params()
                out = native_directional(
                    positions_np, values, q, o, s,
                    c_self=c_self, c_pair=c_pair, use_ace=use_ace,
                    is_fp32=is_fp32, kink_margin=KINK_MARGIN_NM,
                    kj_per_ha=KJ_PER_MOL_PER_HARTREE,
                )
            if out is not None:
                energy_val, forces, hvp, failed, margins = out
                diagnostics = self._check_native_domain(failed, margins)
                provenance = {
                    **self._execution_provenance(
                        native=True,
                        derivative_implementation="native-cpp-closed-form-hvp",
                    ),
                    "derivative": "directional-hvp",
                    "branch_diagnostics": diagnostics,
                }
                self.last_derivative_provenance = provenance
                return SolvationDirectionalResult(
                    hvp_hartree_per_angstrom2=hvp,
                    forces_hartree_per_angstrom=forces,
                    energy_hartree=energy_val,
                    provenance=provenance,
                )

        torch = _torch()
        positions = torch.tensor(
            positions_np, dtype=self.dtype, device=self.device, requires_grad=True
        )
        polar, nonpolar, diagnostics = self._components_kj(
            positions, derivative_order=2
        )
        energy = (polar + nonpolar) / KJ_PER_MOL_PER_HARTREE
        gradient = torch.autograd.grad(energy, positions, create_graph=True)[0]
        vector = torch.as_tensor(
            values.reshape(positions.shape), dtype=self.dtype, device=self.device
        )
        product = torch.autograd.grad(
            gradient,
            positions,
            grad_outputs=vector,
        )[0]
        provenance = {
            **self._execution_provenance(
                native=False, derivative_implementation="torch-autograd-hvp"
            ),
            "derivative": "directional-hvp",
            # Same positions and pair expressions as a separate diagnostic pass.
            "branch_diagnostics": diagnostics,
        }
        self.last_derivative_provenance = provenance
        return SolvationDirectionalResult(
            hvp_hartree_per_angstrom2=(product.reshape(-1).detach().cpu().numpy()),
            forces_hartree_per_angstrom=(-gradient.detach().cpu().numpy()),
            energy_hartree=float(energy.detach().cpu()),
            provenance=provenance,
        )
