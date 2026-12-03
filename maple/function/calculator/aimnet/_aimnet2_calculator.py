from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

import numpy as np
import torch

from .. import _inputs, _torch
from ..calculator_base import CalcABC, atoms_has_pbc, register_calculator


AIMNET2_RAW_CHARGE_TOLERANCE_E = 1.0e-4
AIMNET2_PADDED_SENTINEL_TOLERANCE_E = 1.0e-6


@dataclass(frozen=True)
class AIMNet2ChargeState:
    """One audited AIMNet2 atom-centred point-charge prediction.

    AIMNet2 applies neural charge equilibration internally.  The checkpoint
    used by MAPLE emits float32 atomic charges, so a tiny uniform affine
    projection removes only floating-point residue from the declared molecular
    charge.  A material mismatch is rejected rather than silently normalized.
    """

    energy_ev: float
    raw_charges_e: np.ndarray
    charges_e: np.ndarray
    requested_total_charge_e: float
    raw_charge_residual_e: float
    charge_projection_per_atom_e: float
    model_name: str

    def __post_init__(self) -> None:
        raw = np.array(self.raw_charges_e, dtype=float, copy=True)
        charges = np.array(self.charges_e, dtype=float, copy=True)
        if (
            raw.ndim != 1
            or raw.size == 0
            or charges.shape != raw.shape
            or not np.all(np.isfinite(raw))
            or not np.all(np.isfinite(charges))
        ):
            raise ValueError(
                "AIMNet2 charge arrays must be finite non-empty vectors with "
                "matching shapes."
            )
        scalars = (
            self.energy_ev,
            self.requested_total_charge_e,
            self.raw_charge_residual_e,
            self.charge_projection_per_atom_e,
        )
        if not all(np.isfinite(value) for value in scalars):
            raise ValueError("AIMNet2 charge-state scalars must be finite.")
        if not self.model_name:
            raise ValueError("AIMNet2 charge state requires a model name.")

        expected_residual = (
            float(np.sum(raw)) - float(self.requested_total_charge_e)
        )
        if abs(expected_residual - self.raw_charge_residual_e) > 1.0e-12:
            raise ValueError(
                "AIMNet2 raw charge residual is inconsistent with the stored "
                "atomic charges."
            )
        expected = raw + float(self.charge_projection_per_atom_e)
        if not np.allclose(charges, expected, rtol=0.0, atol=2.0e-15):
            raise ValueError(
                "AIMNet2 projected charges do not match the declared affine "
                "charge correction."
            )
        if abs(float(np.sum(charges)) - self.requested_total_charge_e) > 1.0e-12:
            raise ValueError(
                "AIMNet2 projected charges do not conserve the requested "
                "molecular charge."
            )

        raw.setflags(write=False)
        charges.setflags(write=False)
        object.__setattr__(self, "raw_charges_e", raw)
        object.__setattr__(self, "charges_e", charges)

    @property
    def raw_charge_sum_e(self) -> float:
        return float(np.sum(self.raw_charges_e))

    @property
    def projected_charge_sum_e(self) -> float:
        return float(np.sum(self.charges_e))

    @property
    def provenance(self) -> dict[str, object]:
        return {
            "charge_model": self.model_name,
            "charge_output": "aimnet2-nqe-atom-centred-point-charges",
            "raw_charge_residual_e": self.raw_charge_residual_e,
            "raw_charge_tolerance_e": AIMNET2_RAW_CHARGE_TOLERANCE_E,
            "charge_projection_per_atom_e": (
                self.charge_projection_per_atom_e
            ),
            "charge_projection": "uniform-affine-float-residue-only",
            "requested_total_charge_e": self.requested_total_charge_e,
        }


@dataclass(frozen=True)
class AIMNet2ChargePositionResponse:
    """Coordinate derivatives for one AIMNet2 energy/charge evaluation.

    ``charge_position_vjp_ev_per_angstrom`` is the derivative of
    ``sum_i q_i * v_i`` for the supplied charge cotangent ``v``.  The tiny
    affine total-charge projection is kept inside the autograd graph so this
    response remains in the fixed-total-charge tangent space.
    """

    charge_state: AIMNet2ChargeState
    charge_cotangent_ev_per_e: np.ndarray
    intrinsic_energy_gradient_ev_per_angstrom: np.ndarray
    charge_position_vjp_ev_per_angstrom: np.ndarray

    def __post_init__(self) -> None:
        atom_count = self.charge_state.charges_e.size
        cotangent = np.asarray(
            self.charge_cotangent_ev_per_e,
            dtype=float,
        ).copy()
        intrinsic = np.asarray(
            self.intrinsic_energy_gradient_ev_per_angstrom,
            dtype=float,
        ).copy()
        charge_vjp = np.asarray(
            self.charge_position_vjp_ev_per_angstrom,
            dtype=float,
        ).copy()
        if cotangent.shape != (atom_count,) or not np.all(
            np.isfinite(cotangent)
        ):
            raise ValueError(
                "AIMNet2 charge cotangent must be finite with shape "
                f"{(atom_count,)}."
            )
        expected_gradient_shape = (atom_count, 3)
        for name, values in (
            ("intrinsic energy gradient", intrinsic),
            ("charge-position VJP", charge_vjp),
        ):
            if values.shape != expected_gradient_shape or not np.all(
                np.isfinite(values)
            ):
                raise ValueError(
                    f"AIMNet2 {name} must be finite with shape "
                    f"{expected_gradient_shape}."
                )
        cotangent.setflags(write=False)
        intrinsic.setflags(write=False)
        charge_vjp.setflags(write=False)
        object.__setattr__(
            self,
            "charge_cotangent_ev_per_e",
            cotangent,
        )
        object.__setattr__(
            self,
            "intrinsic_energy_gradient_ev_per_angstrom",
            intrinsic,
        )
        object.__setattr__(
            self,
            "charge_position_vjp_ev_per_angstrom",
            charge_vjp,
        )


@register_calculator
class AIMNet2Calculator(CalcABC):
    """ASE calculator for standalone AIMNet2 TorchScript models."""

    implemented_properties = ['energy', 'forces', 'free_energy', 'hessian', 'charges', 'dipole', 'stress', 'virial']
    MODEL_NAMES = (
        'aimnet2', 'aimnet2-nse', 'aimnet2-rxn', 'aimnet2-pd', 'aimnet2-b973c',
        'aimnet2-2025',
    )
    MODEL_ENERGY_UNIT = 'eV'
    SUPPORTED_HESSIAN_MODES = ('analytic', 'numerical')
    SUPPORTS_CHARGE_MULT = True
    SUPPORTS_PBC = True
    REQUIRES_LOCAL_MODEL_FILE = True
    OPTION_KEYS = ('lr', 'lr_cutoff', 'dtype')

    @classmethod
    def build_kwargs_from_options(cls, model, options, *, resolved_model_path=None):
        return {'dtype': options.get('dtype'),
                'lr': options.get('lr', 'auto'), 'lr_cutoff': float(options.get('lr_cutoff', 15.))}

    def __init__(self, device: torch.device | str,
                 model: str = 'aimnet2',
                 lr: str = 'auto',
                 lr_cutoff: float = 15.,
                 implicit: Literal['gbsa', 'none'] = 'none',
                 solvent: str = 'none',
                 dtype=None):
        super().__init__()
        path = Path(__file__).resolve().parents[1] / 'model' / (model + '.pt')
        _torch.load_model(self, path, device, dtype)
        self.hessian = 'analytic'
        self.model_name = model
        # The projected NQE charge-state API (charge_state and
        # charge_position_response) is validated for the closed-shell aimnet2
        # checkpoint only.  The ASE 'charges' property stays the raw native
        # output for every checkpoint.
        self._supports_atom_charges = self.model_name == 'aimnet2'
        self._last_charge_state: AIMNet2ChargeState | None = None
        self.lr, self.lr_cutoff = str(lr).lower(), float(lr_cutoff)
        _inputs.validate_lr(self.lr, self.lr_cutoff)
        self.cutoff = float(self.model.cutoff)
        self.implicit_solv_init(implicit=implicit, solvent=solvent)

    def _set_lrcoulomb_method(self, method: str, cutoff: float = 15.):
        """Select the LR method; cutoff controls DSF only, in Angstrom."""
        _inputs.validate_lr(method, cutoff)
        if method != 'auto':
            self.model.configure_lr(method, float(cutoff))
        self.lr, self.lr_cutoff = method, float(cutoff)
        self.reset()

    def set(self, **kwargs):
        changed = super().set(**kwargs)
        if hasattr(self, 'lr') and ('lr' in kwargs or 'lr_cutoff' in kwargs):
            self._set_lrcoulomb_method(str(kwargs.get('lr', self.lr)).lower(),
                                      float(kwargs.get('lr_cutoff', self.lr_cutoff)))
        return changed

    def _build_data(self, coord: Optional[torch.Tensor], atoms) -> Dict[str, torch.Tensor]:
        """Prepare native dense or periodic-neighbor inputs for the supplied atoms."""
        members = [atoms] if hasattr(atoms, 'positions') else list(atoms)
        model = self.model
        has_coulomb = bool(getattr(model.long_range, 'has_coulomb', True))
        has_d3 = bool(getattr(model.long_range, 'has_d3', False))
        data = _inputs.prepare_aimnet(members, device=self.device, dtype=self.dtype,
                             supported_species=model.supported_species.tolist(),
                             charge_channels=int(model.channels), supports_charged=bool(model.supports_charged),
                             lr=self.lr if has_coulomb else 'auto', lr_cutoff=self.lr_cutoff,
                             cutoff=self.cutoff,
                             d3_cutoff=float(model.long_range.d3_cutoff) if has_d3 else None)
        if coord is not None:
            if data['coord'].ndim == 3:
                data['coord'] = coord.unsqueeze(0) if coord.ndim == 2 else coord
            else:
                data['coord'] = torch.cat((coord, coord.new_zeros((1, 3))))
        return data

    def _forward(self, data):
        method = self.lr
        if not bool(getattr(self.model.long_range, 'has_coulomb', True)):
            method = 'simple'
        elif method == 'auto':
            method = 'dsf' if 'cell' in data else 'simple'
        self.model.configure_lr(method, self.lr_cutoff)
        return self.model(data)

    def _forward_output(
        self,
        data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Return one raw checkpoint output without changing its tensors."""

        with torch.jit.optimized_execution(False):
            return self._forward(data)

    @staticmethod
    def _energy_from_output(
        output: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        energy = output.get('energy')
        if energy is None or not torch.isfinite(energy).all():
            raise RuntimeError(
                "AIMNet2 did not return a finite energy tensor."
            )
        return energy.sum()

    def _forward_energy(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return complete model energy in eV with the current LR configuration."""
        return self._energy_from_output(self._forward_output(data))

    def _calculate(self, atoms_list, properties, vector=None):
        data = self._build_data(None, atoms_list)
        # Keep the validated executor for forward and all derivative orders.
        with torch.set_grad_enabled(_torch.derivative_order(properties) > 0), torch.jit.optimized_execution(False):
            positions, live, cells, strain, volume = _torch.prepare_derivatives(
                data['coord'], atoms_list, properties)
            data['coord'] = live
            if cells is not None:
                data['cell'] = cells[0]
            output = self._forward(data)
            return _torch.tensor_properties(output['energy'], positions, atoms_list, properties,
                                            outputs=output, source_unit=self.MODEL_ENERGY_UNIT,
                                            strain=strain, volume=volume,
                                            single=vector is not None, vector=vector,
                                            dipole_from_charges=True)

    def _batch_key(self, atoms):
        return (bool(atoms.pbc.any()),)

    def _calculate_batch(self, atoms_list, properties, vector=None):
        if not self.model.supports_native_batch:
            return NotImplemented
        if (any(atoms.pbc.any() for atoms in atoms_list)
                and not self.model.supports_native_pbc_batch):
            return NotImplemented
        return self._calculate(atoms_list, properties, vector=vector)

    @staticmethod
    def _single_system_charges(charges: torch.Tensor) -> torch.Tensor:
        """View one molecule's checkpoint charges as a vector, graph intact.

        Nonperiodic inputs are one dense ``[1, N]`` system (``_build_data``);
        the flat layout is ``[N]`` plus at most one padded sentinel.  A
        trailing singleton channel is accepted as in ``_torch._native_atomic``.
        """
        if charges.ndim >= 2 and charges.shape[-1] == 1:
            charges = charges.squeeze(-1)
        if charges.ndim == 2 and charges.shape[0] == 1:
            charges = charges[0]
        return charges

    def _charge_state_from_output(
        self,
        output: Dict[str, torch.Tensor],
        *,
        atom_count: int,
        requested_total_charge_e: float,
    ) -> AIMNet2ChargeState:
        if atom_count <= 0:
            raise ValueError(
                "AIMNet2 charge prediction requires at least one atom."
            )
        native_charges = output.get('charges')
        if native_charges is None:
            raise RuntimeError(
                "This AIMNet2 checkpoint does not expose atom-centred charges."
            )
        raw_tensor = self._single_system_charges(native_charges)
        if raw_tensor.ndim != 1 or raw_tensor.numel() not in {
            atom_count,
            atom_count + 1,
        }:
            raise RuntimeError(
                "AIMNet2 charges must be a one-dimensional tensor containing "
                f"{atom_count} atoms and at most one padded sentinel; received "
                f"shape {tuple(native_charges.shape)}."
            )
        raw_with_padding = (
            raw_tensor.detach().to(device='cpu', dtype=torch.float64).numpy()
        )
        if not np.all(np.isfinite(raw_with_padding)):
            raise RuntimeError("AIMNet2 returned non-finite atomic charges.")
        if raw_with_padding.size == atom_count + 1:
            sentinel = float(raw_with_padding[-1])
            if abs(sentinel) > AIMNET2_PADDED_SENTINEL_TOLERANCE_E:
                raise RuntimeError(
                    "AIMNet2 returned a nonzero padded sentinel charge "
                    f"({sentinel:.6e} e)."
                )
            raw_charges = raw_with_padding[:-1].copy()
        else:
            raw_charges = raw_with_padding.copy()

        requested = float(requested_total_charge_e)
        if not np.isfinite(requested):
            raise ValueError("The requested molecular charge must be finite.")
        residual = float(np.sum(raw_charges)) - requested
        if abs(residual) > AIMNET2_RAW_CHARGE_TOLERANCE_E:
            raise RuntimeError(
                "AIMNet2 atom-centred charges violate the requested "
                "total-charge constraint "
                f"(sum={float(np.sum(raw_charges)):.9f} e, "
                f"target={requested:.9f} e, residual={residual:.3e} e)."
            )
        correction = -residual / atom_count
        charges = raw_charges + correction

        return AIMNet2ChargeState(
            energy_ev=float(self._energy_from_output(output).detach().cpu()),
            raw_charges_e=raw_charges,
            charges_e=charges,
            requested_total_charge_e=requested,
            raw_charge_residual_e=residual,
            charge_projection_per_atom_e=correction,
            model_name=self.model_name,
        )

    def _validate_charge_output_domain(self, atoms) -> None:
        if atoms_has_pbc(atoms):
            # AIMNet2 energies support PBC; the charge baseline is audited for
            # isolated molecules only.
            raise NotImplementedError(
                "The AIMNet2 point-charge-l0 baseline is restricted to "
                "nonperiodic molecules; periodic charge outputs have not been "
                "validated as a continuum source."
            )
        if not self._supports_atom_charges:
            raise NotImplementedError(
                "MAPLE has not validated the AIMNet2-NSE two-channel charge "
                "representation as a scalar continuum source; use the "
                "closed-shell aimnet2 checkpoint."
            )
        multiplicity = float(atoms.info.get('mult', 1.0))
        if multiplicity != 1.0:
            raise NotImplementedError(
                "The AIMNet2 point-charge-l0 baseline is restricted to "
                "closed-shell multiplicity 1; open-shell charge channels "
                "require a separately validated AIMNet2-NSE adapter."
            )

    def charge_state(self, atoms) -> AIMNet2ChargeState:
        """Evaluate gas-phase AIMNet2 energy and NQE point charges once.

        The state keeps the model-native eV energy as a diagnostic; charges
        are in e.  ASE results from calculate() are Hartree-based.
        """

        self._validate_charge_output_domain(atoms)
        data = self._build_data(None, atoms)
        with torch.no_grad():
            output = self._forward_output(data)
        state = self._charge_state_from_output(
            output,
            atom_count=len(atoms),
            requested_total_charge_e=self._total_charge_from_atoms(atoms),
        )
        self._last_charge_state = state
        return state

    def charge_position_response(
        self,
        atoms,
        charge_cotangent_ev_per_e: np.ndarray,
    ) -> AIMNet2ChargePositionResponse:
        """Differentiate AIMNet2 energy and NQE charges with respect to geometry.

        This is a fixed-geometry response primitive, not an implicit-solvent
        model by itself.  A continuum caller supplies the reaction potential
        as the charge cotangent and remains responsible for the continuum's
        explicit cavity/source coordinate derivative.
        """

        self._validate_charge_output_domain(atoms)
        atom_count = len(atoms)
        cotangent = np.array(
            charge_cotangent_ev_per_e,
            dtype=float,
            copy=True,
        )
        if cotangent.shape != (atom_count,) or not np.all(
            np.isfinite(cotangent)
        ):
            raise ValueError(
                "AIMNet2 charge cotangent must be finite with shape "
                f"{(atom_count,)}."
            )

        # Differentiate the unpadded [N, 3] leaf so dense and flat inputs both
        # give per-atom gradients.
        coord = torch.tensor(
            atoms.get_positions(),
            dtype=self.dtype,
            device=self.device,
            requires_grad=True,
        )
        data = self._build_data(coord, atoms)
        output = self._forward_output(data)
        charge_state = self._charge_state_from_output(
            output,
            atom_count=atom_count,
            requested_total_charge_e=self._total_charge_from_atoms(atoms),
        )
        raw_tensor = output.get("charges")
        if raw_tensor is None or not raw_tensor.requires_grad:
            raise RuntimeError(
                "AIMNet2 charge-position response requires differentiable "
                "checkpoint charge outputs."
            )
        raw_atomic = self._single_system_charges(raw_tensor)[:atom_count]
        target_charge = torch.as_tensor(
            charge_state.requested_total_charge_e,
            dtype=raw_atomic.dtype,
            device=raw_atomic.device,
        )
        differentiable_charges = raw_atomic + (
            target_charge - raw_atomic.sum()
        ) / atom_count

        energy_ev = self._energy_from_output(output)
        if not energy_ev.requires_grad:
            raise RuntimeError(
                "AIMNet2 charge-position response requires a differentiable "
                "checkpoint energy output."
            )
        intrinsic_gradient = torch.autograd.grad(
            energy_ev,
            coord,
            retain_graph=True,
        )[0]
        cotangent_tensor = torch.as_tensor(
            cotangent,
            dtype=differentiable_charges.dtype,
            device=differentiable_charges.device,
        )
        charge_pairing_ev = torch.sum(
            differentiable_charges * cotangent_tensor
        )
        charge_position_vjp = torch.autograd.grad(
            charge_pairing_ev,
            coord,
        )[0]

        response = AIMNet2ChargePositionResponse(
            charge_state=charge_state,
            charge_cotangent_ev_per_e=cotangent,
            intrinsic_energy_gradient_ev_per_angstrom=(
                intrinsic_gradient.detach().cpu().numpy()
            ),
            charge_position_vjp_ev_per_angstrom=(
                charge_position_vjp.detach().cpu().numpy()
            ),
        )
        self._last_charge_state = charge_state
        return response

    @property
    def last_charge_state(self) -> AIMNet2ChargeState | None:
        return self._last_charge_state

    def _analytic_hessian(self, atoms) -> np.ndarray:
        return self._calculate([atoms], ['hessian'])['hessian'][0]

    def get_hvp(self, atoms, n):
        self._reject_unsupported_pbc(atoms)
        if getattr(self, 'solvent_correction', None) is not None:
            return super().get_hvp(atoms, n)
        return self._calculate([atoms], ['hvp'], vector=n)['hvp']
