# Pure MACE-POLAR Torch v5: fast execution and smooth SMD-CDS

V5 is an experimental execution profile on branch `pure-mace-fast`. It keeps
the V4 physics except for the CDS surface definition. It also changes how the
continuum and the Hessian gate are executed. It has no scientific or release
admission.

## Scalar

```text
E(R) = E_vac^MACE-POLAR(R) + G_ddPCM[R, c0(R)] + G_SMD-CDS^smooth(R)

G_SMD-CDS^smooth = 0.001 kcal/mol * sum_k A_k(R) (sigma_k(R) + sigma^[M])
A_k = R_k^2 * sum_p w_p * prod_{j != k} h((|r_k + R_k u_p - r_j| - R_j)/w + 1/2)
```

- `{u_p, w_p}` is the Lebedev 2702 rule (weights sum to `4*pi`).
- `h` is the C2 quintic step `t^3 (6t^2 - 15t + 10)`, clamped to `[0, 1]`.
- `w = 0.3 Angstrom`. `R_k` is the Bondi/Mantina radius plus the 0.4 Angstrom
  SMD probe, unchanged from V4.
- The tensions `sigma_k`, `sigma^[M]`, the solvent descriptors and the legacy
  coordinate scaling are the published SMD values used by V4 (PySCF 2.13.1
  `mnsol.F` translation). No parameter is refitted.

V4 uses the analytic DAREAL area instead of `A_k`. For `w -> 0` and an exact
angular rule, `A_k` converges to that area. V5 is therefore a distinct scalar
identity (`...-torch-{cpu,cuda}-v5`), not a relabelled V4.

Everything else is unchanged from V4: the official MACE-POLAR-1-M FP32 adapter
and checkpoint, the zero-field frozen source, the ddPCM equations, dielectric,
SMD Coulomb radii, `lmax=5`, Lebedev 194, `eta=0.1`, residual tolerances and
the FP32 workflow policy (same task matrix as V4). Since 2026-12-02 V5 also
differs from V4 in its resource and guard policies, not in its equations: no
fixed dense-memory cap and no upper molecular-mass bound (see "Large
molecules"), and two FP32 topology guards that record instead of reject (see
"Topology guards").

### Choice of grid and width

A fixed laboratory-frame grid makes the area only approximately rotation
invariant. Its ripple is small in the energy but large in second derivatives
when `w` is not resolved by the grid. Paracetamol, CDS only, FP64:

| Grid / `w` | Hessian rotation-covariance error | Energy offset from DAREAL | Energy spread over rotations |
| --- | ---: | ---: | ---: |
| 1202 / 0.2 A | 0.139 eV/A^2 | -0.010 kcal/mol | 0.015 kcal/mol |
| 1202 / 0.3 A | 0.072 | -0.023 | 0.0025 |
| 2702 / 0.3 A | 0.013 | -0.024 | 0.00006 |
| 5810 / 0.3 A | 0.0095 | -0.024 | 0.00005 |

The first candidate (1202 / 0.2) moved two soft paracetamol modes by 18-23
cm^-1 relative to DAREAL. With 2702 / 0.3 every internal mode of the same
structure agrees with V4 within 0.6 cm^-1. On GPU, 2702 / 0.3 costs at most
6% more HVP time and 4-5% more HVP memory than 1202 / 0.2; E+F time is within
noise. 5810 points cost 5-20% more HVP time and up to 600 MiB more memory for
little further gain.

## Execution changes

These change cost, memory and float32 rounding, not equations or parameters.

| Change | Where | Effect |
| --- | --- | --- |
| Batched pair assembly on every device (was CUDA-only), vectorized right-hand side, cached grid constants | `TorchDDPCM(operator_assembly="batched-fp32")` | CPU assembly 5-8x faster |
| Guarded stability estimate instead of two full SVDs | `TorchDDPCM(stability_check="guarded-lu-power-estimate")` | removes the largest ddPCM forward cost |
| Checkpointed pair chunks (recompute in the reverse pass) | `TorchDDPCM(memory_policy="recompute-pair-chunks")` | first-order memory 3.8x lower at 68 atoms |
| Vectorized SMD tensions and smooth area | `TorchSmoothSMDCDS` | no Python topology walk, no host round trips |
| Source-file digests cached per stat signature; distribution versions cached | `file_sha256_stat_cached`, all profiles | removes per-evaluation file I/O |
| Hessian rows in batches (`is_grads_batched`), batch sized from free CUDA memory, halved on out-of-memory | `MACEPolarTorchPES._hessian_rows` (V5, CUDA) | Hessian 1.7-2.3x faster at 20-33 atoms; no gain from 49 atoms (batch 1) |
| Device-bound dense limit instead of fixed caps | `_resource_preflight`, `_V5_MAX_DENSE_BYTES` | E+F of about 200 atoms on an 8 GB GPU |
| FP32 f=1 branch ambiguity and MACE cutoff guard recorded, not rejected | `TorchDDPCM(topology_ambiguity="warn")`, `MACEPolarTorchGraphAdapter(cutoff_guard="warn")` | removes 1-26% random rejections per evaluation |

The defaults of `TorchDDPCM` are the historical policies, so V4 and V3 execute
exactly as before. Non-default policies enter the continuum numerical policy and
configuration hash, and only float32 accepts them.

### Stability estimate

For the detached matrix `A`, 12 power iterations on `A^T A` give a lower bound of
`sigma_max^2`. With one LU factorization of `A` and `B = A^-1`, 12 power
iterations on `B B^T` (two triangular-solve pairs each) give a lower bound of
`sigma_min^-2`. The estimated reciprocal condition can therefore only be
optimistic. It is accepted only if it clears both unchanged thresholds
(`rcond > sqrt(eps)`, `sigma_min > n eps sigma_max`) by a factor of 2. A
singular factorization, a non-finite estimate, or anything inside the guard
band is decided by the exact `svdvals` path. The direct solves and their
residual checks are unchanged. The diagnostics report which method decided each
matrix (`assessment`).

On real molecules the matrices are far from the thresholds: `rcond(L)` is
0.021-0.032 and `rcond(R_epsilon)` 0.094-0.240 against the 3.45e-4 threshold.
The estimate is 1-4% optimistic there.

Revision v2 (2026-12-02). The first version used an explicit inverse and a guard
factor of 10. The rank threshold `n eps` grows with the dimension `n = 36 N`,
so with factor 10 `R_epsilon` (condition number about 110) entered the guard
band from about 230 atoms on, and every evaluation then ran the exact SVD
(about 60 s). Against FP64 SVD of the same V5 matrices ((Ala)n peptides, 83-203
atoms, `n` = 2988-7308) the estimates were within 3.2% for `sigma_max` and 0.4%
for `sigma_min`, so V5 now uses factor 2. LU solves replace the inverse: the
estimate is 2.0-2.2x faster and uses 3x less transient memory at `n` = 5868-7308.

### Memory envelope

Measured CUDA-FP32 peaks of the ddPCM alone (lmax 5, Lebedev 194):

| Atoms | E+F retain | E+F recompute | HVP retain | HVP recompute |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 113 MiB | 129 MiB | 260 MiB | 269 MiB |
| 33 | 308 | 218 | 679 | 698 |
| 49 | 684 | 266 | 1488 | 1459 |
| 63 | 1135 | 321 | 2488 | 2371 |
| 68 | 1323 | 346 | 2881 | 2759 |

The recompute envelope is 2.1-2.2x above the measured first-order peak and
1.23-1.35x above the measured second-order peak.

### Large molecules

V4 keeps the fixed 1 GB first-order and 4 GB second-order caps (48 atoms) and
the 500 Da upper mass bound. V5 has neither (2026-12-02):

- No upper molecular-mass bound. The 16 Da lower bound, the element, charge and
  connectivity checks are unchanged.
- No fixed dense cap. Before each evaluation V5 compares the continuum envelope
  of the derivative order, plus a reserve, with the memory available at that
  moment (free CUDA memory plus PyTorch's reusable cache, or host
  `MemAvailable`). The reserve is 512 MiB (CUDA) or 2 GiB (CPU) plus 4 MiB per
  atom for energy/forces or 20 MiB per atom for HVP/Hessian. The per-atom term
  covers MACE-POLAR, which the continuum envelope does not model.
- A molecule that does not fit raises `MemoryError` before any graph is built
  (403 atoms on the 8 GB GPU: 15.9 GB required, 6.8 GB available, 13 ms).

Measured whole-PES peaks, RTX 4060 Laptop (8 GB, shared), CUDA FP32, water,
(Ala)n peptides; the continuum cap and the two topology guards were lifted in
the probe process only:

| Atoms | E+F time | E+F peak, whole PES | ddPCM alone | ddPCM envelope |
| ---: | ---: | ---: | ---: | ---: |
| 83 | 0.8 s | 1.29 GiB | 0.45 GiB | 0.95 GiB |
| 123 | 1.5 s | 2.30 GiB | 0.98 GiB | 1.65 GiB |
| 163 | 3.1 s | 2.78 GiB | 1.71 GiB | 2.64 GiB |
| 203 | 5.4 s | 4.55 GiB | 2.66 GiB | 3.89 GiB |
| 243 | 63 s | 6.05 GiB | 4.10 GiB | 5.43 GiB |

At 203 atoms the E+F time splits into MACE-POLAR 0.8 s, ddPCM assembly 1.7 s,
stability estimate 1.4 s (before the v2 estimate) and solves plus reverse pass
about 1.5 s. The 243-atom time includes the former exact-SVD fallback and
Windows/WSL spilling past the free GPU memory; the current preflight rejects
that case on this GPU. An HVP peaks at 4.35 GiB for 63 atoms and 6.70 GiB for
83 atoms (whole PES).

| Largest molecule on this 8 GB GPU (6.4-7.1 GB free) | V4 | V5 |
| --- | ---: | ---: |
| Energy and forces (SP, OPT, MD) | 48 atoms | about 200-230 atoms |
| HVP and Hessian (FREQ, TS) | 48 atoms | about 70 atoms |

The second-order limit comes from the dense formulation: the retained pair
harmonic intermediates grow as `N^2 * 194 * 36`, about 33 GB for 200 atoms.
An analytic Hessian of molecules that large needs a matrix-free (iterative,
adjoint) ddPCM, which is not implemented. Beyond the analytic limit V5 forms
the Hessian from force differences (next section).

### Hessian when the analytic Hessian does not fit

V5 (only) catches the `MemoryError` of the second-order preflight, or a CUDA
out-of-memory error during the analytic Hessian, releases the failed graph and
builds the Hessian from central differences of analytic forces:

```text
H[:, j] = -(F(x + h e_j) - F(x - h e_j)) / (2h),   h = 0.005 A,   j = 1..3N
```

The 6N displaced force evaluations run as native batches (next section) whose
width halves on a memory error, so only first-order memory is needed. Energy
and forces in the record are the analytic values at `x`. The record states
`derivative_method = central-difference-of-autograd-forces` with its own
derivative-policy digest; the diagnostics give the reason, step, stencil, batch
width and the raw antisymmetry. FREQ, TS (P-RFO) and IRC accept it; the
summaries say that the Hessian is numerical. An HVP (dimer) that does not fit
is formed the same way, `Hv = -|v| (F(x + h u) - F(x - h u)) / 2h` with
`u = v/|v|` (three force evaluations); its record binds a policy that fixes
`h = 0.005 A`. V4/V3 still fail closed.

The step was chosen against the FP64 analytic Hessians of the audit below
(V5 FP32 forces, CUDA; maximum / mean frequency error, cm^-1):

| Molecule | h = 0.0025 A | 0.005 A | 0.01 A | 4-point, 0.02 A | analytic FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ethanol (9) | 5.5 / 1.9 | 5.7 / 1.7 | 12.7 / 2.9 | 25.7 / 4.1 | 0.03 / 0.01 |
| paracetamol (20) | 13.3 / 1.8 | 3.6 / 0.7 | 5.0 / 0.7 | 5.2 / 0.8 | 0.04 / 0.01 |
| ibuprofen (33) | - | 6.4 / 0.9 | 8.7 / 0.9 | 5.8 / 0.9 | 0.03 / 0.01 |

FP32 force noise (about 1e-3 eV/A) limits any difference stencil: the
numerical Hessian is about 100 times less accurate than the analytic one, and
a four-point stencil does not help at twice the cost. The error of a mode grows
as it softens (`d nu ~ d lambda / 2 nu`): on the flat, V5-optimized planar
paracetamol (FREQ job, analytic forced to fail) the two softest modes moved
from -28.8/31.0 to -46.5/17.4 cm^-1; the mean over the listed modes was
4.6 cm^-1. The analytic Hessian
therefore stays the default; the numerical one only replaces a failure.

The ddPCM overlap normalizer `chi/max(1, f)` is the scalar's only non-C2
element: forces jump where `f` crosses 1 on a multi-interior node. The record
lists every column whose `+h` or `-h` geometry lies on the other side of such a
switch than `x` (`normalizer_kink_columns`), the summary prints their count,
and a `RuntimeWarning` reports the fallback. On real molecules most columns
cross some switch at `h = 0.005 A`, but the jumps there are tiny (at most
1.5e-4 eV/A in the FP64 replays of "Topology guards"); the flagged columns
are as accurate as the others:

| Molecule | Flagged columns | Median / max error, flagged | Median / max error, others (eV/A^2) |
| --- | ---: | ---: | ---: |
| ethanol | 8 of 27 | 0.036 / 0.055 | 0.040 / 0.48 |
| paracetamol | 40 of 60 | 0.077 / 0.24 | 0.091 / 0.25 |
| ibuprofen | 64 of 99 | 0.083 / 0.24 | 0.074 / 0.22 |

A model with large switch jumps (the smooth stand-in of the unit tests) can
show errors several times larger than the Hessian itself in flagged columns;
the list identifies them. Displacements ignore ASE constraints, as the
analytic path does (constrained Hessians are rejected by the calculator).

| Case (RTX 4060 Laptop) | Hessian | Time | Peak |
| --- | --- | ---: | ---: |
| paracetamol (20), analytic | analytic | 7.8 s | - |
| paracetamol (20), analytic forced to fail | numerical, batch 16 | 9.8 s | 3.0 GiB |
| (Ala)8 (83), preflight needs 8.1 GB, 7.2 GB free | numerical, batch 4 | 406 s | 5.1 GiB |

CLI jobs with the analytic Hessian and HVP forced to fail (in-process
monkeypatch, NH3 and paracetamol, CUDA):

| Job | Outcome |
| --- | --- |
| FREQ, paracetamol | completes; summary states the numerical method |
| TS, P-RFO (recalc=1) | converges; FREQ at the TS: one imaginary mode, -828.3 cm^-1 (analytic: -826.9) |
| TS, Dimer (force-difference HVP) | converges in 7 steps; computed index-one stationary point |
| IRC, GS | forward reaches the minimum; backward stops at the micro-cycle limit 0.12 kcal/mol above it, as it does with the analytic Hessian from the same TS |

## Native batching

`enhance` evaluates several structures through `calculate_batch`, which calls a
calculator's `_calculate_batch` if it has one. V5 now has one: B geometries of
the same molecule are evaluated in one Torch graph.

- MACE-POLAR: the B member graphs (each with its own charge and spin) are
  built by the same upstream calls as a single graph and collated into one
  batch of disjoint graphs (molecular real-space long-range profile only).
- ddPCM: the member axis is folded into the target-atom axis of the bounded
  pair chunks (`L`, `D` become `B x 36N x 36N`), followed by batched direct
  solves. Topology, stability (one batched guarded LU estimate) and residual
  gates are checked for each member, as before.
- CDS: the smooth surface uses the union of the members' neighbour tables. A
  pair beyond the cutoff contributes the exact factor 1 with zero derivative,
  so each member's energy is unchanged.
- One reverse pass of `sum_b E_b` gives every member's forces; no member
  depends on another member's coordinates.

The memory preflight scales the per-member envelope by B. A batch that does not
fit raises `MemoryError` and `calculate_batch` halves it. A batch rejected by a
physical or numerical gate is re-evaluated member by member, so each failure
is reported for its own structure. Unbatched V3/V4/V5 evaluations are bitwise
unchanged (checked against the previous commit on CPU, energy, gradient, HVP
and diagnostics).

Batched records equal single evaluations to FP32 rounding: paracetamol energy
within 1e-3 eV (one FP32 ulp of the 14 keV vacuum energy), forces within
1.4e-3 eV/A. Two identical single MACE-POLAR evaluations on the GPU already
differ by up to 9e-5 relative.

| Paracetamol, CUDA, B structures | Batch | Sequential | Speed-up | Peak |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.44 s | 0.90 s | 2.1x | 0.9 GiB |
| 8 | 0.75 s | 1.91 s | 2.5x | 1.6 GiB |
| 16 | 1.31 s | 4.13 s | 3.2x | 3.0 GiB |

CLI jobs (CUDA, model loading excluded; HEAD = the previous commit):

| Job | This branch | HEAD |
| --- | ---: | ---: |
| SP trajectory, 32 paracetamol frames, verbose | 3.3 s | 7.8 s |
| NEB, NH3 inversion | 15.4 s | 62.1 s |
| String, NH3 inversion (wall, incl. loading) | 526 s | 830 s |

The frame energies agree within 1e-3 eV. Both NEB bands converge, to
different bands: plain NEB (no climbing image) follows the FP32 rounding of
nearly degenerate initial images. The String job stops at its iteration limit
on both branches with the same final path forces (a property of this String
setup, not of batching).

Workflows that use it: SP trajectories (frames sharing one V5 calculator),
NEB/CI-NEB, String and AutoNEB images (`energy_forces_images`), the numerical
Hessian above, and L-BFGS member batches (below). The steps of one OPT, IRC,
MD or P-RFO trajectory are sequential by nature and gain nothing. For about 80
atoms and more the GPU is already saturated by one structure, and batching
gains little.

### Member batches: several geometries in one OPT/FREQ job

V5 OPT and FREQ jobs accept several geometries of one molecule (for example a
conformer set): same ordered symbols, masses, charge, multiplicity and PES
configuration (`route2_member_batch_allowed`). Every member is an independent
single-structure task with the unchanged single-structure task row. V4 and the
other tasks (TS, IRC, MD, SCAN) still accept one structure.

| Job | Execution |
| --- | --- |
| OPT `method=lbfgs` | `BatchLBFGS`: all members step together, one native batch evaluation per iteration; converged members leave the batch |
| OPT `sd`, `cg`, `sdcg`, `rfo` | the single-structure job, member by member |
| FREQ `mw`, `cartesian-curvature`, `both` | the single-structure job, member by member (each Hessian keeps its row batching or force-difference fallback) |

Outcome records:

- Member `i` writes `<output>_000i.out` and its own record
  `<output>_000i_status.json`. The record is identical to the one the same
  single-structure job writes (schema, `task_success`, termination class and
  reason, iterations, metrics, final geometry, profile/scalar/device).
- `<output>_status.json` aggregates the job: `task_success` only if every
  member succeeded, `termination_reason` `all_members_succeeded` or
  `member_failures`, `final_metrics.failed_members` (1-based), one summary per
  member with the path of its record, and the members' final geometries in
  order. `member_batch` is `true`.
- If any member fails, the job raises after all records are written, as a
  failed single-structure job does, and the message lists the failed members.

Failure isolation: a member whose evaluation fails does not stop the others.
In `BatchLBFGS` (opt-in `isolate_failures`, used only here) a batch error other
than out-of-memory re-evaluates the members one by one; the failing member
returns to its last evaluated geometry, records `optimizer_execution_failed`
with its last metrics, and leaves the batch at once (no further log lines or
convergence rows). Two cases still abort the job, because they are not
member-specific: out-of-memory at batch size 1, and a first evaluation in
which every member fails with the batch's own error type (a setup error). For FREQ and the member-by-member
OPT methods each member runs in its own try block and records the failure a
single job records.

A batched L-BFGS member follows its single-structure trajectory up to FP32
rounding of the batched kernels. CPU test (test model, acetamide): same
iteration count (24), final energies within 5e-7 Hartree, geometries within
6e-4 A.

GPU check (RTX 4060, real MACE-POLAR-1-M, paracetamol, start geometries =
optimized geometry + 0.08 A Gaussian noise, model loading excluded; probe
`member_batch_gpu.py`):

| Job | Member batch | One job per member | Speed-up |
| --- | ---: | ---: | ---: |
| OPT L-BFGS, 8 members | 14.7 s (peak 1.65 GiB) | 41.3 s | 2.8x |
| FREQ mw, 4 members | 31.8 s | 32.2 s | 1.0x |

All members succeeded in both modes. OPT: iteration counts equal for 7 of 8
members (16 vs 15 for one), final energies within 3.6e-5 Hartree (one FP32
ulp of the total energy), geometries within 1.9e-3 A. FREQ: eigenvalues
identical to the single jobs. FREQ members run one after another, so the
member batch only saves the job overhead; a speed-up would need Hessians of
several members in one graph (not done). Batched L-BFGS members write
`<output>_000i_opt.xyz` but no `_opt_traj` trajectory, as the mainline
`BatchLBFGS` does.

The batch path also fixed a mainline bug: member-by-member batch OPT
(`sd`, `cg`, `sdcg`, `rfo`) crashed for every calculator because each member's
job restarted the still-running `Optimization` timer.

## Topology guards

Two FP32 guards rejected an evaluation at random, more often for larger
molecules (0.02 A random displacements of RDKit/MMFF conformers):

| Molecule | Atoms | ddPCM f=1 ambiguity | MACE cutoff guard |
| --- | ---: | ---: | ---: |
| ethanol | 9 | 1.0% | 0% |
| paracetamol | 20 | 2.0% | 0.2% |
| ibuprofen | 33 | 5.5% | 0.1% |
| imatinib | 68 | 11% | 1.7% |
| (Ala)8 | 83 | 8% | 6.7% |
| (Ala)16 | 163 | 20% | 7.5% |

A multi-step OPT, MD or TS run therefore almost always stopped. Three of four
(Ala)16 conformers were rejected at their starting geometry.

- ddPCM f=1 branch ambiguity (`topology_branch_margin`): a node with several
  interior switch contributions and `|f-1| <= 100 eps`. FP64 replays of 16 such
  nodes (paracetamol, ibuprofen, (Ala)8), moved to `f = 1 -/+ 1e-7`, found
  only near-plateau tails (one chi within 1e-3 of 1, the other at most 1e-3).
  The ddPCM force jump across `f = 1` was 4e-6 eV/A (median), 1.5e-4 eV/A
  (max). The HVP jump along a random unit direction was 5e-6 to 6e-4 eV/A^2.
  Both maxima include the smooth change across the bracketing step (up to
  1e-3 A). FP32 noise of this model is about 1e-3 eV/A and 2e-3 eV/A^2.
- MACE neighbour cutoff (`|r_ij - 6 A| <= 7.2e-5 A`): MACE-POLAR-1-M uses
  `PolynomialCutoff(p=5, r_max=6 A)`; its envelope and first two derivatives
  vanish at `r_max`, so a pair inside the band contributes about 6e-14 of its
  envelope on either side of the mask.

User decision of 2026-12-02: V5 records both cases instead of rejecting them.
The ddPCM code stays in `fp32_partition.hard_failures`, the execution receipt
reports `topology_ambiguity = warn`, and the MACE diagnostics report
`cutoff_guard_pair_count` and `locally_fixed_neighbor_mask = false`. Both emit a
`RuntimeWarning`. V4 and V3 still reject. Coincident centres, rank,
conditioning and residual checks are unchanged.

## Hessian precision gate

V4 and V5 reject an FP32 analytic Hessian whose raw antisymmetry exceeds an
engineering budget. With the historical `max(1e-4, 100 eps max|H|)` (about
9e-4 eV/A^2) V4 rejects ordinary 20-33 atom molecules. The antisymmetry comes
from the FP32 second derivatives of MACE-POLAR itself (paracetamol: 2.43e-3 from
the vacuum term alone, 2.7e-5 from the ddPCM term).

An FP32-versus-FP64 audit of the same V5 mathematics (separate processes; the
FP64 reference ddPCM skips only the historical f=1 topology guard, on its
f < 1 branch):

| Molecule | FP32 Hessian | FP64 Hessian | FP32 antisymmetry | max\|H32-H64\| | max\|nu32-nu64\| | Lowest modes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ethanol (9) | 6.9 s | 32.7 s | 6.5e-4 | 1.5e-3 eV/A^2 | 0.032 cm^-1 | 301 cm^-1 |
| paracetamol (20) | 12.7 s | 419 s | 2.5e-3 | 1.7e-3 | 0.039 | 87 |
| ibuprofen (33) | 26.6 s | 1925 s | 1.6e-3 | 2.5e-3 | 0.026 | 61 |

The raw antisymmetry is the same size as the actual FP32 error, and that error
moves harmonic frequencies by less than 0.04 cm^-1. FP64 costs 5-72x more.
V5 therefore uses `max(1e-4, 1000 eps max|H|)` (about 9e-3 eV/A^2), which
still rejects grossly inconsistent Hessians. The policy string enters the V5
configuration fingerprint and the Hessian diagnostics. V4 keeps 100 eps.

| Molecule | V4 public Hessian | V5 public Hessian |
| --- | --- | --- |
| paracetamol (20) | rejected after 53.5 s | passes in 15.8 s |
| ibuprofen (33) | rejected after 151.5 s | passes in 32.3 s |
| testosterone (49) | constructor rejects | passes in 66.2 s |

## Validation

These are engineering checks, not scientific validation against experiment.

| Check | Result |
| --- | --- |
| Vectorized tensions vs legacy reference formulas | 1495 cases (299 geometries x 5 solvents, aqueous and non-aqueous): max deviation 3.4e-13 cal mol^-1 A^-2 (FP64) |
| Smooth vs DAREAL CDS energy, 299 water development geometries (FP64) | mean 0.018, p95 0.045, max 0.068 kcal/mol on the 265 DAREAL successes |
| Topology rejections on the same geometries | DAREAL 34 (11%); smooth surface 0 |
| Two overlapping spheres vs exact union area | within 0.5% |
| Smooth CDS derivatives (FP64) | directional finite difference agrees to 1e-6 relative; Hessian symmetric; translation exact |
| Energy spread over 8 random rotations | 0.0003-0.001 kcal/mol (ethanol to lidocaine) |
| CDS force difference vs DAREAL | 0.6-4.6% of the CDS force (max 1.1e-2 eV/A); DAREAL forces are discontinuous at topology changes |
| ddPCM energy, V5 vs V4 on CUDA | 0 to 6e-8 eV (float32 summation order) |
| Batched vs reference assembly (CPU) | matrices 1e-9-2e-8 relative; gradient 1e-7; HVP 1e-6 |
| Recompute vs retain | energy, gradient and HVP bitwise identical |
| Frequencies, V5 vs V4, tight-optimized paracetamol | all internal modes within 0.6 cm^-1 |

V5 has no new accuracy measurement against experiment. Its CDS energies differ
from V4 by the amounts above, about 1-2% of the V4 model error (1.3-1.5
kcal/mol MAE on FreeSolv/MNSol at lmax 5).

The tight-optimized paracetamol structure in the last row is a planar saddle
(two imaginary torsions in V4, V5 and the gas-phase MACE term alike): LBFGS
started from a planar MMFF geometry cannot leave the symmetry plane. Displace
along the imaginary mode and re-optimize before thermochemistry.

### End-to-end workflows after the `enhance` merge

Since the merge of `enhance` (2026-12-03) MAPLE calculators publish Hartree,
Hartree/A and Hartree/A^2 (mainline convention); V5 evaluation records keep
their eV names and values. One CLI job per row, RTX 4060 Laptop, CUDA FP32,
water, default V5 profile, default convergence level; times include model
loading (about 5 s).

| Task | System | Outcome | Wall time |
| --- | --- | --- | ---: |
| SP, verbose | paracetamol (20) | E = -515.518 Hartree | 9 s |
| OPT, LBFGS | paracetamol (20) | converged in 7 iterations | 9 s |
| OPT, LBFGS | ibuprofen (33) | converged | 10 s |
| FREQ, mw | both optimized minima | one soft mode each (-29 and -15 cm^-1), see below | 16 s, 31 s |
| TS, P-RFO, recalc=1 | NH3 inversion from planar guess | one imaginary mode, -827 cm^-1 | 18 s + 9 s FREQ |
| IRC, GS | from that TS | both directions reach the pyramidal minimum (energies equal to 0.003 kcal/mol); barrier 4.9 kcal/mol | 35 s |
| SCAN, relaxed | water O-H, 3 steps | 4 of 4 points converged | 9 s |
| MD, NVE | paracetamol, 200 x 0.5 fs | total-energy drift 0.05 kcal/mol (kinetic energy varies by 9.5 kcal/mol) | 61 s |

The soft imaginary modes of the two minima come from the default (loose)
convergence level on flat torsions, not from the Hessian: the paracetamol start
is the planar MMFF conformer discussed above. Optimize with `#level=tight` and
displace along the mode before thermochemistry. The NVE drift shows that the
recorded (not rejected) FP32 topology cases leave forces consistent with the
energy.

The merged `MWFrequency` (mass-weight, then project rigid motions in
mass-weighted space; CODATA factor 2720.2286 cm^-1) matches an independent
reference implementation to 3e-12 cm^-1 on the FP64 ethanol Hessian. The
previous order (project the Cartesian Hessian, then mass-weight) was off by up
to 569 cm^-1 (19.5%) on the same Hessian.

## Performance

RTX 4060 Laptop, FP32, water. Each row alternates V4 and V5 in one process;
model loading excluded; E+F median of 7, HVP median of 3. The GPU was shared
with another session (absolute times vary with load, the ratios do not).

| Molecule | Atoms | E+F V4 | E+F V5 | HVP V4 | HVP V5 | Peak E+F V4 / V5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ethanol | 9 | 586 ms | 259 ms | 1283 ms | 701 ms | 331 / 331 MiB |
| paracetamol | 20 | 1013 | 278 | 2819 | 793 | 611 / 623 |
| ibuprofen | 33 | 2022 | 365 | 4060 | 794 | 768 / 671 |
| chlorpromazine | 40 | 2033 | 316 | 4504 | 1173 | 962 / 740 |
| testosterone | 49 | rejected | 380 | rejected | 1030 | - / 1051 |
| sildenafil | 63 | rejected | 465 | rejected | 1633 | - / 1208 |
| imatinib | 68 | rejected | 561 | rejected | 1921 | - / 1105 |

E+F is 2.3-6.4x faster and HVP 1.8-5.1x faster; the gain grows with size. In
an earlier run on an unshared GPU (first V5 surface candidate) V5 E+F took
197-296 ms for 9-40 atoms. A complete CLI frequency job for paracetamol (Hessian
plus analysis, model loading included) took 20-26 s wall time.

Remaining cost is dominated by MACE-POLAR (about 70 ms forward at these sizes,
kernel-launch bound) and the Python/autograd overhead of the reverse pass.

cuEquivariance 0.14 (NVIDIA kernels, converted with MACE's own
`convert_e3nn_cueq`) was evaluated and not adopted. On this GPU it matched e3nn
within FP32 rounding (max |dF| 1.8e-3 eV/A, frequencies within 0.04 cm^-1),
but E+F and HVP were 0.91-1.10x the e3nn time (with or without convolution
fusion), for 9-68 atoms. Its kernels have no `vmap` batching rule, so the
batched Hessian rows fail; sequential rows were 1.1-3.2x slower than batched
e3nn rows at 9-33 atoms. It saved 21-48% of the MACE memory.

## Use

V5 is the default for `provider=torch` when `profile` is omitted:

```text
#model=macepolm
#device=cuda:0
#solv(method=smd,provider=torch,implicit=water,experimental=true)
#sp(verbose=1)
```

Several geometries of one molecule in one OPT or FREQ job (member batch;
separate the coordinate blocks with `&`):

```text
#model=macepolm
#device=cuda:0
#opt(method=lbfgs)
#solv(method=smd,provider=torch,implicit=water,experimental=true)

0 1
<conformer 1>
&
0 1
<conformer 2>
```

To reproduce archived V4 results, select V4 explicitly:

```text
#solv(method=smd,provider=torch,profile=pure-macepolar-frozen-point-l1-ddpcm-smd-torch-cuda-v4,implicit=water,experimental=true)
```

The `maple` conda environment's editable install may point at another
worktree. Run this branch with `PYTHONPATH=<this worktree>` and check
`maple.__file__`.

## Limits

- No scientific or release admission; registry tiers stay closed.
- The physics is still the frozen zero-field source. V5 does not improve
  accuracy against experiment; it makes the same model faster and more robust.
- FP32 Hessians carry about 1e-3 eV/A^2 of rounding error (see the audit); this
  is accepted by the V5 gate, not removed.
- V5 evaluates geometries inside the two FP32 topology bands instead of
  rejecting them (see "Topology guards"). Its forces and Hessians there carry
  the measured branch jumps, which are below the FP32 noise; V4 still rejects.
- HVP and the analytic Hessian stay limited to about 70 atoms on an 8 GB GPU
  (dense second-order formulation). Beyond that both are force differences
  (a few cm^-1 frequency error; 6N force evaluations per Hessian).
- Source-file tamper detection now relies on the file stat signature
  (`st_dev, st_ino, st_size, st_mtime_ns`). A rewrite that preserves all four
  is not detected. Already-imported code never changes when a file changes.
