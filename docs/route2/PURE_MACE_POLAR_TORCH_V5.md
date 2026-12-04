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
Hessians of molecules that large need a matrix-free (iterative, adjoint)
ddPCM, which is not implemented.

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
- HVP and Hessian stay limited to about 70 atoms on an 8 GB GPU (dense
  second-order formulation).
- Source-file tamper detection now relies on the file stat signature
  (`st_dev, st_ino, st_size, st_mtime_ns`). A rewrite that preserves all four
  is not detected. Already-imported code never changes when a file changes.
