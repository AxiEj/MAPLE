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
SMD Coulomb radii, `lmax=5`, Lebedev 194, `eta=0.1`, residual tolerances, the
FP32 topology policy, and the FP32 workflow policy (same task matrix as V4).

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

The defaults of `TorchDDPCM` are the historical policies, so V4 and V3 execute
exactly as before. Non-default policies enter the continuum numerical policy and
configuration hash, and only float32 accepts them.

### Stability estimate

For the detached matrix `A`, 12 power iterations on `A^T A` give a lower bound of
`sigma_max^2`. With one explicit inverse `B = A^-1`, 12 power iterations on
`B B^T` give a lower bound of `sigma_min^-2`. The estimated reciprocal condition
can therefore only be optimistic. It is accepted only if it clears both
unchanged thresholds (`rcond > sqrt(eps)`, `sigma_min > n eps sigma_max`) by a
factor of 10. A singular inverse, a non-finite estimate, or anything inside the
guard band is decided by the exact `svdvals` path. The direct solves and their
residual checks are unchanged. The diagnostics report which method decided each
matrix (`assessment`).

On real molecules the matrices are far from the thresholds: `rcond(L)` is
0.021-0.032 and `rcond(R_epsilon)` 0.094-0.240 against the 3.45e-4 threshold.
The estimate is 1-4% optimistic there.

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
1.23-1.35x above the measured second-order peak. With the unchanged 1 GB
first-order and 4 GB second-order limits:

| Limit | V4 | V5 |
| --- | ---: | ---: |
| Largest molecule accepted by the continuum constructor | 48 atoms | 81 atoms |
| Largest molecule with HVP/Hessian (4 GB envelope) | 48 atoms | 68 atoms |

The Route-2 domain allows up to 500 Da, which is about 70 atoms for drug-like
molecules.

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
- MACE-POLAR's own neighbour-cutoff guard can still reject a geometry (observed
  for one RDKit conformer of lidocaine in both V4 and V5).
- Source-file tamper detection now relies on the file stat signature
  (`st_dev, st_ino, st_size, st_mtime_ns`). A rewrite that preserves all four
  is not detected. Already-imported code never changes when a file changes.
