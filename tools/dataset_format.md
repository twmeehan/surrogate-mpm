# Warm-start dataset format

Written by the simulator when run with `dataset=DIR` (see `src/dataset.cu`).
Generated in bulk by `tools/gen_dataset.py`, read by `tools/mpmds.py`,
checked by `tools/validate_dataset.py`, summarised by `tools/dataset_stats.py`.

## What a record is

One record = one snow body (grid field) at one sampled time step, taken right
after the implicit solve and before the post-solve collisions.

- **b**: the solve's right-hand side and starting guess: the explicit
  update v\* = v + dt(f/m + g), after body-to-body contact and after the wall
  and obstacle constraints. This is what the solver actually starts from, so the
  warm start is `x0 = b + predicted target`.
- **x**: the solution of the final (yield-aware) pass.
- **target**: `x - b` per node, 3 components.

The crop is the field's bounding box of nodes with mass, padded by `ds_pad`
cells (default 4) on every side, rounded up to a multiple of 16 per axis (the
slack split evenly), then shifted to lie inside the grid. A crop larger than the
grid keeps its size and hangs over the edge; voxels outside the grid are zero
with the solid distance set to -16. Input, target and reconstruction data of a
record share the same crop. Cells are not resampled: voxel (i, j, k) of the crop
is grid node (origin + (i, j, k)).

## Files per trajectory

| File | Contents |
|---|---|
| `samples.bin` | records, back to back: a 300-byte header, then 3 (or 4) zlib blocks |
| `index.jsonl` | one JSON line per record: file offset, header values, phase, convergence |
| `operator.bin` | optional (`ds_op_every`): particle state that defines the operator |
| `stats.json` | crop sizes, storage, overhead, iteration histogram, phases, convergence |
| `params.txt`, `log.txt`, `run.json` | simulator options, its output, run time |

Arrays are stored channel-major, x fastest, then y, then z: shape `(C, Z, Y, X)`.

Blocks:
1. **input**: fp16, 36 channels (below)
2. **target**: fp32 (fp16 with `ds_half_target=1`), 3 channels
3. **reconstruction**: fp32, 4 channels: b (3) and nodal mass (kg)
4. **verification** (`ds_verify=1` only): every node of the field with mass,
   read from the full grid: node index (int32), b (3), x (3), mass

## Input channels

| # | Name | Meaning |
|---|---|---|
| 0 | mass | nodal mass / (density dx³) |
| 1-3 | b | right-hand side and starting guess, m/s |
| 4-6 | dtf | dt · force / mass, m/s (elastic force from the stress at the start of the step) |
| 7-9 | held | 1 where that component is held at b during the solve (walls, obstacles) |
| 10 | stiffness | hardening × stiffness noise, clamped; 0 for loose grains |
| 11 | log_Jp | log of the plastic volume ratio |
| 12 | Je_minus_1 | elastic volume change |
| 13-18 | V | elastic left stretch minus identity: xx yy zz xy xz yz |
| 19 | tension_headroom | (1 + crit_stretch × strength) − largest principal stretch |
| 20 | compression_headroom | smallest principal stretch − (1 − crit_compress) |
| 21 | strength | chunk-noise multiplier on the tensile limit |
| 22 | loose | fraction of loose grains |
| 23 | hardening_active | fraction of snow whose hardening is not at its clamp |
| 24 | sdf | distance to the nearest solid (walls, obstacles), cells, clamped to ±16 |
| 25-27 | normal | outward normal of that solid |
| 28-30 | solid_v | velocity of that solid, m/s (moving obstacles) |
| 31 | other_mass | mass of the other snow bodies at this node / (density dx³) |
| 32-34 | other_v | their mass-weighted b, m/s |
| 35 | occupied | 1 where the node has mass: the solve's unknowns |

Channels 10-23 are averages of particle values with weight (transfer weight ×
particle mass), divided by the nodal mass, so they are 0 where there is no mass.
Channel 0 can underflow fp16 at edge nodes with tiny masses (down to about 1e-12
of a cell); channel 35 marks them.

Those same edge nodes can have huge b and dtf (b = v + dt f/m with m near 0;
seen up to about 3,000 m/s). The solve hardly feels them, since its norms
weight by mass, but they are about 0.02% of active nodes. fp16 inputs are
saturated at ±65,000; the fp32 reconstruction block keeps the exact b. Training
losses should weight by nodal mass, as the solver does, or mask nodes below a
small fill fraction.

## What the operator depends on

The solve is `(I + β dt² M⁻¹ H) x = b` on the free components, with held
components fixed at b. H is applied matrix-free, particle by particle
(`hessian_kernel`). It depends on:

- the grid: nodal mass, the held mask, β dt²;
- per particle: position (stencil weights and gradients), volume, the full
  elastic deformation F_e (its rotation, stretch and cofactor), the Lamé
  parameters μ, λ (Young's modulus × hardening × stiffness noise; 0 for loose
  grains), J_e − 1, and in the yield-aware passes a projection per principal
  axis (weight, u, v) that removes stiffness along axes predicted to yield.

The projection is computed from the previous pass's solution, so it is not
known before the solve and is not a CNN input. The input channels give the
network the ingredients (stretch, headroom, hardening state) to predict it.

Body fields do not appear in each other's operator: the system splits exactly
into one independent solve per field. They interact only through contact, which
is applied to b before the solve and to x after it.

## operator.bin

Records of a 64-byte header (`MPMO`, version, traj, field, step, sample,
particle count, floats per particle = 37, β dt², dt, dx, compressed and raw
sizes), then one zlib block of fp32 `(count, 37)`:

| Floats | Meaning |
|---|---|
| 0-2 | position |
| 3 | volume |
| 4-12 | F_e, row-major |
| 13, 14 | μ, λ of the final pass (0, 0 for loose grains) |
| 15 | J_e − 1 |
| 16-36 | yield projection, 3 axes × (weight, u (3), v (3)) |

R, (tr S·I − S)⁻¹ and cof(F_e) follow from F_e. `mpmds.operator_apply`
rebuilds `β dt² M⁻¹ H u` on a crop from these values; the validator checks it
reproduces the solver's residual. With the crop's mass, held mask and b this
is enough to evaluate the residual of any predicted solution
(physics-informed loss) or to run the solver on it (solver-in-the-loop).

## Convergence

The solver stops when the residual summed over all fields drops below
`imp_tol` (1e-3) relative to b, or after 30 iterations per pass. A single field
can therefore end above the tolerance. Each record stores the exact residual
of its own field (one extra operator pass, computed on sampled steps only) and
`converged_field`; `hit_max` marks solves that stopped at the iteration cap.
