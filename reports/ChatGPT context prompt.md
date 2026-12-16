# Context: GPU MPM snow simulator and a planned CNN surrogate for its implicit grid solve

I'm working on a physics project and want your help planning the next steps. Below is the full context: what the simulator does, what has been tried, what is settled, measurements, and the open questions. Please read all of it, then help me make a concrete plan. Push back where you think the current plan is wrong, and say when you are unsure rather than guessing.

---

## 1. Goal

- A **Material Point Method (MPM) snow simulator written in CUDA** (C++/CUDA, about 2,700 lines), running on one NVIDIA GB10 GPU (memory shared between CPU and GPU).
- The **long-term aim** is a **learned surrogate (a CNN) that replaces the grid-update stage** of each time step. That stage is now an implicit (backward-Euler) solve at 8 times the explicit time step, and it dominates the run time.
- **It is a physics simulation, not a rendering project.** Snow behaviour must be fixed in the simulator (material model, contact, solver), never with render-only tricks such as secondary spray particles. The simulation output is also the surrogate's training data.
- **Hard constraint:** every simulation stage must be a CUDA kernel. Training the network in PyTorch is fine. Running it inside the simulator should go through CUDA (cuDNN or TensorRT called from the CUDA code).

---

## 2. The simulator as it stands

### Time step pipeline (per step)
1. Clear grid.
2. P2G: particle-to-grid transfer (quadratic B-splines). Mass and momentum; with several bodies, each body has its own grid field (see section 4).
3. Grid forces from particle stress.
4. **Grid update**: explicit, or the **implicit solve (the default)**, or a surrogate/hybrid hook (stub, not implemented yet).
5. (Optional) write a training pair: the grid before and after the grid update.
6. Grid collisions: contact between body fields, then box walls and obstacles.
7. G2P: grid-to-particle transfer. FLIP/PIC blend 0.95 FLIP; APIC is off.
8. Plasticity: Stomakhin et al. 2013 snow model, plus the extra rules in section 3.
9. Advect particles.

### Grid
- Dense grid; `grid_res = 128` nodes per metre, so dx = 7.8 mm.
- The box is 1 m tall. Width and depth are set by `box_x` and `box_z`; the standard test box is 2 × 2, which is 256 × 128 × 256 nodes (about 8.4M).
- Grid layers above the highest snow are skipped each frame. The full width and depth are still cleared and scanned every step.
- The cell size is fixed for all planned training. The box size can vary.

### Time step (the decided default: implicit 8x)
- The explicit reference step is dt = 5e-5 s at the 128 grid.
- **Default: implicit at 8x**, i.e. dt = 4e-4 s, with `imp_plastic=2` (two yield-aware passes, below) and `flip_ref=5e-5`.
- `flip_ref` rescales the FLIP/PIC blend so the PIC damping per second matches the explicit run.
- In general `dt = 8 * 5e-5 * 128 / grid_res`. `implicit=0` gives the explicit update at 5e-5.

### Implicit solver details
- Linearised backward Euler, matrix-free, solved with **conjugate residuals**; tolerance 1e-3 relative, at most 30 iterations per solve.
- It builds a list of grid nodes with mass and iterates only over those nodes and the particles. Empty nodes cost one scan per step, not per iteration.
- **Yield-aware stiffness (`imp_plastic=2`):** pass 0 is a plain elastic solve. Each further pass predicts which strains will yield from the current solution and re-solves with the stiffness along those strains reduced. Plasticity itself (return mapping) is still applied after the step.
- **Walls and obstacles are enforced inside the solve:** nodes inside a solid and moving into it are held at the wall response (no normal motion, Coulomb friction) during the solve. The exact collision step is applied again afterwards.
- **Contact between bodies is applied outside the solve:** on v* before it and on the result after it. Each body's field is solved independently.
- **Cost** (each run alone):
  - 192 grid, 300k particles: explicit 6.7 ms per step; implicit 4x 19 ms per step (8.7 iterations); implicit 8x 39 ms per step (27.5 iterations). Wall-clock for the same simulated time is about equal at 4x and 8x.
  - 128 grid, 150k particles: about 20 ms per 8x step, 25 to 32 iterations per step.
  - The grid update is about 65% of the step time at 4x and over 80% at 8x. The rest is transfers and plasticity.

### Validation of the 8x step against explicit
- **High-resolution snowball drop (192 grid, 300k particles):** 8x matched explicit closely (spread 1.25 vs 1.26).
- **Demos at the 128 grid:** posts nearly identical. Ramp pile ends lower (0.136 vs 0.179 m). Sphere spray spreads wider. Two-ball collision spreads wider.
- **10x (small test, 128 grid, 50k particles, 8 m/s):** right size, but under-breaks: it leaves a smooth central mound.
- **16x (192 grid):** blew up.
- **Working rule:** the 8x step is fine up to about 0.5 grid cells of motion per step. That is about 10 m/s at the 128 grid, and 10 m/s is treated as the top speed for this setup.
- **Implicit runs are slightly "clumpier"** than explicit: piles end a bit taller, and slightly larger lumps survive.

### Snow material (the final material, kept fixed)
Command-line settings:

```
crit_stretch=5e-3  crit_compress=1.4e-2  hardening=30  max_hardening=35  min_hardening=1
noise=0.66  noise_scale=0.05  noise_seam=0.3  loose=0.3  friction=0.6  sticky=0
youngs=1.4e5 Pa  poisson=0.2  density=400 kg/m^3  FLIP 0.95
```

- Stomakhin 2013 plasticity: singular values of the elastic deformation are clamped to [1−crit_compress, 1+crit_stretch]. The excess goes into plastic deformation J_p, and stiffness hardens as exp(hardening·(1−J_p)), clamped to [min_hardening, max_hardening].
- **Chunk noise:** the starting shape is divided into irregular cells about 5 cm across. Inside a cell the tensile yield strain is scaled up by up to 1+1.2·noise. In the seams between cells it is scaled down to 1−noise. The seams tear first, so snow breaks into clumps. `seed=N` changes the pattern.
- **Loose grains:** a torn particle (J_p > 1.02) whose local density has dropped below 0.3·density carries no stress and flies or falls freely. Without this, MPM debris settles as an over-puffed foam. When loose grains pile back up past that density, they act as fresh loose snow.
- **Floor and walls:** sliding (`sticky=0`) with friction 0.6.

### Scenes
- **Built-in:** a ball (thrown with a velocity) and a block (size, tilt).
- **Scene files** (`scene_file=PATH`), one item per line:
  - `ball x y z r vx vy vz`
  - `block x y z w h d tilt vx vy vz`
  - Static obstacles: `sphere`, `box` (tiltable, used as a ramp), `post`; up to 8.
  - **Moving obstacles:** `move t0 t1 vx vy vz` lines after an obstacle give a prescribed path of straight segments, up to 4. The motion is one-way: the snow does not push back.
- The collision response for moving obstacles is relative to the obstacle's velocity, in both the explicit path and inside the implicit solve.

### Training pairs (current state)
- **Format:** a header (magic, version, grid_res, count, step, dt, dx, gravity), then for each node with mass: mass, velocity, force, and velocity after the grid update (before wall collisions).
- **`pair_solid=1`** adds 4 floats per node: signed distance to the nearest solid, and its normal. **`pair_solid=2`** adds 7: those plus the solid's velocity.
- **Not done yet:**
  - The pair writer refuses multi-body scenes; it doesn't save fields separately.
  - No cropping: a pair is about 84 MB on a 128³ grid and about 700 MB at 192 in a larger box.
  - No channels for per-particle state (stiffness, hardening, yield state, loose flag).
- **Old data:** 48 trajectories exist from an earlier material with the explicit update. They are not usable.

### Renderer
An offline CUDA particle-splat renderer used only for viewing. It draws obstacles, including moving ones. Not part of the physics.

---

## 3. What was tried for "snow look" and the outcome (summary)

- **Long parameter tuning** led to the final material above. Without tuning, impacts looked like mud or jello, or jiggled; the chunk noise, loose grains and high hardening fixed most of that.
- **Cam-Clay (NACC, Wolper 2019 style):** tried twice. It looked worse (foamy, not snow-like); dropped. A likely cause is volume gain under dilation.
- **Shatter option** (strength loss on failure): balls became flat foamy discs. Reverted.
- **Separate pressure-dependent shear limit (Drucker–Prager-like):** made balls rigid pebbles, then lumps. Reverted.
- **Damping:** viscosity and damping options exist but are off.
- **APIC vs FLIP:** FLIP 0.95 kept.

---

## 4. Collisions between snow bodies (current state)

### Problem
With one shared grid field, two snowballs weld together on contact: perfectly inelastic, no slip, sticking about one cell before they visually touch. MPM's single velocity field is a stick law.

### What is implemented now
Bardenhagen-style **multi-velocity-field contact**:
- Each body in a scene file gets its own grid field, up to 4.
- The contact normal comes from the mass gradients.
- Approaching motion relative to the centre of mass is removed, with Coulomb friction (0.3). Separating motion is free.
- Nairn-style **gap check** (contact only when (x_other − x_self)·n − 0.8·dx < 0) so contact doesn't start a cell early.
- Optional restitution `contact_rest`, default 0.
- With the 8x implicit solver, contact is applied on v* before the solve and on the result after it. Each field is solved independently.

### Outcomes
- **Implicit 8x with contact and no restitution:** the user liked this; the balls stop welding.
- **With the gap check:** the pair stays more compact (spread 0.64 vs 1.29 without it). This is the version currently chosen.
- **Restitution 0.5:** a strong bounce with implicit, almost none with explicit. Likely cause: the implicit solve spreads the reversed contact velocity through the whole ball.
- **Holding contact nodes fixed inside the implicit solve:** blew up at first contact. Removed.
- **"Pass-through" fraction:** the balls just re-merged. Removed.
- **"Release" of torn snow into per-body debris fields** (Homel & Herbold-style idea): in a head-on hit, both balls squashed into one thin vertical sheet that spread sideways; worse. It is still in the code but off (`release=0`).
- **Unequal sizes (radius 0.08 vs 0.065, both at 5.5 m/s):** the pair keeps drifting toward the smaller ball's side, as momentum predicts, and breaks up on landing.

### The user's remaining wish
Some snow should carry on forwards through a collision instead of all being turned back or sideways. **Not solved.** Physical evidence from the literature: sintered snowballs show low restitution, and they stick above about 60 to 70% porosity, so welding without a bounce is plausible. What real impacts add is fragmentation and ejecta.

---

## 5. Literature summary (from a research pass; some sources read only as abstracts)

- **Snow MPM in graphics** (Stomakhin 2013, Gaume 2018, Wolper 2019) uses a single shared grid. Breakup comes from the material softening, and leftover "stickiness" is accepted as an MPM limitation. Production tools (Houdini) add fine spray as secondary particles; we don't, by rule.
- **Multi-field contact** (Bardenhagen 2000/2001, Nairn 2018/2020) removes all approach velocity, so restitution is zero. Use one shared normal, the gap check, and run the correction twice per step.
- **Damage-field-gradient partitioning** (Homel & Herbold 2017) is the only published method that splits fragments that form during a run into separate fields.
- **Implicit and large steps with contact:**
  - Gast et al. 2015 warn that collisions handled outside the solve cause problems at large steps.
  - Stomakhin 2013 handles colliders inside the solve with known velocities.
  - Barrier/IPC (BFEMP 2022) and contact impulses solved through the implicit operator (Zong 2024, Ménager & Carpentier 2026) put contact inside the solve. Those couple the fields, which conflicts with a per-field network.
- **Learned simulators:**
  - GNS (Sanchez-Gonzalez 2020) trained on about 1,000 trajectories per dataset; noise injection is key.
  - MeshGraphNets: networks that can't see the other body fail at contact.
  - NeuralMPM (2024/25) is the closest analogue: P2G, then a U-Net on the grid, then G2P. It is 2D, predicts 8 steps per call, and trains on its own rollouts.
  - Tompson 2017: a CNN replacing a pressure solve.
  - Solver-in-the-loop (Um 2020): a learned initial guess cut CG iterations by 35% with a physics loss and 76% when trained through the solver; errors were worst near boundaries.
  - Kaneda 2023: Deep Conjugate Direction.
  - NCLaw/PAC-NeRF keep the simulator and learn only the material law.
  - **No published precedent** for a per-body CNN replacing an implicit MPM grid solve with analytic contact outside the network.

---

## 6. Influence measurement (how far one node's change spreads in one 8x solve)

**Method:** at chosen steps, run the solve twice, the second with the heaviest node's velocity nudged by 0.05 m/s; both solves at a tight tolerance (capped at 2,000 iterations); compare.

| Moment | Snow extent from the node (cells) | Falls below 10% / 1% of the node's response at (cells) | Share of total change within 8 cells |
|---|---|---|---|
| Ball in flight | 21 | 20 / 21 | 0.74 |
| Ball hitting the floor | 18 | 16–18 / 18 | 0.90–1.00 |
| Ball settled | 40 | 4 / 9 | 0.96 |
| Block falling | 47 | 43 / 43 | 0.53 |
| Block landing | 39–48 | 25–30 / 34–43 | 0.56–0.59 |
| Block settled | 64 | 3 / 7 | 0.98 |

- **Settled snow is local:** under 1% of the peak beyond 7 to 9 cells.
- **Stiff, unbroken snow** (in flight or landing) responds across the whole body, at about 1 to 10% of the peak.
- **At impacts the solver's output is discontinuous.** In one case a node 2 cells away changed by about 380 times the nudge. Repeating with a 0.01 nudge gave the same near field but a different far field. The yield prediction switching particles between yielding and not is the likely cause. So a smooth network cannot match the solver node-for-node at impacts; there is an error floor.
- **Caveats:** one node per moment; convergence to the tight tolerance not confirmed; 128 grid only.

---

## 7. Surrogate plan so far (draft, open to change)

### What the network replaces
Only the per-field grid velocity solve. Transfers, plasticity, contact between fields, and wall and obstacle collisions stay as exact code. Collisions therefore can't fail catastrophically; snow can't pass through solids. How accurately the network reproduces breakup and impacts is unknown.

### Modes
- **Pure surrogate:** the network output replaces the solve.
- **Hybrid:** the network gives the initial guess and the real solver finishes it, for the same accuracy and some speed-up. The plan is to trust hybrid first.

### Draft architecture: 3D U-Net
- **Input:** each body's crop, padded to a multiple of 16. About 15 channels, normalised:
  - mass and v* (velocity after the explicit update);
  - per-node summaries of particle stiffness and hardening, and yield or loose state;
  - the other fields' mass and velocity;
  - solid distance, normal and velocity.
- **Encoder:** 4 levels (32, 64, 128, 256 channels), stride-2 downsampling, two 3×3×3 convolutions per level.
- **Decoder:** mirrors the encoder, with skip connections.
- **Output:** the correction to v* (3 channels), masked to nodes with mass.
- **Receptive field:** over 100 cells, to cover whole-body response; the full-resolution levels handle the ~8-cell near field.
- **Loss:** mass-weighted MSE, weighted toward impacts and contact nodes.
- **Augmentation:** flip x and z (not y, because of gravity).
- **To compare:** 3 vs 4 levels; base width 16 vs 32; sparse 3D convolutions if dense is too slow.
- **Training:** one step first, then 2 to 4 unrolled steps with the contact step in the loop, plus input noise.

### Draft dataset
- **Size:** about 300 trajectories plus 30 held out, then learning curves at 100, 200 and 300 to decide whether more are needed.
- **Fixed:** material, 128 grid, 8x step, floor friction. Only the chunk-noise seed varies.
- **Varied:**
  - single ball, ~25% (drops and throws at floor and walls; radius 0.05–0.12; speed 0–10 m/s);
  - single block, ~15%;
  - two bodies, ~25% (equal and unequal; head-on and off-centre);
  - static obstacles, ~20%;
  - moving obstacles, ~10%;
  - mixed, ~5%.
- **Sampling:** densely during impacts, sparsely during flight and settling.
- **Cost:** about 90 s per trajectory (90 frames, 150k particles), so 300 trajectories is about 7.5 hours.

### Phases
1. Pair writer: per-field output, cropping, extra channels.
2. Random scene generator.
3. Pilot of about 20 trajectories: sizes, timing, impact share.
4. Full dataset.
5. Training.
6. Evaluation: one-step error, side-by-side rollouts of the demo scenes, hybrid iterations saved, time per step.
7. Decide between pure and hybrid.

---

## 8. Questions I'd like your help with

1. **Is replacing the per-field implicit solve the right target?** Alternatives: replace the whole step, predict several steps at once (as NeuralMPM does), or keep the solver and only learn a warm start or preconditioner.
2. **Given the influence measurements**, is a 4-level 3D U-Net reasonable? How should I handle the solver's discontinuous yield prediction? Should the network learn the "smooth" part and leave the rest to hybrid iterations? Should the yield prediction be made smoother in the solver itself?
3. **Inputs:** how best to summarise per-particle state (stiffness, hardening, J_p, yield prediction, loose flag) onto grid channels? Particle-to-grid weighted averages? Which quantities matter most?
4. **Contact between bodies:** is keeping Bardenhagen contact outside the network, with the other fields as input channels, sound at an 8x step? Or should contact move inside the implicit solve (penalty or impulse-based), even though that couples the fields?
5. **Dataset size and diversity:** is about 300 trajectories a sensible pilot? What else should be varied or held out to test generalisation?
6. **Training:** single-step vs unrolled vs differentiable-solver (solver-in-the-loop) training. Noise injection levels. Loss weighting at impacts.
7. **Evaluation:** which metrics to trust, given that node-by-node matching at impacts has an error floor? How should rollouts be judged against the solver?
8. **Inference in CUDA:** cuDNN vs TensorRT vs a hand-written kernel; dense vs sparse convolutions on a crop of about 64–128 cells per side; fp16. What time per step is realistic on a GB10-class GPU?
9. **Forward spray in collisions (secondary):** is there a physical, in-simulator way to get some snow to carry on through a head-on or offset collision, that stays compatible with a per-field surrogate? For example damage-gradient partitioning, or different contact handling.
10. **Anything in the setup that looks like a mistake** or a risk I haven't noticed.

Please start by summarising back the three or four decisions that matter most, then propose a step-by-step plan with checkpoints.
