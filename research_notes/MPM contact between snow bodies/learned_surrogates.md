# Learned / neural surrogates for MPM and particle physics: multi-body contact (2017–2026)

Scope: how learned simulators handle contact between separate bodies and obstacles, and whether "one CNN per snow-body grid field + analytic Bardenhagen contact outside the network" is a sound split for a fixed large-time-step (8x explicit, implicit BE target) CUDA MPM snow solver.

## Q1. Graph Network Simulator (GNS) and follow-ups: how is contact learned?

### Takeaway
GNS-family models never use an explicit contact rule. Contact between bodies, materials and obstacles is learned implicitly through proximity edges (particles within radius R; mesh "world edges"). Obstacles are fixed "boundary particles", or distance-to-wall features for flat walls. Material identity is a learned embedding. Rollout stability comes from input noise plus many message-passing steps. Known failure modes are exactly contact phenomena: sticking versus falling at walls, and rigid bodies slowly deforming.

### Cited Findings
- GNS (Sanchez-Gonzalez et al., ICML 2020) simulates "fluids, rigid solids, and deformable materials interacting with one another". Its main determinants of long-term accuracy were the number of message-passing steps and "corrupting the training data with noise". — [arXiv 2002.09405](https://arxiv.org/abs/2002.09405)
- Datasets: Taichi-MPM for Sand, Goop, MultiMaterial, FluidShake, WaterDrop, WaterRamps, SandRamps, RandomFloor and Continuous; SPH for Water-3D; PBD/FleX for BoxBath. Typical split is 1000/100/100 trajectories of 300–2000 steps. — [GNS full text](https://arxiv.org/html/2002.09405v2)
- Obstacles (e.g. WaterRamps ramps) are boundary particles. They are treated like other particles but masked out of the loss. Flat orthogonal walls are instead encoded as per-node distance to each wall, clipped to the connectivity radius R. — [GNS full text](https://arxiv.org/html/2002.09405v2)
- Material type (water, sand, goop, rigid, boundary) is a learned 16-d embedding. Edges are rebuilt every step from neighbors within R (about 10–20 neighbors; R = 0.015 in 2D). Edge features are relative displacement and its norm. The default is 10 unshared message-passing steps; more steps help at linear cost. — [GNS full text](https://arxiv.org/html/2002.09405v2)
- Training uses a one-step L2 loss on accelerations. Random-walk noise (σ = 3e-4) is added to input velocities, and targets are corrected so the model learns to undo the noise. Intermediate noise gave the best rollouts at some cost to one-step error. — [GNS full text](https://arxiv.org/html/2002.09405v2)
- Generalization: a WaterRamps model ran with inflow to 28k particles (2.5k in training). On a domain with 32x the training area it reached 85k particles over 5000 steps (8x longer than training). A MultiMaterial model handled unseen shapes (a hippo-shaped goop). — [GNS full text](https://arxiv.org/html/2002.09405v2)
- Failure modes: in FluidShake-Box the rigid block deforms late in long rollouts. In a Goop seed, blobs stuck to a wall instead of falling; the authors say static friction and adhesion are hard to learn. — [GNS full text](https://arxiv.org/html/2002.09405v2)
- MeshGraphNets (Pfaff et al., ICLR 2021) adds "world edges" between nodes closer than r_W in world space, skipping pairs already joined by a mesh edge. They exist to learn self-collision and contact. r_W should be "on the order of the smallest mesh edge lengths" (0.05 for FlagDynamic and SphereDynamic, 0.03 for DeformingPlate). — [MeshGraphNets full text](https://arxiv.org/html/2010.03409)
- Without world edges, rollout RMSE rose 51% (FlagDynamic) and 92% (SphereDynamic). In SphereDynamic the model "cannot compute [the cloth–obstacle] interaction at all", because the meshes are disconnected. — [MeshGraphNets full text](https://arxiv.org/html/2010.03409)
- MeshGraphNets also relies on one-step training plus noise injection (position noise 1e-3 to 3e-3) to stay stable over hundreds of steps. — [MeshGraphNets full text](https://arxiv.org/html/2010.03409)
- FIGNet (Allen, Rubanova, Lopez-Guevara, Whitney, Sanchez-Gonzalez, Battaglia, Pfaff; arXiv Dec 2022) computes interactions between mesh faces, not nodes. Node-based methods miss collisions on faces far from any node, and dense particle sampling is too costly. It reports about 4x higher accuracy and 8x better efficiency than node- and particle-based learned methods on complex rigid shapes. — [arXiv 2212.03574](https://arxiv.org/abs/2212.03574)
- Kumar & Vantassel's "GNS: A generalizable Graph Neural Network-based simulator for particulate and fluid modeling" (JOSS 8(88):5025, 25 Aug 2023) is a PyTorch reimplementation (geoelements/gns). It reports 5000x speedup over MPM (2.5 h versus 20 s) and claims generalization to boundary conditions not seen in training. — [JOSS](https://joss.theoj.org/papers/10.21105/joss.05025)
- Choi & Kumar applied GNS to MPM granular column collapse and flow–barrier interaction, including barrier configurations outside the training range. — [arXiv 2305.05218](https://arxiv.org/pdf/2305.05218). A 3D extension exists. — [arXiv 2311.07416](https://arxiv.org/pdf/2311.07416)

### Inferences
- In the GNS family, contact is an emergent property of local message passing over proximity. Nothing in these papers separates "per-body dynamics" from "inter-body contact". Every particle of every body shares one graph, and a material or body-type embedding tells them apart.
- MeshGraphNets is direct evidence that if two bodies are represented in disconnected structures and nothing links them, the network cannot learn their interaction. This is the analogue of running a per-body CNN that never sees the other body. In our split, that link must therefore be supplied by the analytic Bardenhagen step, or by giving the network the other bodies' fields as input.
- The documented failure modes (stick versus fall, rigid shape drift) are the contact and friction regime Bardenhagen handles analytically. That argues for keeping contact out of the network.

### Gaps
- The 3D GNS barrier paper reports counts of 106 and 890 trajectories and a speedup of "2867x". These came from secondary summaries and were not checked against the primary PDFs.
- No GNS paper found evaluates generalization to unseen *numbers of separate bodies of the same material* as a controlled experiment. MultiMaterial mixes chunks, but no count-scaling study was found.
- FIGNet's published venue (CoRL 2022 is commonly cited) could not be verified. The arXiv page lists none.

## Q2. Grid/CNN learned simulators and MPM-specific learned operators

### Takeaway
NeuralMPM (Rochman Sharabi, Lewin, Louppe; TMLR 2025) is the closest analogue to our design: P2G onto a fixed grid, a U-Net for the grid velocity update, then G2P. It handles multiple materials by stacking per-material channels into one network, not one network per body. It uses temporal bundling (8 steps per call) with autoregressive unrolled training, and found noise injection unnecessary. Tompson 2017 and the Krylov-preconditioner line show CNNs replacing or assisting an implicit grid solve. NCLaw, PAC-NeRF and PhysGaussian keep MPM, including its contact handling, intact and learn only material or appearance.

### Cited Findings
- NeuralMPM: arXiv 2408.15753, v1 Aug 2024, v3 Feb 2025. The final title is "A Neural Material Point Method for Particle-based Emulation" (earlier versions: "A Neural Material Point Method"). It is listed in TMLR (Feb 2025). The method interpolates particles to a fixed grid, applies image-to-image networks, and interpolates back. Versus GNS and DMCF it reports training time cut from 10 days to 15 h, 10–100x less memory, and 5–10x faster inference, with comparable or better accuracy. — [arXiv 2408.15753](https://arxiv.org/html/2408.15753v3)
- NeuralMPM details: 64x64 grid with velocity and density channels. Per-material features are "interpolated independently and stacked as channels". Gravity is a grid channel. Walls and ramps are fixed boundary particles rasterized into channels. The processor is a U-Net (3 downsampling blocks, 64 channels); an FNO did worse. — [NeuralMPM full text](https://arxiv.org/html/2408.15753v3)
- NeuralMPM timestep and training: it predicts m = 8 future steps per call (bundles of 16 or 32 did worse), with a neural step of 2.5 ms versus 0.2 ms for Taichi-MPM. It is trained autoregressively, unrolled K = 4 with backprop through the rollout, using MSE on particle positions. Noise injection "did not improve accuracy" at K = 4 and was sometimes harmful. — [NeuralMPM full text](https://arxiv.org/html/2408.15753v3)
- NeuralMPM generalization and limitations: a WaterRamps model (~2.3k particles) ran on WaterDrop-XL (~4x particles) with lower MSE than a model trained on XL under the same budget. The fully convolutional U-Net runs on larger, non-square grids without retraining. Limitations: 2D only, a fixed rectangular domain, sensitivity to voxel size, and failures shown (water losing shape, changing gravity direction). It claims material interactions are handled well "because it is hybrid", with little mechanism detail. — [NeuralMPM full text](https://arxiv.org/html/2408.15753v3)
- Tompson, Schlachter, Sprechmann, Perlin, "Accelerating Eulerian Fluid Simulation With Convolutional Networks" (ICML 2017, PMLR 70:3424–3433): a CNN solves the large sparse linear system of the operator-splitting step (the pressure projection). It is trained with an unsupervised framework and gives real-time 2D/3D simulation. — [PMLR](https://proceedings.mlr.press/v70/tompson17a.html)
- Stachenfeld et al., "Learned coarse models for efficient turbulence simulation" (ICLR 2022): learned simulators at coarse spatial and temporal resolution beat classical solvers on comparably coarse grids. Learned simulators tend to go unstable, but "tuning training noise and temporal downsampling solves this problem". A "simpler, general-purpose architecture" beat turbulence-specific ones, and out-of-distribution generalization is hard. — [arXiv 2112.15275](https://arxiv.org/abs/2112.15275)
- NCLaw, "Learning Neural Constitutive Laws from Motion Observations for Generalizable PDE Dynamics" (Ma, Chen, Deng, Tenenbaum, Du, Gan, Matusik; ICML 2023, PMLR 202:23279–23300): it enforces the known PDE in a differentiable simulator and learns only the constitutive law, with rotation-equivariance and undeformed-equilibrium priors. Trained on one trajectory, it generalizes to new geometries, initial/boundary conditions and time ranges. — [PMLR](https://proceedings.mlr.press/v202/ma23a.html)
- PAC-NeRF (ICLR 2023) pairs an Eulerian voxel NeRF with differentiable MPM for system identification of solids, granular media, plastics and fluids. MPM is not learned. — [arXiv 2303.05512](https://arxiv.org/pdf/2303.05512)
- PhysGaussian runs a custom MPM directly on 3D Gaussian kernels for generative dynamics (elastic, metal, foam/gel, sand). The simulator is not learned. — [arXiv 2311.12198](https://arxiv.org/html/2311.12198v3)

### Inferences
- NeuralMPM puts all materials into one multi-channel grid and one network. It never runs a network per body. Our per-body-field design departs from it: it gains a clean contact decomposition, but the network loses sight of neighbouring bodies.
- NCLaw, PAC-NeRF and PhysGaussian show the community default for "learned MPM with reliable contact": keep the MPM grid machinery, including boundary and contact handling, analytic, and learn only a well-posed sub-operator. Our plan (learn the per-body grid solve, keep Bardenhagen analytic) fits that philosophy.
- NeuralMPM's 8-step bundling at 12.5x the simulator dt is a working precedent for a large fixed step, but it relies on unrolled training (K = 4).

### Gaps
- No paper was found that learns the MPM grid velocity update *per body* with an *external analytic multi-field contact* rule (Bardenhagen 2000/2001 style). The specific split appears to be unpublished.
- "Neural Stress Fields" was not searched or verified, so its title, year and content are unconfirmed.
- PhysGaussian's venue (CVPR 2024) was not confirmed by the sources fetched. That NCLaw specifically uses MPM was not confirmed by the pages fetched (they say only "differentiable simulator").
- Tompson 2017's input channels (an occupancy/geometry flag for solids) and the long-term divergence loss could not be read: the PDF did not parse. This is recalled from the paper, not verified here.

## Q3. How contact with separate bodies/obstacles is represented: implicit, analytic, or input channels

### Takeaway
There are three patterns. (a) Implicit: GNS proximity edges, MeshGraphNets world edges, FIGNet face-face edges. (b) Obstacles as rasterized input: NeuralMPM boundary-particle density channels, GNS boundary particles and distance-to-wall features, Tompson's geometry input (unverified). (c) Physics kept analytic: NCLaw, PAC-NeRF, PhysGaussian. When bodies sit in disconnected representations with no linking input, the network cannot model their interaction at all (MeshGraphNets ablation).

### Cited Findings
- Implicit contact via radius edges plus a material/boundary embedding — [GNS](https://arxiv.org/html/2002.09405v2)
- World edges are needed for contact; without them the cloth–obstacle interaction "cannot [be computed] at all" — [MeshGraphNets](https://arxiv.org/html/2010.03409)
- Face-level edges for rigid contact, because node-level edges miss face collisions — [FIGNet](https://arxiv.org/abs/2212.03574)
- Obstacles as fixed boundary particles rasterized into grid channels, so arbitrary shapes work — [NeuralMPM](https://arxiv.org/html/2408.15753v3)
- Distance-to-wall features clipped to R for flat walls — [GNS](https://arxiv.org/html/2002.09405v2)
- Generalization to unseen barrier configurations in MPM granular flows — [Choi & Kumar](https://arxiv.org/pdf/2305.05218); [JOSS GNS](https://joss.theoj.org/papers/10.21105/joss.05025)

### Inferences
- For our split, the per-body CNN should still receive the other bodies and obstacles as input channels: an SDF or occupancy/mass mask of "everything else", plus perhaps their velocity. Two reasons. With an 8x step, a body's internal response to an impact (stress waves, compaction) depends on the contact constraint, and a post-hoc Bardenhagen projection only fixes the normal/tangential velocity at contact nodes after the fact. Second, without that input the network trains on isolated-body dynamics but at inference sees fields that contact projections keep modifying, which is a distribution shift.
- Applying the same CNN to each field independently gives natural invariance to the number of bodies, since cost and behaviour scale linearly with body count. The literature has no controlled evidence on generalizing to more bodies, but per-body application sidesteps the question.
- Operator-splitting risk: with implicit BE as the target, contact is part of the implicit solve in a fully coupled scheme. Doing "BE per body, then contact projection" is a sequential split whose error grows with dt. This holds even with an exact solver, so it is a property of the split, not of the surrogate. (Inference only; this research found no literature quantifying it for MPM.)

### Gaps
- No published controlled study of learned simulators generalizing to unseen numbers of distinct bodies was found.
- No paper was found that feeds SDF channels of other bodies into a per-body grid network.

## Q4. Hybrid ML + solver: network initial guess or preconditioner, then real solver finishes

### Takeaway
There is evidence that learned initial guesses and learned preconditioners cut Krylov iterations substantially, but how the guess is trained matters a lot. Training through the differentiable CG solver (Solver-in-the-Loop) gave 76% fewer CG iterations. A supervised/physics-loss guess gave only 35% fewer, and was worse near boundaries. Learned preconditioners (DCDM, Lan et al.) give size-independent or AMG-beating iteration counts but complicate SPD guarantees.

### Cited Findings
- Solver-in-the-Loop (Um, Brand, Fei, Holl, Thuerey; NeurIPS 2020), CG initial-guess experiment for the pressure Poisson equation, iterations to 1e-3: no network 121.6 ± 13.4; physics-loss guess (SOLs) 79.0 ± 10.0 (35% fewer); guess trained through differentiable CG (SOL) 29.6 ± 14.8 (76% fewer). The physics-loss model "reduces the initial divergence more successfully" but makes larger errors near boundaries that "significantly influence the solution on a large scale". — [arXiv 2007.00016](https://arxiv.org/html/2007.00016)
- Solver-in-the-Loop rollout correction: unrolled look-ahead of 1–4 steps gave up to ~40% improvement, 64 steps >54%, and 128 steps ~60%. In 3D, the no-solver-in-loop (NON) model "does not manage to stabilize the flow consistently", while SOL16 is stable for several hundred steps. Long look-aheads must be curriculum-trained (pre-train SOL2), or oscillations diverge. — [arXiv 2007.00016](https://arxiv.org/html/2007.00016)
- DCDM (Kaneda, Akar, Chen, Kala, Hyde, Teran; ICML 2023, PMLR 202:15720–15736): a CNN approximates the inverse operator to produce search directions inside a conjugate-direction iteration. It is trained without labels via a residual loss. On Poisson problems with millions of DOFs, the residual reaches tolerance in few iterations, independent of problem size. It is a preconditioner/direction method, not an initial guess. — [PMLR](https://proceedings.mlr.press/v202/kaneda23a.html); [code](https://github.com/ayano721/2023_DCDM)
- Lan, Gueidon, Kaneda, Panetta, Teran, "A Neural-preconditioned Poisson Solver for Mixed Dirichlet and Neumann Boundary Conditions" (arXiv 2310.00177, 2023–2024): a lightweight CNN with spatially varying kernels, used as a preconditioner, that "outperforms state-of-the-art methods like algebraic multigrid". It cannot guarantee an SPD approximate inverse, so it is paired with a non-standard iterative method. — [arXiv 2310.00177](https://arxiv.org/abs/2310.00177)
- A TU Delft thesis studies GNN initial guesses for the pressure Poisson equation, measured by iteration reduction for PCG and multigrid. — [TU Delft repository](https://repository.tudelft.nl/file/File_884f2dc3-8cf7-46f8-9bef-dd147a1406e9) (not read in full; no numbers extracted)

### Inferences
- For our "hybrid" mode (CNN guess, then the BE Newton/CG solver), a warm start is safe by construction, since the solver enforces the tolerance. The expected payoff is a constant-factor iteration cut: 35–76% in the closest analogue.
- Training the guess with a residual-based or solver-in-the-loop loss, not plain MSE to the converged velocity, aligns the guess with what reduces iterations.
- Boundary and contact nodes are where learned guesses are worst (Um et al.). Iteration savings may shrink in impact-heavy frames.
- In our MPM BE solve the system matrix changes every step (deformation-dependent stiffness). Poisson-preconditioner results (DCDM, Lan) transfer only loosely; a warm start transfers more directly.

### Gaps
- No published learned warm start or preconditioner was found specifically for implicit MPM (BE, Newton-Krylov) systems.
- Quantitative numbers from the TU Delft thesis and from Lan et al. were not extracted.

## Q5. Recommendations and risks for a fixed large-time-step learned update

### Takeaway
The literature agrees that one-step-trained learned simulators drift. Three mitigations are standard: noise injection (GNS, MeshGraphNets, Stachenfeld), multi-step unrolled training (NeuralMPM K = 4, Solver-in-the-Loop up to 128), and temporal bundling or downsampling (NeuralMPM m = 8, Stachenfeld). Contact and friction (stick versus slide, rigid shape retention) are the documented weak spots. That supports keeping the contact rule analytic and keeping a solver fallback.

### Cited Findings
- Noise injection is "the main determinant" of long-term performance, together with the number of message-passing steps. — [GNS](https://arxiv.org/abs/2002.09405)
- Noise plus temporal downsampling "solves" instability of coarse learned simulators. Out-of-distribution generalization stays hard; noise, loss constraints and augmentation help. — [Stachenfeld et al. ICLR 2022](https://arxiv.org/abs/2112.15275)
- Unrolled training (K = 4) plus bundling (8 steps per call) made noise unnecessary in NeuralMPM. Larger bundles (16, 32) degraded. — [NeuralMPM](https://arxiv.org/html/2408.15753v3)
- Longer solver-in-the-loop unrolls give better, more stable corrections, but need curriculum to avoid divergence during training. — [Solver-in-the-Loop](https://arxiv.org/html/2007.00016)
- Static friction and adhesion are hard to learn (sticking versus falling), and rigid shape drifts over long rollouts. — [GNS](https://arxiv.org/html/2002.09405v2)
- Learning only the constitutive part inside a real PDE solver generalizes from a single trajectory to new geometries and boundary conditions. — [NCLaw](https://proceedings.mlr.press/v202/ma23a.html)

### Inferences (design guidance for our CNN)
- The per-body split is sound and well aligned with the "learn the sub-operator, keep the physics" line (NCLaw, PAC-NeRF, PhysGaussian). It also guarantees exact contact non-penetration and friction behaviour from Bardenhagen, which is the regime where learned models fail. Recommended changes:
  1. Feed each per-body CNN context channels for the other fields and obstacles (mass/occupancy or SDF, and the normal from Bardenhagen's mass-gradient), even though contact is resolved outside. This avoids the MeshGraphNets "disconnected" blind spot and the distribution shift.
  2. Train with contact in the loop: unroll K ≥ 2–4 macro-steps of [CNN per body, then Bardenhagen, then G2P/P2G], with gradients flowing through the analytic contact step. This mirrors NeuralMPM unrolling and Solver-in-the-Loop. Training on isolated-body data and composing at inference is the riskiest option.
  3. Add a small amount of input noise if unrolling is short. Weight the loss near contact nodes, where Um et al. saw the largest guess errors.
  4. In hybrid mode, train the guess with a residual or solver-aware loss and expect roughly 35–76% fewer iterations (Poisson analogue). Fall back to the full solver when the post-guess residual exceeds a threshold, e.g. on impact frames.
  5. Make the network predict a correction or Δv over an explicit/linearized predictor rather than raw v. This matches GNS predicting accelerations and NeuralMPM predicting velocities with integration outside.
- Main risks: stability at impacts (unseen high-velocity contact states), and splitting error between the per-body BE solve and the post-hoc contact projection at 8x dt. A fully coupled multi-field BE solve would avoid the latter, but the surrogate cannot fix it.

### Gaps
- No literature was found that quantifies learned-surrogate stability specifically at impact events in MPM.
- No study was found of learned MPM surrogates for snow (elastoplastic, Stomakhin-style) materials. All MPM-trained learned simulators found use water, sand, goop and granular flows.
