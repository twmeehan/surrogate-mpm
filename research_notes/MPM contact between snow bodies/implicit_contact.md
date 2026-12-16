# Contact with implicit time integration in MPM (2013–2026)

Context: CUDA snow MPM; matrix-free linearised backward Euler (conjugate residuals) at 8x the explicit dt; yield-aware stiffness; Bardenhagen multi-velocity contact applied as an operator split (on v* before the solve and again after it, with each body's field solved independently). Observed: (a) the 8x implicit two-snowball collision spreads much more than explicit; (b) freezing contact nodes as Dirichlet inside the solve blew up within one frame; (c) restitution differs between implicit and explicit.

Primary PDFs were downloaded and read as full text where possible: Stomakhin 2013, Gast 2015, HOT 2020, Silly Rubber 2019, ECI 2022, BFEMP 2021/22, Bird 2024/25, and Ménager & Carpentier 2026. Zong 2024 was read from the arXiv HTML. The other items come from abstracts or search snippets and are flagged as such.

## Q1. Stomakhin et al. 2013: semi-implicit solve and colliders

### Takeaway
Stomakhin applies grid collisions to v* before the linear solve and treats the colliding nodes as constrained DOFs that are projected out of the solve. It then collides particle velocities again just before advection. All collisions are against level-set bodies with a known velocity v_co, so the constraint value is known and fixed. Snowball–snowball contact gets no special treatment: it falls out of the single shared grid velocity field. There is no multi-velocity contact.

### Cited Findings
- The algorithm order is: (3) compute grid forces; (4) v* = v^n + Δt m^-1 f^n; (5) grid-based body collisions on v*; (6) solve the linear system Eq. (9) (for explicit, v^{n+1} = v*); (7–8) update F and particle velocities (PIC/FLIP with α = 0.95); (9) particle-based body collisions on v_p^{n+1}; (10) advect x_p += Δt v_p — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Quote: "We process collisions against collision bodies twice each time step. The first time is on the grid velocity v* immediately after forces are applied... In the case of semi-implicit integration, this contributes to the right hand side of the linear system, and degrees of freedom corresponding to the colliding grid nodes are projected out during the solve. We apply collisions once more to particle velocities v_p^{n+1} just before updating positions..." — [Stomakhin 2013 §8](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- "All of our collisions are inelastic." Collision rule: v_rel = v − v_co. If v_n ≥ 0 (separating), nothing is done. If ‖v_t‖ ≤ −μ v_n, then v_rel' = 0 (stick). Otherwise v_rel' = v_t + μ v_n v_t/‖v_t‖. Sticky surfaces set v_rel' = 0 unconditionally — [Stomakhin 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- The semi-implicit update is (I + βΔt² m_i^-1 ∂²Φ/∂x̂_i∂x̂_j) v_j^{n+1} = v_i*, with the Hessian evaluated at the start-of-step configuration x̂(0). The system is solved by conjugate residual: "only 10-30 iterations were necessary with no preconditioning" — [Stomakhin 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Time steps: explicit "would often require Δt ≃ 10^-5"; semi-implicit allows "Δt ≃ 0.5 × 10^-3 for all of the examples" — [Stomakhin 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- MPM "implicitly handle[s] self-collision and fracture with the use of the background Eulerian grid" — [Stomakhin 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)

### Inferences
- Stomakhin's projection works because every projected node has a known, external target velocity (v_co, or a friction-modified v) that does not depend on the solve's unknowns. In a two-body contact the "correct" node velocity, Bardenhagen's centre-of-mass velocity, does depend on the unknowns. Freezing it at the pre-solve v* value imposes a stale, inconsistent constraint (see Q5).
- The original snowball-collision results were made with one shared field, so they implicitly assume no-slip, sticky contact between snow bodies. Adding a multi-field split makes the user's setup different from the method it is based on.

### Gaps
- The companion technical report (Hessian details) was not consulted.

## Q2. Optimization-based implicit MPM (Gast 2015, Silly Rubber 2019, HOT 2020, ECI 2022)

### Takeaway
Gast 2015 explicitly argues that handling collisions as a separate step "works well for small time steps, but it causes problems when used with large time steps". It moves collisions into the solve as constraints or penalties and uses adaptive Δt with CFL 0.6. Silly Rubber and HOT project collider nodes out of the solve. HOT lags plasticity (return mapping once per step), while Silly Rubber and ECI put plasticity inside the implicit solve. ECI shows that lagged ("semi-implicit") plasticity makes material too elastic and resistant compared with explicit.

### Cited Findings
**Gast, Schroeder, Stomakhin, Jiang, Teran, "Optimization Integrator for Large Time Steps", IEEE TVCG 21(10), 2015**
- On operator-split collisions: "The simplest approach to handling collisions is to process them as a separate step in the time integration scheme. This works well for small time steps, but it causes problems when used with large time steps... Such arrangement often leads to the collision step flattening objects to remove penetration and the elastic solver restoring the flattened geometry by pushing it into the colliding object. To get around this problem, the backward Euler solver needs to be aware of collisions." — [Gast et al. 2015 §5](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- There are three collision types. (1) Constraint collisions against analytic level sets: φ_b(x_p) ≥ 0, with a projection P(x) = x − φ∇φ inside the line search ("curved" line search). (2) Penalty collisions against non-analytic bodies, with energy Φ = kφ³ when φ < 0. (3) Penalty self-collisions via point–tet inclusion. Friction is applied after the Newton solve, using the collision force as the normal force (Coulomb clamp max(1 − μΔt f_n/(m‖v_t‖), 0)) — [Gast 2015](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- MPM version: minimise E(v) = Σ ½ m_i‖v_i − v_i^n‖² + Φ(x_i^n + Δt v_i). "We treat body collisions using constraints in our optimization problem. We assume sticking collisions and let P(v_i) = 0 for all grid nodes i that lie inside a collision object. Note that we do not permit separation during optimization." Plasticity is "applied explicitly as in the original formulation" (that is, after the step) — [Gast 2015 §6.2](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- Particle positions use a backward-Euler update x_p^{n+1} = x_p^n + Δt v(x_p^{n+1}) with PIC velocities, solved by a per-particle Newton iteration with step halving. This replaces the particle-collision step and "it is not possible for particles to penetrate collision objects". The particle collision step "cause[s] bunching of particles at collision objects. These problems are exacerbated at larger time steps." Gast switched to quadratic B-splines for this — [Gast 2015 §6.3](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- CFL: "we limit our time step so that particles do not travel more than one grid spacing per time step... ν Δx/Δt ≥ max_p ‖v_p^n‖... We chose ν = 0.6." Preconditioner: diagonal L_ii = Σ_p diag(m_p w_ip I + Δt² V_p⁰ H) at the rest configuration — [Gast 2015](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- In the two-snowball mid-air collision (Fig. 16), Δt was adaptive: min 3.5e-4, average 1.6e-3 (vs 3.7e-5 / 1.7e-4 originally), a 2.7× speedup. Large steps raise the cost per step: "some of the potential gains from this are lost to an increased complexity per time step" — [Gast 2015 Fig. 18](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- Damping and behaviour change: backward Euler is "very stable but quite damped"; "constitutive models are often tuned to take into account the numerical damping. If the integrator is forced to simulate a portion of a simulation at a smaller time step, the dynamic behavior can change noticeably." Some Lagrangian self-collision examples "were run with smaller time steps sizes to avoid collision artifacts" — [Gast 2015 §7–8](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)

**Fang, Li, Gao, Jiang, "Silly Rubber", ACM TOG 38(4), 2019**
- Fully implicit on elasticity and inelasticity via ADMM / augmented Lagrangian ("drawing inspirations from return mapping"). Boundary conditions apply only to grid nodal velocities: "At the beginning of a time step, we first detect and record the grid nodes that are in contact with collision objects, and then ensure the initial guess of δv^{n+1} to satisfy the boundary condition. During each particle step, we project inside the CG solver to prevent any further changes in δv^{n+1}." — [Fang et al. 2019 §7.2](https://par.nsf.gov/servlets/purl/10108351)

**Wang, Li, Fang, Zhang, Gao, Tang, Kaufman, Jiang, "HOT", ACM TOG 39(3), 2020**
- "Since PN requires a potential energy to be defined for the timestepping, we lag the plasticity update, and only perform it once per time step so that our system stays integrable. This is unlike Charlton et al. [2017], Klár et al. [2016], and Fang et al. [2019], who handle plasticity fully implicitly." — [Wang et al. 2020](https://arxiv.org/pdf/1911.07913)
- "Dirichlet boundary conditions are then resolved at all levels by projection of the corresponding rows and columns of the system matrix and entries in the right-hand-side" — [HOT §4.1](https://arxiv.org/pdf/1911.07913)
- The solver is projected Newton / L-BFGS with a backtracking line search on E(Δv) = Σ ½ m‖Δv‖² + Φ(x^n + Δt(v^n + Δv)). The paper notes that standard Newton near the CFL limit "can make Newton method unstable and even explode", and that "a CFL number of 0.6 is often used" — [HOT](https://arxiv.org/pdf/1911.07913)
- HOT lists "Semi-implicit plasticity" as a limitation: "adding plasticity return mapping as a constraint within HOT's stable implicit time-step optimization is an exciting and challenging future direction" — [HOT §8](https://arxiv.org/pdf/1911.07913)

**Li, Li, Jiang, "Energetically Consistent Inelasticity for Optimization Time Integration" (ECI), ACM TOG 41(4) 52, 2022**
- On the common heuristic: "directly replace the grid update step in the explicit MPM simulation with implicit time integration without plasticity and only conduct return mappings at the end of the time steps... the semi-implicit method can lead to severe artifacts... the forces provided by the stresses outside the yield surface make the continuum behave more like a purely elastic body... overestimates the material's resistance to tensile deformation." ECI uses explicit MPM as ground truth (IoU of grid mass) and shows smaller error — [Li et al. 2022](https://par.nsf.gov/servlets/purl/10358324)
- The lagged treatment "results in unnoticeable visual artifacts for certain material models such as the heuristic snow plasticity in Stomakhin et al. [2013] but significant errors such as excessive artificial cohesion for others" — [ECI](https://par.nsf.gov/servlets/purl/10358324)
- ECI integrates plasticity implicitly through an augmented strain energy and demonstrates snow (a Drucker–Prager-with-cohesion snowball hitting a dragon) — [ECI](https://par.nsf.gov/servlets/purl/10358324)

### Inferences
- Gast's "flattening then the solver pushes back" description matches what the user sees. When contact correction is a separate step around a stiff implicit solve at a large Δt, the solve does not know about the contact. The bodies interpenetrate and deform inside the solve, and the post-correction then removes only the relative normal velocity, so deformation that has already happened stays. This is one plausible cause of the extra spreading.
- Yield-aware stiffness only partially addresses ECI's point. If the return mapping is still lagged, the implicit stresses can exceed the yield surface during the step. ECI reports this makes material behave more elastic, not more spread out, so it may not explain the extra spreading. It does mean implicit and explicit results will differ systematically.

### Gaps
- Silly Rubber's treatment of body–body contact beyond collider projection was not found; it appears to rely on the shared grid.
- No paper here applies Bardenhagen multi-velocity contact inside an optimization integrator.

## Q3. Barrier / IPC / convex contact with implicit MPM

### Takeaway
The graphics line (BFEMP, Dynamic Duo, convex MPM-rigid, the Ménager NCP) all put contact inside the implicit step. Either a barrier energy goes into the minimised incremental potential (with a CCD-filtered line search), or contact impulses are solved through the implicit admittance A^-1 (Delassus G = H A^-1 Hᵀ), not M^-1. No verified paper applies IPC barriers to MPM–MPM (snow–snow) contact; MPM–MPM contact is still left to the shared grid in these works.

### Cited Findings
- **BFEMP** (Xuan Li, Yu Fang, Minchen Li, Chenfanfu Jiang; CMAME 2022, doi 10.1016/j.cma.2021.114350; arXiv 2108.03349): "The fully implicit time integration of the coupled system is recast into a barrier-augmented unconstrained nonlinear optimization problem." Unknowns stay on grid nodes. Particles are embedded, so the barrier gradient is chain-ruled to nodes: ∂B/∂x_M = Σ_q (∂x_q/∂x_M)ᵀ ∂B/∂x_q, with ∂x_q/∂x_M = w_iq — [Li et al. BFEMP](https://arxiv.org/pdf/2108.03349)
- BFEMP barrier: b(d, d̂) = −κ(d/d̂ − 1)² ln(d/d̂) for 0 < d < d̂, and 0 otherwise. Particle weight ω_q ≈ the cross-section area of a sphere of volume V_q⁰. The objective is min ½‖x − x̂‖²_M + 2αβΔt²(Ψ(x) + B(x)). An interior-point filter line search with CCD keeps iterates feasible: the initial step = 0.9× the largest step giving zero distance or det F = 0. Friction is lagged (IPC-style) and alternated with the solve — [BFEMP](https://arxiv.org/pdf/2108.03349)
- BFEMP parameter advice: "setting κ several orders of magnitude smaller than the average elasticity stiffness of the objects in the simulation can provide efficient convergence". The colliding-rings example used d̂ = 1e-2 m, κ = 1e7 Pa, E = 1e8 Pa, h = 0.1 m, Δt = 2e-4 s, with "the Newmark time integrator... To minimize numerical dissipation" — [BFEMP §5–6](https://arxiv.org/pdf/2108.03349)
- BFEMP on implicit contact in general: "Imposing frictional contact between FEM and MPM within implicit time integration is challenging because the associated inequality constraints that need to be simultaneously enforced while solving the nonlinear system of equations are also nonlinear and non-smooth." It notes grid-based MPM contact gives "the strict nonslip condition between contacting interfaces" — [BFEMP §1](https://arxiv.org/pdf/2108.03349)
- BFEMP's own limitation: particles represent volume, so "there is in fact a small portion of overlap between FEM and MPM domains even when there is no interpenetration" — [BFEMP](https://arxiv.org/pdf/2108.03349)
- **A Dynamic Duo of Finite Elements and Material Points** (Xuan Li et al., SIGGRAPH 2024): uses IPC for FEM–MPM contact with asynchronous time splitting. MPM particles are treated as spheres of radius r, "excluding self-contact" (from search snippet; full text not read) — [ACM DL](https://dl.acm.org/doi/fullHtml/10.1145/3641519.3657449)
- **Zong, Jiang, Han, "A Convex Formulation of Frictional Contact for the Material Point Method and Rigid Bodies"** (arXiv 2403.13783, 2024): a two-stage step that first solves free velocities v*, then solves min ½‖v − v*‖²_A + ℓ_c(v_c) with A(v − v*) = Jγ, where A is the SPD Hessian of the MPM energy at v* (SAP solver, Drake). Contact impulses and elastic forces "are treated implicitly, which is crucial for stability". Contact points are one per particle overlapping rigid geometry. "We do not sample contact points between deformable bodies" (MPM–MPM is left to the grid). The return mapping "is lagged and only performed... at the end of the time step". Default Δt = 0.01 s — [Zong et al. 2024](https://arxiv.org/html/2403.13783v3). Follow-up with GPU async coupling: [Yu et al. 2025](https://arxiv.org/html/2503.05046v2)
- **Ménager & Carpentier, "A Nonlinear Complementarity Formulation of Frictional Contact for Implicit Material Point Method"** (arXiv 2602.02038, 2026): "we maintain one MPM grid per object, with a shared origin and spacing". Free step v_free = v^n + A^-1 b. Contact NCP (Signorini–Coulomb with De Saxcé correction) is solved by ADMM with Delassus G = H_c A^-1 H_cᵀ. Correction: v^{n+1} = v_free + A^-1 H_cᵀ λ_c. "Through G, all contacts are coupled by the shared admittance matrix and resolved simultaneously", and "the Delassus contains cross-terms that couple objects through shared contacts" — [Ménager & Carpentier 2026](https://arxiv.org/pdf/2602.02038)
- Ménager ablation: grid-node "nodal contact projection" (classic multi-mesh MPM contact) gives about 8× higher error on a stick-slip benchmark than the global NCP. Implicit is penetration-free for Δt ∈ {1e-4, 1e-3, 1e-2}, while explicit inverts at 1e-2. Grid-node contact detection "is robust, but intrinsically diffuse at the cell scale" — [Ménager 2026](https://arxiv.org/pdf/2602.02038)
- **Chen et al., "A Unified Newton Barrier Method for Multibody Dynamics"**, ACM TOG 41(4) 66, 2022: rigid plus deformable plus articulation in one barrier-augmented variational integrator. It is not MPM-specific — [NSF PAR](https://par.nsf.gov/biblio/10346660)
- IPC basics, as summarised in BFEMP: IPC "formulates the contact problem during time stepping as minimizing a potential energy inside the manifold of interpenetration-free displacement trajectories", using a smoothly clamped log barrier and CCD-filtered line search, so feasibility holds at any Δt — [BFEMP §1, §4](https://arxiv.org/pdf/2108.03349)

### Inferences
- Applied to the user's code: a Bardenhagen correction after the solve is the "nodal contact projection" with an M^-1 (lumped mass) admittance. In explicit MPM that is exact, because the grid update is v = v* + M^-1 f. In implicit MPM the velocity response to a contact impulse is A^-1 = (M + Δt²K)^-1, which spreads the impulse through the body's stiffness. A post-solve correction weighted only by mass alters contact-node velocities without the elastic response, so the next step's stresses see a kinked velocity field. Zong and Ménager both route contact through A^-1, which is the principled fix.
- "Contact must be inside the nonlinear solve" is the consensus position for large steps (Gast, BFEMP, Zong, Ménager). The exceptions are static, known-velocity colliders handled by projection, as in Stomakhin, Gast MPM, Silly Rubber and HOT.

### Gaps
- No verified 2022–2026 paper applies IPC/barrier contact to MPM–MPM (deformable–deformable MPM) contact; the search found none. The Dynamic Duo self-contact exclusion is from a search snippet only.
- The Zong IROS 2024 venue was not confirmed (arXiv only).

## Q4. Computational mechanics: implicit MPM with contact and boundaries

### Takeaway
Engineering implicit MPM mostly uses penalty or Lagrange-multiplier contact assembled into a monolithic Newton solve. It adapts the time step on non-convergence and reports penalty-stiffness and step-size sensitivities. Nonconforming-boundary methods (penalty, Lagrange multiplier, implicit boundary) need smaller increments when material approaches the boundary fast.

### Cited Findings
- **Chandra, Singer, Teschemacher, Wüchner, Larese**, "Nonconforming Dirichlet boundary conditions in implicit material point method by means of penalty augmentation", *Acta Geotechnica* (2021; DOI 10.1007/s11440-020-01123-3). Penalty terms act through boundary particles that can move with or independently of the material — [Springer](https://link.springer.com/article/10.1007/s11440-020-01123-3)
- BFEMP's summary of that line of work: "the method requires smaller time increments for problems with high relative velocity towards the boundary, as otherwise, the boundary enforcement will be too late, and the incoming material points may penetrate the nonconforming boundary surfaces" — [BFEMP §1](https://arxiv.org/pdf/2108.03349)
- Lagrange-multiplier variant: Teschemacher, Larese, Wüchner, Bletzinger, *Computational Mechanics* 2023 (DOI 10.1007/s00466-023-02412-w), with one constant multiplier per constrained element (search snippet) — [Springer](https://link.springer.com/10.1007/s00466-023-02412-w). A 2025 direct-elimination approach exists (DOI 10.1007/s00466-025-02663-9) (search snippet) — [Springer](https://link.springer.com/article/10.1007/s00466-025-02663-9)
- **Bird, Pretti, Coombs, Augarde et al.**, "A dynamic implicit 3D material point-to-rigid body contact approach for large deformation analysis", IJNME 2025 (arXiv 2412.01565, Durham / AMPLE group). It uses penalty normal and tangential contact in a monolithic implicit Newton solve and states that the implicit approach permits large time steps. Stress converges to the analytical solution as the penalty → ∞ — [Bird et al.](https://arxiv.org/pdf/2412.01565)
- Bird: after each step the GIMP domain reset creates a "large, purely numerical, increase in the gap function... a significant unrealistic normal contact force can exist... often results in non-convergence... the solver will continue to fail regardless of the time step size". They fix it with an energy-minimisation domain update. The penalties used were 50E_p (normal) and 25E_p (tangential), scaled per contacting particle's modulus, "without making the non-linear solver unstable through an excessively high penalty". If a step fails, Δt is halved until it converges, then reset — [Bird et al.](https://arxiv.org/pdf/2412.01565)
- **Nakamura, Matsumura, Mizutani**, "Particle-to-surface frictional contact algorithm for material point method using weighted least squares", *Computers and Geotechnics* 134 (2021) 104069. It is penalty-based. Its criticism of multi-velocity grid contact is that it needs extra handling to prevent early (false) contact and to enforce impenetrability (search snippet). BFEMP describes it as a soft penalty method that needs stiffness tuning. Whether it is implicit was not verified — [record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_journals_2539557783); [BFEMP](https://arxiv.org/pdf/2108.03349)
- Penalty vs Lagrange trade-off: penalty parameters must be tuned to balance overlap against ill-conditioning of the tangent stiffness. Lagrange multipliers are exact but add unknowns (ILS-MPM, CMAME 2020, search snippet) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0045782520303534)

### Inferences
- Engineering practice combines contact inside the Newton solve, penalty ≈ O(10–100)×E, and step-halving on non-convergence. This is consistent with the graphics findings.

### Gaps
- Not verified (full texts not retrieved): Guilkey & Weiss 2003 implicit MPM contact details; Charlton/Coombs/Augarde AMPLE contact (AMPLE is understood to be quasi-static implicit, unverified); Cortis et al. 2018 implicit boundary method / Nitsche (mentioned only as the "implicit boundary method of Cortis et al." in search results, no detail); any implicit version of Bardenhagen multi-velocity contact; and "Taylor least squares" MPM. The Tsinghua "frictional contact algorithm for implicit MPM" (augmented Lagrangian on grid) could not be retrieved; the link pointed to a lab homepage.

## Q5. Failure modes: Dirichlet freezing, restitution, penetration, CFL

### Takeaway
The literature directly documents three effects: post-process collisions misbehave at large Δt (Gast); backward Euler dissipates energy at large Δt (Gast); and late boundary enforcement lets fast material penetrate (Chandra et al., via BFEMP). Robust implementations project constrained DOFs symmetrically (rows, columns and RHS) with a consistent initial guess, and only for nodes whose target velocity is known (HOT, Silly Rubber). The blow-up from freezing body–body contact nodes is the user's own observation; the explanations given for it here are inferences.

### Cited Findings
- Post-process collisions at large Δt flatten objects, and the solver then pushes them back into the collider. A post-process ground collision at Δt = 1/24 s "leads to inversion during recovery from the collision" — [Gast 2015 §5, Fig. 10](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- Gast's constrained MPM nodes are sticky, and "we do not permit separation during optimization". Separation is handled only outside the solve — [Gast 2015 §6.2](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- Correct projection: rows, columns and RHS are projected (HOT), and the initial guess must already satisfy the BC, with projection inside CG (Silly Rubber) — [HOT](https://arxiv.org/pdf/1911.07913); [Silly Rubber](https://par.nsf.gov/servlets/purl/10108351)
- Backward Euler is "very stable but quite damped"; second-order alternatives (trapezoid, BDF-2) reduce damping — [Gast 2015 §8](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf). BFEMP used Newmark "to minimize numerical dissipation" in its collision test — [BFEMP](https://arxiv.org/pdf/2108.03349)
- Late enforcement and penetration at high approach velocity — [BFEMP citing Chandra et al.](https://arxiv.org/pdf/2108.03349)
- Gast: "Taking a large time step size can actually be slower than taking a smaller one". Newton-type implicit MPM near the CFL limit "can... explode" without globalisation (line search) — [Gast 2015](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf); [HOT](https://arxiv.org/pdf/1911.07913)
- Bird: a contact-gap discontinuity between steps causes non-convergence regardless of Δt — [Bird et al.](https://arxiv.org/pdf/2412.01565)

### Inferences (not directly verified in the literature; reasoned from the above)
- **Why freezing contact nodes blew up.**
  - (i) The frozen value (Bardenhagen CoM velocity from v*) is stale. Each body's elastic response during the solve wants a different velocity at those nodes. With Δt²K large at 8× Δt, the jump between frozen and free neighbouring nodes generates very large strain increments, and so large F and stress at the next step.
  - (ii) If only rows are zeroed and not columns, or the RHS/initial guess is not projected, the operator becomes non-symmetric or inconsistent. Conjugate residuals then diverge or return garbage.
  - (iii) Freezing forbids separation inside the step, as Gast notes, so separating bodies are glued and then released impulsively.
  - (iv) With per-body fields, the frozen nodes impose a one-sided Dirichlet condition on each body separately, with no reaction coupling between them. Momentum is not conserved inside the solve.
- **Why spreading differs.** Possible causes, singly or combined: post-split flattening (Gast); penetration per step at 8× Δt approaching or exceeding the cell size, so contact is detected late and the correction is large; lagged plasticity (ECI); and a different effective contact law. Multi-field contact allows sliding, while the explicit reference may effectively be no-slip if it used a single field.
- **Why restitution differs.** Backward Euler damping grows with Δt (Gast). A post-solve contact projection that zeroes approaching normal velocity is perfectly inelastic per application, and at 8× Δt the number of applications per impact changes. Implicit stiffness also stores and returns elastic energy differently. Bardenhagen restitution logic tuned for explicit Δt will not carry over.

### Gaps
- No paper was found that specifically analyses Dirichlet-freezing of multi-velocity contact nodes inside a Krylov solve.
- A quantitative "contact CFL" was not found beyond the general rule that particles move less than one cell per step (Gast ν = 0.6).

## Q6. Practical recommendations

### Takeaway
In order of increasing effort:
1. Adaptive Δt with CFL ν ≈ 0.6 on max particle speed, plus reduced or substepped Δt during impacts.
2. A single shared field for snow–snow contact inside the implicit solve, when no-slip is acceptable (Stomakhin/Gast practice).
3. A penalty or barrier contact energy on particles inside the solve, with line search and CCD-style step limiting.
4. A two-stage "free solve, then contact impulses through A^-1" (Zong/Ménager), which is the principled way to keep Bardenhagen-like per-body fields with large steps.

### Cited Findings
- CFL-adaptive Δt: ν Δx/Δt ≥ max_p‖v_p‖ with ν = 0.6. Two-snowball runs used adaptive Δt down to 3.5e-4 — [Gast 2015](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf). "A particle cannot travel more than one grid cell per time step while, in practice, a CFL number of 0.6 is often used" — [HOT](https://arxiv.org/pdf/1911.07913)
- Step-halving on non-convergence, then reset to the nominal step — [Bird et al.](https://arxiv.org/pdf/2412.01565)
- Penalty stiffness: Gast uses a cubic penalty kφ³ (smooth Hessian, with exact level-set derivatives) — [Gast 2015](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf). Bird uses 25–50× the local Young's modulus — [Bird](https://arxiv.org/pdf/2412.01565). For barriers, set κ a few orders of magnitude below the elastic stiffness and d̂ around 0.1 h (1e-2 m with h = 0.1 m) — [BFEMP](https://arxiv.org/pdf/2108.03349)
- Line search with a feasibility filter (0.9× of the first contact or det F = 0 step) — [BFEMP](https://arxiv.org/pdf/2108.03349)
- Contact correction through the implicit admittance: v^{n+1} = v_free + A^-1 Hᵀλ, with Delassus G = H A^-1 Hᵀ and one grid per object — [Ménager & Carpentier 2026](https://arxiv.org/pdf/2602.02038); [Zong et al. 2024](https://arxiv.org/html/2403.13783v3)
- A backward-Euler particle position update (x = x^n + Δt v(x)) avoids particle-level collision bunching at large Δt — [Gast 2015 §6.3](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf)
- Preconditioning: diagonal rest-state stiffness plus mass (Gast); Jacobi-PCG baseline and Galerkin multigrid with projected Dirichlet rows/columns (HOT) — [Gast](https://www.cs.ucr.edu/~craigs/papers/2015-optimization/paper.pdf); [HOT](https://arxiv.org/pdf/1911.07913)
- A temporally adaptive MPM with regional time stepping exists (Fang, Hu, Hu, Jiang, CGF 2018, cited in HOT); details not read — [HOT references](https://arxiv.org/pdf/1911.07913)

### Inferences (design suggestions for a matrix-free CUDA CR solver)
- **Cheapest fix.** Drop the per-body independent solve. Do one coupled solve on the combined field: summed mass and momentum, so contact nodes are shared. Then apply Bardenhagen only as a post-solve separation or slip correction for nodes where the bodies are separating. At large Δt this reproduces the Stomakhin/Gast no-slip behaviour without stale constraints.
- **If per-body fields must be solved implicitly.**
  - Stack both bodies' DOFs into one CR system. Add the contact coupling inside the operator: a penalty on the normal relative velocity at shared nodes, k(n·(v_A − v_B)) projected onto n with an active set fixed from v*. This is symmetric and SPD-compatible.
  - Or use an approximate two-stage scheme: solve free; compute λ at contact nodes with G ≈ H A^-1 Hᵀ; apply v += A^-1 Hᵀλ (one or more extra CR solves).
  - Either way, project symmetrically (rows, columns, RHS) and start from a feasible initial guess.
- **Restitution.** Compare at matched Δt, or treat the implicit restitution parameter as Δt-dependent. Consider trapezoid, BDF-2 or Newmark to reduce damping (Gast, BFEMP).
- **Impact detection for substepping.** Trigger substeps (or reduced Δt) whenever contact nodes are active and the relative normal speed × Δt > ~0.5 h. This is a heuristic derived from the CFL rule above, not from a cited source.

### Gaps
- Taichi or other open-source GPU implicit-MPM contact code and docs were not reviewed.
- No published GPU matrix-free implementation of implicit multi-velocity (Bardenhagen) contact was found.
