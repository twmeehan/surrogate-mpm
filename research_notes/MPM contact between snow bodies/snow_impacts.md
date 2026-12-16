# Snow-on-snow impacts in MPM: where rebound, fragmentation and spray come from (2013–2026)

Scope note: the earlier report `/home/timothy/Repos/MPM/reports/Bifrost MPM snow solver.md` already covers Bifrost ports (firmness, cohesion, hardening, dry-snow state), the Stomakhin 2013 parameter table and Figure 8, collider velocity filters, and the SideFX snowplow tutorial. Those are not repeated here except where needed.

## 1. Stomakhin et al. 2013: snow-snow collision demos, parameters, contact handling

### Takeaway
Disney's paper did include snowball-on-snowball collisions ("Double smash: Snowballs collide and shatter") and snowball-on-wall smashes, all on one shared background grid with no special snow-snow contact; fracture and the "sticky" packing effect are attributed entirely to the constitutive model (compressibility, plasticity, hardening) plus per-particle stiffness noise. No rebound between snow bodies is claimed anywhere; the only collision treatment is against level-set colliders, and it is explicitly inelastic.

### Cited Findings
- Figure 3 is titled "Double smash. Snowballs collide and shatter"; Figure 2 "Snowball smash" shows a snowball hitting a wall "with sticky (bottom) and non-sticky (top) collisions"; Figure 4 "Snowball drop. A basic snowball hitting the ground." — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Table 3 resolutions: Snowball drop 3.0e5 particles on 600×300×600; Snowball smash 3.0e5 on 200×240×600; Double smash 6.0e5 on 800×300×800 — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Self-contact is left to the grid: the hybrid method uses "a regular Cartesian grid to automate treatment of self-collision and fracture"; "MPMs implicitly handle self-collision and fracture with the use of the background Eulerian grid" — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Results section attributes the behaviour to the material model: "Our constitutive model's combination of compressibility, plasticity and hardening automatically handles fracture and packing snow's characteristic sticky effect... Snow's sticky effect is produced when originally disparate pieces of snow are compressed together" (growing snowball clobbering a snowman) — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Heterogeneity is the only explicit "fragmentation" device: "the snowballs were made harder and heavier on the outside with stiffness varied with a noise pattern to get chunky fracture. This mimics our experiments with snowballs in the real world." No amplitudes given — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Body collisions (against level-set objects only) are applied on grid velocities and again on particle velocities; "All of our collisions are inelastic"; no correction if separating (v_n ≥ 0); stick if ‖v_t‖ ≤ −μ v_n, else dynamic Coulomb friction; plus an unconditional "sticky" mode (v_rel' = 0) for vertical/overhanging surfaces — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Transfer: v = (1−α)v_PIC + α v_FLIP, "We typically used α = 0.95"; semi-implicit Δt ≈ 0.5e-3 s vs explicit ≈ 1e-5 s; 4–10 particles per cell for initially packed snow — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Hardening law μ(F_P)=μ0 e^{ξ(1−J_P)}, λ likewise; singular values clamped to [1−θc, 1+θs]; reference values θc = 2.5e-2, θs = 7.5e-3 (and ξ = 10, E0 = 1.4e5 Pa, ν = 0.2, ρ0 = 400 kg/m³ per the paper's "useful starting point" table, summarised in the earlier Bifrost report). Intuition: "θc and θs determine when the material starts breaking (larger = chunky, smaller = powdery)" — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Stated limitations: parameters "tuned by hand"; "We also neglect interactions with the air, which are important for powder snow" — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)

### Inferences
- In Stomakhin's model, separation after impact can only come from the softening term: once J_P > 1, e^{ξ(1−J_P)} drops (with ξ = 10, J_P = 1.1 gives ~0.37× stiffness; with our ξ = 30 it gives ~0.05×). There is no tensile-strength cutoff or zero-stress state, so softened snow still carries some tension and the shared grid averages velocities of touching material — i.e. head-on snowballs on one grid will tend to weld unless the contact zone is driven well into tensile plastic flow. "Collide and shatter" in Figure 3 is therefore shatter by plastic softening, not rebound.
- Our parameters (θc 1.4e-2, θs 5e-3, ξ 30) are both smaller-yield and more brittle than the reference; per the paper's own intuition table this pushes toward "powdery/brittle", which is consistent with crush-and-absorb rather than chunky rebound.
- The paper's semi-implicit integrator and α = 0.95 are what produced its demos; with explicit integration and FLIP 0.95 our configuration matches its transfer choice, so the difference is unlikely to be the transfer scheme.

### Gaps
- The paper gives no per-demo parameter values for the Double smash or Snowball smash, and no video annotation of whether any fragments bounce off each other; I did not view the supplementary video.
- Wall friction μ is not given.

## 2. Gaume 2018 (Cohesive Cam-Clay), Li/Gaume 2020 flow regimes, Wolper 2019 CD-MPM (NACC), Wolper 2020 AnisoMPM: tension, cohesion, and how fragments separate

### Takeaway
In the whole Cam-Clay line (Gaume 2018 → Li 2020 → Wolper 2019), fracture, granulation and fragment separation come from the material model: a cohesive ellipse with tensile strength βp0 that shrinks (softens) under plastic dilation, so fractured material reaches near-zero tensile strength and is then purely frictional. None of these papers uses multi-field grid contact; CD-MPM explicitly acknowledges residual "interpolation induced stickiness" as a limitation of single-field MPM. DFG/field-gradient partitioning (Homel & Herbold 2017) is cited in CD-MPM/AnisoMPM related work but not used.

### Cited Findings
**Gaume et al. 2018, Nature Communications (CCC):**
- Yield surface y(p,q) = q²(1+2β) + M²(p+βp0)(p−p0); "β is the ratio between tensile and compressive strength and represents cohesion, M is the slope of the CSL and characterizes the friction... ξ is the hardening coefficient and characterizes the brittleness" — [Gaume et al. 2018 (PMC full text)](https://europepmc.org/article/PMC/PMC6076253) / [Nature Comms](https://www.nature.com/articles/s41467-018-05181-w)
- Motivation: MCC "is originally cohesionless and does not exhibit any stress under extension, similar to dry sand. Hence, cohesion was added to the yield function by shifting the MCC model along the p-axis" — [Gaume et al. 2018](https://europepmc.org/article/PMC/PMC6076253)
- Hardening p0 = K sinh(ξ max(−ε_V^P, 0)), ε_V^P = log det F_P; under dilation "the yield surface shrinks which allows the snow to fracture in tension". Weak layer uses an extra softening variable with factor α so p0 falls even under compression until complete softening, "after which the classical hardening law is used with β = 0" (i.e. fully broken material becomes cohesionless) — [Gaume et al. 2018](https://europepmc.org/article/PMC/PMC6076253)
- Table 2 (slab, three experiments): ρ = 279/255/159 kg/m³; E = 12/8.5/2 MPa; ν = 0.3; p0_ini = 93/75/24 kPa; β = 0.05; M = 0.5; ξ = 30. Weak layer: ρ = 100, E = 1 MPa, p0_ini = 11/22/4 kPa, β = 0.2, M = 0.5, ξ = 0.25/0.07/0.05, softening α = 15/250/5. "p0_ini was chosen 20 times larger than the tensile strength leading to β = 0.05"; slab tensile strength βp0 from density-based lab data — [Gaume et al. 2018](https://europepmc.org/article/PMC/PMC6076253)
- Softening is regularised against mesh dependence by scaling α with dx — [Gaume et al. 2018](https://europepmc.org/article/PMC/PMC6076253)
- Transfer is a FLIP generalisation for solids — [Gaume et al. 2018](https://europepmc.org/article/PMC/PMC6076253)

**Li, Sovilla, Jiang, Gaume 2020, The Cryosphere (CCC avalanche regimes):**
- Same CCC; "βp0 is the isotropic tensile strength, where β reflects the cohesion"; when ε_V^P increases p0 "decreases, resulting in softening and allowing fracture"; APIC transfer — [Li et al. 2020](https://tc.copernicus.org/articles/14/3381/2020/tc-14-3381-2020.pdf)
- Base snow: ρ = 250 kg/m³, E = 3 MPa, ν = 0.3; sweeps M ∈ {0.1, 0.5, 1.0, 1.5}, β ∈ {0, 0.3, 0.6, 1.0}, ξ ∈ {0.1, 0.5, 1, 10}, p0_ini ∈ {3, 12, 21, 30} kPa — [Li et al. 2020](https://tc.copernicus.org/articles/14/3381/2020/tc-14-3381-2020.pdf)
- Table 2 regimes (M, β, ξ, p0_ini kPa, βp0 kPa): cold dense (fluid-like) 0.1, 0, 1, 3, 0; warm shear (granules form) 1.5, 0.3, 10, 30, 9; warm plug 0.5, 1, 0.1, 12, 12; sliding slab 1.5, 1, 1, 21, 21. "the tensile strength βp0ini and Mβ consistently increase from the cold dense to the sliding slab flow regimes" — [Li et al. 2020](https://tc.copernicus.org/articles/14/3381/2020/tc-14-3381-2020.pdf)
- Granules/clumps emerge from the constitutive law alone: the warm shear flow's cohesion "helps the formation of the granules"; a transitional flow with surges and small granules used Mβ = 0.15 (M = 0.5, β = 0.3) — [Li et al. 2020](https://tc.copernicus.org/articles/14/3381/2020/tc-14-3381-2020.pdf)
- 3D follow-up: "relatively cohesionless snow is prone to produce a point release, while more cohesive snow tends to generate a fracture line"; granulation occurs near 0 °C — [Li et al. 2021, Landslides](https://infoscience.epfl.ch/record/287748/files/Li2021_Article_Three-dimensionalAndReal-scale.pdf)

**Wolper et al. 2019, CD-MPM (TOG/SIGGRAPH):**
- NACC adopts the CCC surface with a non-associated (volume-preserving) flow rule: CCC/MCC "are associated flow rules and neither are volume preserving", NACC enforces J_P,n+1 = J_P,tr to avoid "the volume gain inherent to CCC" (Fig. 17, sand column) — [Wolper et al. 2019](https://par.nsf.gov/servlets/purl/10108350)
- Return mapping: if p_tr > p0 project to p0; if p_tr < −βp0 (tension beyond the cohesion tip) project to p = −βp0, q = 0; else solve for q. α tracks hardening; on the low-p side the surface softens, "allowing natural fracture"; shear also softens via a ray-from-centre construction, so "more intensive softening when the shearing happens quickly" — [Wolper et al. 2019](https://par.nsf.gov/servlets/purl/10108350)
- "NACC plasticity causes fracture to occur strictly through material softening and, as such, does not fully reduce tensile stress to zero, but instead allows fracture to occur at high stress" — [Wolper et al. 2019](https://par.nsf.gov/servlets/purl/10108350)
- Collision demo: Fig. 9 "Smashing Pumpkins. Two jack'o'lanterns collide using NACC plasticity to achieve complex, organic fractures and debris spread". Parameters (Table 1, as extracted from PDF text): pumpkin explicit, Δx = 7e-3, Δt = 5.64e-5, 1.02M particles, ρ = 2, E = 2000, ν = 0.39, NACC (α0, β, ξ, M) = (−0.04, 2, 3, 2.36). Cookie: (−0.01/−0.03, 0.5/1, 0.8/1, 2.36), E = 2e4/1000. M = 2.36 used throughout. Fig. 16: "α and β are shown to strongly control fracture behavior" — [Wolper et al. 2019](https://par.nsf.gov/servlets/purl/10108350)
- Contact limitation: "in many of our demos pieces of the material separate and come back together without actually reconnecting; however, at times there appears to be a stickiness to this interaction... this interpolation induced stickiness is unfortunately a known limitation of the MPM algorithm itself." Also "controlling/predicting the amount of debris" remains hard — [Wolper et al. 2019](https://par.nsf.gov/servlets/purl/10108350)
- PFF-MPM branch: degrades only the tensile energy, ĝ(c) = (1−r)c² + r with r = 0.001, "so that material separation is permitted along cracked regions" (colliding elastic "octocats", Fig. 7) — [Wolper et al. 2019](https://par.nsf.gov/servlets/purl/10108350)
- Implementation details/pseudocode for NACC are in the tech doc — [CD-MPM tech doc](https://mingg13.github.io/papers/2019_Fracture_tech_doc.pdf)

**Wolper et al. 2020, AnisoMPM:** uses anisotropic phase-field damage with elasticity degradation "to allow for material separation"; demos are fibrous (cheese, orange, meat). Field-gradient/damage-gradient partitioning (Homel & Herbold 2017) appears only in related work; no snow demo — [AnisoMPM](https://par.nsf.gov/servlets/purl/10180979)

**Homel & Herbold 2017 (engineering MPM, DFG):** "Contact and fracture in the material point method require grid-scale enrichment or partitioning of material into distinct velocity fields"; builds a damage field and uses its gradient to repartition material into contact pairs per node, with frictional self-contact, aimed at granular flow, compaction, fragmentation — [OSTI 1366949](https://www.osti.gov/biblio/1366949). A single-velocity-field variant exists — [Moutsanidis et al., OSTI 1484659](https://www.osti.gov/biblio/1484659)

### Inferences
- Across these works, "rebound" is never the mechanism for fragment separation; separation is achieved by driving the material to a cohesionless/zero-tensile-strength state (β→0 after full softening in Gaume; the tension tip −βp0 → 0 as p0 shrinks in CCC/NACC). Separated pieces then fly ballistically because they carry no tensile stress, and residual welding on the shared grid is accepted as an MPM artefact.
- Our earlier "crude Cam-Clay looked worse" and "shatter → foamy discs" results are consistent with the documented CCC volume-gain problem (associated flow under tension dilates material) that NACC was designed to remove; a volume-preserving (non-associated) return map is the published fix.
- Published CCC snow numbers are geotechnical-scale (E in MPa, p0 in tens of kPa, β 0.05–1, M 0.5–1.5, ξ ~1–30); the graphics NACC values (M = 2.36, β 0.5–2, ξ 0.8–3, α0 −0.01 to −0.04) are in non-physical units and would need rescaling.
- To get snowballs to separate instead of weld on a single grid, the published route is constitutive (tensile cap + softening to zero cohesion at the contact interface); the engineering route is multi-field/DFG contact. No graphics snow paper found does the latter.

### Gaps
- Gaume, van Herwijnen et al. 2019 (The Cryosphere, slope-scale release and flow) was not fetched; its parameters are not included here.
- Wolper's 2021 thesis (https://repository.upenn.edu/edissertations/4151) may discuss contact/DFG; not checked.
- Table 1 of CD-MPM was extracted from PDF text whose column order is partially scrambled; pumpkin and cookie rows were cross-checked but other rows (melon, crab) could be misaligned.

## 3. Later graphics snow / granular MPM work (2016–2026)

### Takeaway
After 2013, graphics MPM papers that touch snow treat it through the same cohesive frictional (Cam-Clay/Drucker–Prager-type) families; I found no 2020–2026 SIGGRAPH paper specifically about snowball impacts or snow-snow contact. The only 2026 item found is NVIDIA's Mixed MPM (snow avalanche fracture), which says nothing about contact between snow bodies.

### Cited Findings
- Gilles Daviet, "Mixed Material Point Methods", ACM TOG 45(4) art. 151, SIGGRAPH 2026: mixed MPM for "stiff elastoviscoplastic materials, up to the incompressible limit"; demo "Snow avalanche: fracture propagation in an elastoplastic snowpack"; ships in the Newton physics engine. No yield model or separation mechanism stated on the project page — [NVIDIA project page](https://research.nvidia.com/labs/prl/mixed_mpm/index.html)
- AnisoMPM lists prior graphics granular/snow MPM as Klár et al. 2016, Yue et al. 2018 and Stomakhin 2013 — [AnisoMPM](https://par.nsf.gov/servlets/purl/10180979)
- The Jiang/Teran sand-and-water paper (Pradhana Tampubolon et al. 2017) is the lineage source of a volume-correction term for Drucker–Prager projection — [PGKFTJM17](https://math.ucdavis.edu/~jteran/papers/PGKFTJM17.pdf) (cited via earlier report)

### Inferences
- Klár 2016 (Drucker–Prager sand) and Yue 2018 (hybrid grains) are granular, cohesionless models: separation there is trivially the zero-tension cone tip, which is the same mechanism Cam-Clay snow uses after full softening.

### Gaps
- I did not verify the contents of Klár 2016, Yue 2018, Gao 2018 "GPU optimization of MPM", or any "powder snow"/"snow with ice grains" paper; I could not confirm such a snow-specific SIGGRAPH 2020–2025 paper exists. Search returned none.
- Ding/Schreck/Wojtan work was not found in relation to snow.

## 4. Production tools: Houdini MPM, Bifrost, studios — contact between pieces and secondary spray

### Takeaway
Production tools do not provide snow-on-snow contact separate from the shared grid; Houdini's documented answer to spray/debris is a secondary POP simulation seeded where the MPM material stretches or moves fast, collided against the MPM SDF and rasterised back into the render density. Breakup in the primary sim is driven by material parameters (stiffness, critical compression/stretch), not contact.

### Cited Findings
- Houdini MPM Source "Chunky" preset covers "snow, soil, and concrete": "Passed a user defined threshold, these materials will accumulate plastic deformation as their new rest state", causing "a loss of volume and an increase in density" — [SideFX MPM Source](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html)
- Critical Compression/Stretch are limits on det F (J): "Increasing this values will make the material more bouncy"; decreasing "will make the material easily deformable with little bounce back or resistance". Compression Hardening "Increases the stiffness E of the material as it is being plastically compressed." No preset numeric values given on that page — [SideFX MPM Source](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html)
- Houdini "Phase" only "prevents points of different phases from being attracted to each other" and applies only with point-based surface tension (liquids) — it is not a snow contact mechanism — [SideFX MPM Source](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html); [Houdini 21 MPM what's new](https://www.sidefx.com/docs/houdini/news/21/mpm.html)
- Houdini rolling snowball example: snowball density raised to 900 and Stiffness to 28 "so the snowball keeps its shape"; lowering stiffness makes it break apart; secondary detail comes from `secondary_emission` (MPM Debris Source) → POP network using the MPM SDF as deforming collider → rasterised at the same voxel size as the main density — [SideFX MPM Configure Rolling Snowball](https://www.sidefx.com/docs/houdini/mpm/mpmconfigsnow.html)
- MPM Debris Source "detects material stretch and creates source points where the material is breaking to emit secondary simulations"; Houdini 21 also adds MPM Post-Fracture ("fracture the geometry exactly where things are breaking or bending") and per-voxel collider stickiness/friction — [Houdini 21 MPM what's new](https://www.sidefx.com/docs/houdini/news/21/mpm.html); [Sourcing debris](https://www.sidefx.com/docs/houdini/mpm/sourcingdebris.html)
- SideFX learning path lists "spray, clumps, and debris" as secondary effects layered after the MPM solve — [SideFX MPM learning path](https://www.sidefx.com/learn/learning-paths/visual-effects/mpm/)
- The legacy MPM Solver DOP has only ground/collider stickiness and friction; no inter-material contact parameter — [SideFX MPM Solver DOP](https://www.sidefx.com/docs/houdini/nodes/dop/mpmsolver.html)
- Bifrost: documented `detect_discontinuity` "duplicates voxels near small gaps or splits in the material, to allow for discontinuous motion" (a grid-level separation aid), plus a `collide_particles` toggle reported in 2025 docs — see earlier report citing [mpm_solver_settings 2024](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_mpm_solver_settings_html.html)

### Inferences
- Production "forward spray" on snow impacts is very likely mostly secondary particles (POP/debris), not primary MPM material; the primary MPM provides clumps and fracture lines. Bifrost's `detect_discontinuity` is the only documented production feature that targets the shared-grid welding problem directly.
- Houdini's own docs say higher critical compression/stretch = more bounce, i.e. rebound in Stomakhin-style solvers is stored elastic energy before the clamp yields; with our small θc/θs the material yields almost immediately and has little to give back.

### Gaps
- No Weta, ILM or DNEG publication or talk on snowball-on-snowball impacts or snow contact was found in this session.
- Houdini's numeric snow preset values were not on the fetched pages.

## 5. Physical evidence: do snowballs rebound off each other?

### Takeaway
Lab data on sintered snowballs show restitution strongly controlled by porosity: dense snow (≈40–60 % porosity) bounces with low restitution (<0.3), while porosity ≳60–70 % sticks (e→0). Typical hand-packed snowballs (ρ ≈ 300–500 kg/m³) sit near that sticking boundary, so a mostly-welding, energy-absorbing collision with fragments ejected sideways is physically plausible; strong rebound is not expected.

### Cited Findings
- Shimaki & Arakawa (JpGU 2012): 30 mm sintered porous ice spheres, porosity 40–80 %, −10 °C, head-on collisions at 0.43–4.12 m/s; outcomes classified as bounce, no-bounce, sticking; "The restitution coefficient of porous ice was found to be independent on the impact parameter and the impact velocity, but strongly dependent on the porosity (P) and become zero at 70% porosity." Empirical fit printed as "e=11.3(1-P)−0.9log(1−P)" (exponent layout garbled in text extraction) — [JpGU 2012 abstract PPS21-03](https://www2.jpgu.org/meeting/2012/session/PDF/P-PS21/PPS21-03_e.pdf); full paper: Shimaki & Arakawa 2012, Icarus, doi:10.1016/j.icarus.2012.08.005 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0019103512003247) (paywalled, not read)
- Same abstract: contact area grows with velocity and porosity; deformation volume ~ proportional to impact energy; dynamic compressive strength 2–4× static — [JpGU 2012](https://www2.jpgu.org/meeting/2012/session/PDF/P-PS21/PPS21-03_e.pdf)
- Shimaki, Arakawa, Yasui (JpGU 2010): 60 mm sintered snowballs, porosity 40–70 %; outcomes "sticking, rebound, cratering, bow like envelope disruption, bullet like envelope disruption and penetration; sticking only occurs when the porosity is larger than 60 %"; tensile strength falls with porosity; largest fragment fraction m_l/M_t = 0.6·PI^0.85 for P < 50 % — [JpGU 2010 abstract PPS004-03](https://www2.jpgu.org/meeting/2010_disc1/program/PDF/P-PS004/PPS004-03_e.pdf)
- Earlier ice/snowball work cited as giving restitution <0.3 for ice and snowballs (Shimaki & Arakawa as cited in search summary) — [ScienceDirect listing](https://www.sciencedirect.com/science/article/abs/pii/S0019103512003247) (abstract not directly read; treat as secondary)
- Solid ice particles in microgravity: mostly bouncing with a few fragmentations; e spread 0.08–0.65, mean 0.36 — [Hill et al., arXiv 1411.0563](https://www.arxiv.org/pdf/1411.0563)
- Dust aggregates (porous analogue): mean e ≈ 0.35 ± 0.12 for bouncing cm-sized aggregates; fragmentation at higher speeds — [Beitz et al. 2011, arXiv 1102.4441](https://arxiv.org/pdf/1102.4441)
- Snow grains impacting a snow bed (saltation) eject ~5 grains per impact, with vertical restitution often >1 (ejecta, not elastic bounce) — [Sugiura & Maeno, splash function](https://www.cambridge.org/core/journals/annals-of-glaciology/article/splash-function-for-snow-from-windtunnel-measurements/F1BEEFE697BDA5AEFFB6D3321442E547) (abstract-level only)

### Inferences
- Porosity of snow at ρ = 400 kg/m³ is 1 − 400/917 ≈ 0.56; at 300 kg/m³ ≈ 0.67 (our arithmetic). Both are in the regime where data show little or no bounce, so "weld with no rebound" is not physically wrong for soft snowballs; what is missing relative to reality is the disruption modes at higher speed ("envelope disruption", sideways fragment ejection) and splash ejecta, which in the literature are fracture/ejecta phenomena, not elastic rebound.
- The Bridges et al. ice-collision work requested was not separately located; the microgravity and dust-aggregate studies stand in as the nearest sources.

### Gaps
- I could not read the Icarus 2012 full text, so the exact e(P) curve and per-porosity values are unverified; the fit formula's exponent placement is uncertain.
- No study of real hand-packed snowball-on-snowball collisions at throwing speeds (~10–20 m/s), or of snowball-into-snowpack impacts, was found.
- Bridges et al. ice collision papers were not retrieved.
