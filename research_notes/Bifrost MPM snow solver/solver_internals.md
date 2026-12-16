# Bifrost MPM snow solver: internals and lineage

Research date: 2026-12-15. Doc pages quoted are the Bifrost node reference as served under the Autodesk `cloudhelp/2022` tree (Bifrost 2.2-2.4 era) and the `cloudhelp/2019` tree (Bifrost 2.0). The unversioned (`cloudhelp/ENU`) node pages returned 404, so I could not confirm the text is unchanged in the current release (Bifrost 2.13 / 3.0 are the newest versions I saw listed).

Reliability note on quotes: pages were read through a fetch tool that summarises; text in "double quotes" was returned as verbatim by that tool, but long descriptions were sometimes cut at ~125 characters, and one passage (the `hardening` update rule) came back only as a paraphrase. These are marked. Re-read the source page before relying on exact wording.

Headline: **Autodesk publishes no statement of the constitutive model, transfer scheme, integrator, or grid structure of Bifrost MPM.** Everything on those points below is inference from the artist-facing parameter descriptions and from the Jixie founders' publications.

---

## 1. Who developed Bifrost MPM, when was it released, and which versions changed the snow solver?

### Takeaway
The MPM solver was built for Autodesk by Jixie Effects (a company of the original UCLA/Disney MPM researchers; co-founders named in coverage are Joseph Teran and Theodore Gast) and shipped with the first Bifrost for Maya release at SIGGRAPH 2019 (31 July 2019, with Maya 2019.2). I found only minor snow-relevant changes in later release notes (2.2 `detect_discontinuity`, 2.5 friction clamp); no release note describing a change of snow model.

### Cited Findings
- Search summary of 2019 coverage: Bifrost for Maya was announced at SIGGRAPH 2019, "available July 31 with Maya 2019.2"; its MPM solver "was developed by Jixie Effects" and is described as "an MPM solver based on the one used by Disney for Frozen". Jixie's implementation "extends the original work on MPM from snow simulation to encompass other granular materials like sand, plus cloth and thin-shell materials, and fibres like hair and grass." (Search-snippet level; the article itself returned HTTP 403.) — [CG Channel, July 2019](https://www.cgchannel.com/2019/07/autodesk-unveils-maya-2019-2-and-bifrost-for-maya/)
- Jixie Effects "was founded by members of the team that developed the technique" (search summary of French coverage). — [3DVF](https://3dvf.com/autodesk-devoile-bifrost-for-maya-au-siggraph/)
- At the Autodesk Vision Series, SIGGRAPH 2019 (30-31 July, Los Angeles), Jixie Effects co-founders Joseph Teran and Theodore Gast presented "MPM Simulation with Bifrost"; listed speakers include Marcus Nordenstam, Joseph Teran, Theodore Gast, Jonah Friedman, Todd Akita, Vince Baertsoen (search-snippet level). — [Autodesk AREA SIGGRAPH 2019 page](https://area.autodesk.com/events/siggraph2019/?linkId=70208702); [cgpress](https://cgpress.org/archives/bifrost-presentations.html)
- Autodesk marketing line from launch coverage: MPM handles "Granular materials such as sand, mud and snow", thin shells/cloth and fibres, and "the behavior of simulations remains consistent as resolution increases" (search-snippet level). — [Videomaker](https://www.videomaker.com/news/autodesk-adds-bifrost-to-maya-for-more-realistic-effects/)
- Jixie's own site (search snippet only; the domain no longer resolved on 2026-12-15) describes its MPM solver as built into Autodesk Bifrost for Maya and 3ds Max, and says a sparse grid lets the sand simulation extend without bound. — [jixiefx.com](http://www.jixiefx.com/)
- "Jixie Effects" appears as an author affiliation on the Teran-group paper "Multi-species simulation of porous sand and water mixtures" (Pradhana Tampubolon, Gast, Klar, Fu, Teran, Jiang, Museth; SIGGRAPH 2017), per search summary. — [paper PDF](https://math.ucdavis.edu/~jteran/papers/PGKFTJM17.pdf)
- Bifrost 2.0 docs (2019) already contain `source_mpm_snow` with `initial_firmness`: "For snow, `initial_firmness` controls how packed it is. Use low values for light, fluffy snow." So the firmness-based snow model dates from the first release. — [Bifrost 2019 docs, Set up a granular simulation](https://help.autodesk.com/cloudhelp/2019/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- Bifrost 2.2.0.0 added `detect_discontinuity` on `mpm_solver_settings`, enabled by default; release notes say it improves cases like cloth folding on itself (search-snippet level; release-notes page returned 503). — [Bifrost 2.2.0.0 release notes](https://knowledge.autodesk.com/search-result/caas/CloudHelp/cloudhelp/ENU/Bifrost-ReleaseNotes/files/release-notes/Bifrost-ReleaseNotes-release-notes-release-notes-2-2-0-0-html-html.html)
- Bifrost 2.3 (Aug 2021): performance improvements to Aero and MPM cloth; Autodesk's example uses a noise field "to drive the firmness of a MPM simulation" to control how snow breaks apart (search-snippet level). — [CG Channel, Bifrost 2.3](https://www.cgchannel.com/2021/08/autodesk-ships-bifrost-for-maya-2-3/)
- Bifrost 2.5.0.0: MPM bug fix clamping snow friction to positive values to prevent instability (BIFROST-7311), plus MPM collision fixes (search-snippet level; page returned 503). — [Bifrost 2.5.0.0 release notes](https://knowledge.autodesk.com/search-result/caas/CloudHelp/cloudhelp/ENU/Bifrost-ReleaseNotes/files/release-notes/Bifrost-ReleaseNotes-release-notes-release-notes-2-5-0-0-html-html.html)
- Later MPM features seen in what's-new listings are not snow: Bifrost 2.6 collider stickiness for MPM granular/fluid, Bifrost 2.7.0.0 MPM gel (search-snippet level). — [Maya what's-new, Bifrost](https://help.autodesk.com/cloudhelp/2024/ENU/Maya-WhatsNew/files/GUID-EA529440-E7A6-48E6-B215-691CDD34320A.htm)
- Current docs still describe MPM fluids and fibres as experimental: MPM "simulates materials such as snow, sand, gel, rubber, and cloth"; fluids and fibres "are still experimental" (fetch-tool summary). — [Bifrost docs, Create MPM simulations](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_html.html)

### Inferences
- The snow constitutive model has probably been the same since Bifrost 2.0 (2019): the parameter set (`initial_firmness`, `hardening`, `cohesion`, `friction`) is present in 2019 docs and 2022 docs and I found no release note announcing a model change. Not confirmed for 2.6-3.0.
- "Based on the one used by Disney for Frozen" is a lineage/marketing statement (same people), not evidence that the Stomakhin 2013 constitutive model is used; the parameter set says otherwise (see section 2).

### Gaps
- Full founder list of Jixie Effects and Chenfanfu Jiang's formal role: not confirmed by any page I could open. My recollection is that Jiang was also a co-founder, but I found no source this session; treat as unverified.
- Whether Autodesk acquired Jixie, licensed the code, or contracted the work, and whether Jixie still exists (its domain did not resolve): no source found.
- Complete per-version MPM release notes (2.0.x through 3.0): the release-note pages returned 503/404; only search snippets were available.
- Content of the SIGGRAPH 2019 Teran/Gast talk: video not located.

---

## 2. Which constitutive / plasticity model and elasticity model does the snow material use?

### Takeaway
Not stated anywhere. The documented parameters rule out the Stomakhin 2013 singular-value clamp (there are no critical compression/stretch limits) and describe a pressure-dependent frictional yield with a hardening/softening compressive strength ("firmness") and a tensile strength equal to `cohesion x firmness`, which is the structure of a cohesive Cam-Clay / capped Drucker-Prager model (same family as Gaume 2018 and Wolper 2019 NACC), built as an extension of the sand model. The elastic law is not identified.

### Cited Findings
All from the `source_mpm_snow` reference page unless noted. — [Bifrost docs (2022 tree), source_mpm_snow](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)

- Node description: "This uses a more complicated model than `source_mpm_sand`, the major difference being that `source_mpm_snow` allows the snow to pack together and lose volume and become firmer."
- Snow property list (complete): `mass_density`, `viscosity`, `volume_preservation`, `vibration_speed`, `friction`, `cohesion`, `initial_firmness`, `hardening`. There is no critical-compression, critical-stretch, Young's modulus or Poisson-ratio parameter.
- `mass_density`: "The amount of mass in kilograms per cubic meter."
- `viscosity`: "How much the motion of nearby points will be averaged out." "This is the kinematic viscosity, in meters squared per second."
- `volume_preservation`: "The degree to which the snow will preserve its volume versus its shape." "This value is unit-less, and should be between 0 and 1: 1 means no shape preservation at all" ... "0 means no volume preservation at all." "For most solids a value of 0.5 is reasonable, meaning both shape a volume are equally preserved." "This parameter is related to the Poisson Ratio, which is commonly used in engineering."
- `vibration_speed`: "The speed at which vibrations travel through the snow, in meters/second." "Larger values give stiffer results." "In general, larger values cause longer computation so use the smallest value that gives good-looking results." "If the snow is not supposed to visibly bounce, the vibration speed should be large enough that a vibration can travel through the snow within one frame."
- `friction`: "How much the snow resists sliding against itself, as a ratio with how much it is being compressed." "This is also called the coefficient of internal friction." "Real world values are typically between 0 and 1, but larger values are supported."
- `cohesion` (unitless for snow): "A value of 0 is essentially dry snow, while larger values make the snow clump together more." "It is multiplied by the current `point_firmness` to obtain how strong the snow is against unpacking" (yielding under expansion). "Note it is this later value which is the `cohesion` for `source_mpm_sand`."
- `initial_firmness`: "How strong the snow is initially against packing (yielding under compression), in meters squared per second squared." "Yielding means that the snow has reached the limit of how much force it can apply to resist changes in shape and volume and as a result it deforms or flows without further resistance according to how it is being pushed." "The `point_firmness` values evolve over the course of the simulation, depending on `hardening`". "This can be set to any positive or negative value." "Negative values mean that the snow must undergo further packing before it resists compression."
- `hardening` (unitless): "Controls how packing (yielding under compression) and unpacking (yielding under expansion) affect the firmness." "Larger values mean the snow becomes firmer faster when being packed, and becomes less firm faster when being unpacked." "This means that larger values produce snow that is more brittle, while smaller values are more ductile."
- `hardening` update rule (PARAPHRASE returned by the fetch tool, not verbatim): the difference between the amount of compression the material is undergoing and the amount it can resist is multiplied by `hardening` and added to the firmness. Negative `hardening` is a special case that switches the meaning so packing decreases firmness; once firmness reaches zero the snow is regarded as completely broken apart into dry snow, `hardening` becomes its absolute value and `cohesion` becomes zero. Documented use: "This can be used to create a weak layer in the snow which can collapse and create a remotely triggered avalanche."
- Sand model for comparison: sand has `friction` ("coefficient of internal friction" wording identical) and `cohesion` "in meters squared per second squared", plus the same `mass_density`, `viscosity`, `volume_preservation`, `vibration_speed`; no firmness or hardening. — [Bifrost docs (2022 tree), source_mpm_sand](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_sand_html.html)
- Docs' own contrast: "Sand uses a simpler and faster method." "Snow uses a method that allows the material to pack together and become firmer." — [Bifrost 2019 docs, Set up a granular simulation](https://help.autodesk.com/cloudhelp/2019/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- Autodesk forum advice (search snippet): tune "friction, cohesion, firmness, and hardening, these parameters can give you clumps and different sizes of snow." — [Autodesk forum, MPM snow simulations](https://forums.autodesk.com/t5/bifrost-forum/mpm-snow-simulations/td-p/11383594)

### Inferences
- **Not Stomakhin 2013.** That model is parameterised by critical compression, critical stretch and an exponential hardening coefficient on the Lame parameters. None of these exist in Bifrost; instead yield is defined by pressure-like strengths. (Houdini's "Chunky" model, by contrast, does expose exactly those; see section 5.)
- **Structure matches cohesive Cam-Clay / capped Drucker-Prager.** Mapping to Gaume et al. 2018 / Wolper et al. 2019 notation (equations recalled from the papers, not re-fetched this session):
  - `point_firmness` ~ p0 / rho (preconsolidation / compressive yield pressure divided by density; hence units m^2/s^2).
  - `cohesion` ~ beta (tensile strength = beta * p0; the docs' "multiplied by the current point_firmness" is the same construction).
  - `friction` ~ M (slope of the critical-state line) or the Drucker-Prager friction coefficient.
  - `hardening` ~ xi (how fast p0 changes with plastic volume change), with softening under plastic expansion.
- **But the hardening law appears to differ from the published ones.** Gaume/Wolper use p0 = K sinh(xi * max(-eps_v^p, 0)), a function of accumulated plastic volumetric strain that never goes negative. Bifrost's description is an incremental rule (overshoot beyond the yield limit, times `hardening`, added to firmness), permits negative firmness ("must undergo further packing before it resists compression"), and has a terminal state at zero firmness (dry snow, cohesion zeroed). This reads as a Jixie-specific formulation, not a direct transcription of either paper. Timeline also argues against CD-MPM being the source: Wolper 2019 was published at the same SIGGRAPH at which Bifrost shipped.
- **Sand is most likely Drucker-Prager** (Klar et al. 2016, co-authored by Gast and Teran): friction coefficient plus cohesion, "simpler and faster". Snow then looks like the sand yield surface plus a compressive cap with hardening, with the sand cohesion replaced by `cohesion * point_firmness`. When firmness hits zero, snow degenerates to cohesionless sand.
- **All strengths are density-normalised** (m^2/s^2 = Pa / (kg/m^3)), and stiffness is given as a wave speed. A matching implementation should store p0/rho and c, and derive moduli as roughly rho * c^2. Which modulus (P-wave, bulk, Young's) `vibration_speed` defines is not documented.
- `volume_preservation` in [0,1] with 0.5 "reasonable" and "related to the Poisson Ratio" is a remapped Poisson-like ratio; the exact mapping (e.g. nu = vp/2, or a bulk/(bulk+shear) ratio) is unknown.
- `viscosity` ("motion of nearby points will be averaged out", kinematic) is either a real viscous stress term or a velocity-smoothing step; not determinable from docs.

### Gaps
- The yield function, flow rule (associated vs non-associated), exact hardening equation and elastic energy (fixed corotated, Neo-Hookean, Hencky/St Venant-Kirchhoff-Hencky) are not published. Hencky strain is plausible because Klar 2016 and Gaume 2018 both use it for the return mapping, but this is a guess.
- Default values of all snow parameters: not on the doc pages; would need to be read from the node in Maya or from the `basic_mpm_snow_graph` preset.
- The verbatim text of the `hardening` update-rule sentences should be re-read from the page.

---

## 3. Transfer scheme, time integration, grid structure, CPU vs GPU

### Takeaway
None of these is documented. The docs expose only an adaptive, CFL-style substepping interface and a two-valued `style` (`smooth` / `chunky`) that changes "the methods used"; they never mention APIC, FLIP, PIC, MLS-MPM, implicit/explicit, OpenVDB, SPGrid, or GPU. Jixie's site mentions a sparse grid.

### Cited Findings
- Pipeline description: `simulate_mpm` is "The main compound for the Material Point Method (MPM) in Bifrost."; particles are voxelized, the volume's motion is computed and collided, and particles are updated over many time steps per frame (fetch-tool summary). It outputs `volume`: "The voxelized volume for all the material in the simulation." All materials share one solve, so they interact. — [Bifrost docs (2022 tree), simulate_mpm](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_simulate_mpm_html.html)
- `style`: "Change the methods used by `simulate_mpm` to better achieve a certain look." "`smooth` : Produces smoother motion, where close particles will have similar velocities." "`chunky`: Produces velocity that is more varied, resulting in sharper cracks and an overall noisier look." "`automatic_from_sources` will choose between `smooth` and `chunky` based on the physical materials of the `sources`." — [Bifrost docs (2022 tree), mpm_solver_settings](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_mpm_solver_settings_html.html)
- `detail_size`: "The voxel size (in meters) to use for the `volume` in `simulate_mpm`." "The particles in the simulation will have an influence region which scales with the `detail_size`". — same page
- `time_step_size`: "A scaling factor for the default time step, which is determined by the `simulate_mpm` compound based on various criteria." "If the value is too large, the simulation will have stability issues such as particles traveling too fast." Also `min_steps` / `max_steps` per frame. — same page
- `max_voxel_movement`: "The maximum voxel distance in voxels (see `detail_size`) that a particle can move before the simulation is considered to be becoming unstable and the frame is retried with a smaller time step."; `max_retries` bounds the retries. — same page
- `vibration_speed` cost: "In general, larger values cause longer computation so use the smallest value that gives good-looking results." — [source_mpm_snow](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `particles_per_voxel`: "The average number of particles that should be seeded into a voxel". — same page
- `simulation_bounds`: "Confines the simulation to the world-space bounding box of the connected geometry, if there is one." (i.e. the domain is otherwise unbounded). — [mpm_solver_settings](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_mpm_solver_settings_html.html)
- Jixie site (search snippet): a sparse grid makes the sand simulation unbounded. — [jixiefx.com](http://www.jixiefx.com/)
- Lineage evidence: the Jixie-affiliated 2017 sand/water paper uses implicit time stepping, APIC transfers and OpenVDB's sparse grid (search summary of the paper). — [Pradhana Tampubolon et al. 2017](https://math.ucdavis.edu/~jteran/papers/PGKFTJM17.pdf)

### Inferences
- **Transfer:** `smooth` vs `chunky` is very likely a choice of transfer scheme or blend: `smooth` behaves like PIC/APIC (locally coherent velocities), `chunky` like FLIP or a FLIP-heavy blend (noisier, sharper cracks). Autodesk does not say which. APIC is the house scheme of the Teran/Jiang/Gast lineage, so APIC-for-smooth is the best guess. To match Bifrost snow's default look one needs to know what `automatic_from_sources` picks for snow; not documented (plausibly `chunky`).
- **Integration:** the guidance that higher `vibration_speed` costs more and that the time step is chosen "based on various criteria" is consistent with explicit (or semi-implicit) stepping under a sound-speed CFL limit, dt ~ dx / c, plus a particle-velocity CFL (`max_voxel_movement`). It is also consistent with an implicit solve whose iteration count grows with stiffness; the docs do not disambiguate. The advice "use the smallest value that gives good-looking results" and the many-steps-per-frame wording lean toward explicit.
- **Grid:** sparse, unbounded (Jixie snippet; no domain-size parameter; optional bounds). Bifrost's volume type is OpenVDB-related in general, and the 2017 lineage paper used OpenVDB, so an OpenVDB-style sparse grid is likely; unconfirmed.
- **Hardware:** I found no mention of GPU for Bifrost MPM anywhere; Bifrost graph solvers are generally multithreaded CPU. Treat "CPU" as the default assumption, unconfirmed.
- **Kernel/basis:** "influence region which scales with the detail_size" says only that the kernel support is a fixed multiple of dx; quadratic vs cubic B-spline is unknown.

### Gaps
- No explicit statement of APIC / FLIP / PIC / MLS-MPM / PolyPIC, implicit vs explicit, grid data structure, or CPU/GPU from Autodesk or Jixie. The Autodesk forum thread "Snow simulation is slow" (which may contain developer replies) and the AREA blog returned 403/DNS errors. — [forum thread](https://forums.autodesk.com/t5/bifrost-forum/snow-simulation-is-slow/td-p/9411031)
- Default `particles_per_voxel`, `time_step_size`, `min_steps`, `max_steps`, `max_voxel_movement`: not on doc pages.

---

## 4. Tensile failure, separated debris, volume gain / "puffing", volume correction

### Takeaway
Documented tensile behaviour is softening: plastic expansion ("unpacking") reduces firmness, tensile strength is `cohesion x firmness`, and at zero firmness the material becomes cohesionless "dry snow". There is no documented volume-correction, anti-puffing, density-based or particle-detachment feature; the only separation-specific feature is the grid-level `detect_discontinuity` option.

### Cited Findings
- Tensile strength: `cohesion` "is multiplied by the current `point_firmness` to obtain how strong the snow is against unpacking". — [source_mpm_snow](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- Softening: larger `hardening` means snow "becomes less firm faster when being unpacked" ... "larger values produce snow that is more brittle, while smaller values are more ductile." — same page
- Terminal state: "Once the firmness becomes zero, the snow is regarded to have completely broken apart into dry snow" (then, per paraphrase, cohesion is set to zero and hardening to its absolute value). — same page
- Compaction is real volume loss: snow is allowed "to pack together and lose volume and become firmer." — same page
- `detect_discontinuity`: "Duplicates voxels near small gaps or splits in the material, to allow for discontininuous motion." "For meshes containing self intersections, this setting can increase instability." — [mpm_solver_settings](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_mpm_solver_settings_html.html)
- `chunky` style gives "sharper cracks and an overall noisier look." — same page
- Per-point state is exposed: `point_firmness` evolves per particle; `label_point_id` gives an id "unique per point over the course of the simulation even if some points are removed"; influences can "add forces, change properties, kill particles, etc." — [mpm_solver_settings](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_mpm_solver_settings_html.html); [simulate_mpm](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_simulate_mpm_html.html)

### Inferences
- Fracture is purely constitutive (softening of p0 and therefore of tensile strength), as in Gaume 2018 / Wolper 2019, not an explicit crack or detachment mechanism.
- Volume gain under tension is probably handled the way the Drucker-Prager / Cam-Clay literature handles it: the return mapping projects tensile states to the yield-surface tip, so separated material carries no stress. Whether Bifrost adds the Tampubolon 2017 volume-correction scalar (tracking tip-projection volume gain so later compression does not create spurious expansion) is unknown; given the shared authorship it is plausible for the sand model, but nothing documents it.
- `detect_discontinuity` (added 2.2, motivated by cloth) duplicating grid voxels near gaps resembles multi-field / grid-node-duplication techniques for letting nearby but disconnected material move independently, which reduces MPM's numerical "stickiness" between separated chunks. Whether it has any effect on snow/granular particles, as opposed to cloth meshes, is not stated.
- Bifrost's "dry snow" terminal state is a clean recipe to copy: per particle, when p0 <= 0, switch to cohesionless frictional (sand-like) behaviour.

### Gaps
- No source describes a puffing fix, volume correction, density-based stress cut-off, or free-particle/ballistic treatment in Bifrost.
- Whether `point_firmness` can recover after reaching zero (re-compaction of dry snow under positive `hardening`): the paraphrased text says hardening becomes its absolute value, which implies it can re-harden, but this needs the verbatim text.

---

## 5. Statements about internals from docs, talks, forums; and the Houdini comparison

### Takeaway
Autodesk's public material is artist-facing only; the most informative primary source is the `source_mpm_snow` parameter text. SideFX, by contrast, documents its snow as a Stomakhin-style "Chunky" model (critical compression/stretch on J plus compression hardening) on a GPU OpenCL solver with sparse VDB/NanoVDB grids, so the two products use different snow models.

### Cited Findings
Bifrost:
- The only "internals" statements found are those quoted in sections 2-4 (node reference) plus the lineage statements in section 1. — [Bifrost docs (2022 tree), MPM node list](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/Bifrost_Common_reference_mpm_html.html)
- MPM node set: `constrain_mpm`, `make_mpm_cloth`, `make_mpm_fiber`, `make_mpm_shell`, `mpm_solver_settings`, `simulate_mpm`, `source_mpm_fluid`, `source_mpm_sand`, `source_mpm_snow`, `split_particles_by_material`. There is no separate "snow_solver_settings" node; snow settings live on the source, solver settings on `mpm_solver_settings`. — same page
- A preset graph `basic_mpm_snow_graph` exists and can be exploded to see default wiring (search summary). — [Bifrost docs, Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)

Houdini (comparison only):
- Houdini 20.5 introduced the MPM solver; it is "based on OpenCL to leverage the powerful GPUs present in most machines", uses a NanoVDB sparse background grid, is described as an extension of FLIP to solid mechanics, and is "particularly efficient at solving elastoplastic "chunky" materials" such as snow and soil (fetch-tool summary with short quotes). — [SideFX, What's new in 20.5: MPM](https://www.sidefx.com/docs/houdini/news/20_5/mpm.html)
- MPM Source "Behavior" "Controls the constitutive model to be used on a per-point basis." Options: Elastic, Chunky ("snow, soil, and concrete"; beyond a threshold "these materials will accumulate plastic deformation as their new rest state"), Liquid, Viscous, Sandy. — [SideFX docs, MPM Source SOP](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html)
- Chunky/snow parameters (fetch-tool summary): Stiffness = `E` (Young's modulus); Volume Preservation = `nu` (Poisson's ratio); Critical Compression = `c_compress`, lower limit on the deformation-gradient determinant J, beyond which deformation becomes plastic; Critical Stretch = `c_stretch`, upper limit on J; Compression Hardening = `hardening`, increasing stiffness as the material is plastically compressed. Sandy uses `sand_friction_angle` and `sand_cohesion`. — same page
- Solver controls (from the page for the now-hidden "MPM Solver 1.0" DOP): CFL Condition "The fraction of voxel width that a particle is allowed to travel within a single timestep."; Material Condition "A multiplier on the maximum timestep allowed based on the simulated material properties."; "The solver dynamically picks the lowest substep count based on the type and speed of the material."; sparse VDB background grids optionally rebuilt on the GPU; an "Enable Affine Velocity (C) Clamping" option. — [SideFX docs, MPM Solver DOP](https://www.sidefx.com/docs/houdini/nodes/dop/mpmsolver.html)
- The 20.5 snowplow tutorial uses MPM Source with the Snow preset and Chunky behaviour (search summary). — [SideFX tutorial, MPM snowplow](https://www.sidefx.com/tutorials/mpm-snowplow/)

### Inferences
- Houdini's snow = Stomakhin 2013 family (plastic limits and hardening tied to J; note it clamps J rather than individual singular values, per the doc wording). The affine "C" matrix and material-speed-based substep limit indicate an explicit APIC/MLS-MPM-style GPU solver, though SideFX's pages I read do not name MLS-MPM.
- Bifrost's snow = pressure/friction/cohesion yield with evolving compressive strength (Cam-Clay-like). So "matching Bifrost" and "matching Houdini" are different targets: Bifrost-like snow needs a p-q yield surface with p0 hardening/softening and tensile strength beta*p0; Houdini-like snow needs J (or singular value) clamping with exponential hardening.
- Practical recipe for a Bifrost-like implementation, flagged as reconstruction not documentation: Hencky-strain elasticity with moduli from rho*c^2 and a Poisson-like ratio; Drucker-Prager cone with friction coefficient and tensile offset beta*p0; compressive cap at p0; p0 updated incrementally from the plastic volumetric overshoot scaled by a hardening coefficient (hardening in compression, softening in expansion); at p0 <= 0 set beta = 0 (dry snow); APIC or FLIP-blend transfer selectable; adaptive dt from sound speed and particle-velocity CFL with frame retry.

### Gaps
- Could not open: Autodesk AREA blog "Bifrost: Modular FX Framework" (DNS failure) and its community-blog mirror (403); CG Channel 2019 article (403); Autodesk forum threads (403); Jixie site (domain dead; web.archive.org not reachable from this environment). Statements attributed to them above are search-snippet level.
- Paper equations (Stomakhin 2013, Klar 2016, Gaume 2018, Wolper 2019, Tampubolon 2017) were recalled, not re-fetched; verify against the papers before implementing.
- No developer forum post, talk transcript or interview stating Bifrost's transfer scheme, integrator or constitutive equations was found.
- Bifrost Bootcamp 7.3 "Simulating snow with MPM" (Autodesk video) was surfaced but not viewed; it may show default values and the default `style` for snow. — [YouTube](https://m.youtube.com/watch?v=_ekrBNU0WI4)
