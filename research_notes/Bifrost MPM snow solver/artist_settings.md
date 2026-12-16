# Artist settings and workflows for snowball impact / snow splat sims (Bifrost MPM snow, with Houdini MPM and Stomakhin 2013 for comparison)

Research date: 2026-12-15. Conventions used below: "READ" = stated on the cited page or seen directly in the cited image; "INFERRED" = my reasoning. Every numeric value is tagged with the software and scale it applies to.

Overall caveat: public sources contain almost no numeric Bifrost snow settings. Autodesk's node reference pages describe each parameter but list no default values, and the reference video publishes no settings. The only hard numbers found are from Stomakhin et al. 2013 and from SideFX Houdini material.

## 1. Reference video: "Snowball drop simulation - Maya Bifrost MPM Snow" (Sang Sang)

### Takeaway
The video publishes no settings at all: the description is a single sentence. Its thumbnails show it is a comparison of three labelled snow looks ("chunky", "crunchy", "powdery") for the same snowball drop, rendered as fine white grains on a grey ground plane.

### Cited Findings
- READ (page metadata embedded in the watch page HTML): title "Snowball drop simulation - Maya Bifrost MPM Snow"; channel "Sang Sang" (channel id UCmEm3fpw2Ryz5mnbpLh042Q); published 2021-02-22; length 40 seconds; 2,509 views and 27 likes at fetch time (2026-12-15); category Education; 7 comments exist. — [YouTube watch page](https://www.youtube.com/watch?v=9hnz7gchMdc)
- READ: the full description is, verbatim, "This video is a snowball drop simulation test using Maya bifrost MPM snow." Keywords/tags: Maya, bifrost, mpm, snow, snowball, drop. No particle count, detail size, material values or renderer are given. — [YouTube watch page](https://www.youtube.com/watch?v=9hnz7gchMdc)
- READ (auto-generated mid-video thumbnail frames, viewed directly): three frames carry an on-screen text label in the top-left corner: "chunky", "crunchy" and "powdery". So the 40 s video is a side-by-side or sequential comparison of three snow looks. — [frame 1 "chunky"](https://i.ytimg.com/vi/9hnz7gchMdc/hq1.jpg); [frame 2 "crunchy"](https://i.ytimg.com/vi/9hnz7gchMdc/hq2.jpg); [frame 3 "powdery"](https://i.ytimg.com/vi/9hnz7gchMdc/hq3.jpg)
- READ (same frames, my visual description):
  - "chunky": a compact pile that stays close to the impact point, with smooth lobes and a few large coherent pieces; little far-flung spray.
  - "crunchy": a taller, more fractured heap with many distinct angular clumps and sharp cracks, sitting in a slightly wider footprint; strong cast shadow shows it keeps height.
  - "powdery": almost no height; a wide, thin, fairly even scatter of fine grains with only a small central mound.
  - All three: off-white/bluish snow on a plain light grey ground with soft shadowing, static three-quarter top-down camera, letterboxed.
- READ (main thumbnail, 1280x720, viewed directly): the end state of one drop is a flat, roughly star-shaped splat about half the frame wide, with radial streaks of fine grains, a denser lumpy centre, and a dozen or so isolated pea-to-marble-sized clumps thrown to the edges, one having rolled far out to the lower right trailing a line of grains. Individual grains are visibly resolved (it reads as rendered particles or a very finely meshed particle set, not a smooth surface or a soft volume). — [main thumbnail](https://i.ytimg.com/vi/9hnz7gchMdc/maxresdefault.jpg)
- READ: the date (Feb 2021) places it in the Bifrost 2.2 era, before collider stickiness and per-particle activation were added to MPM granular in Bifrost 2.6 (Dec 2022). — [CG Channel on Bifrost 2.6](https://www.cgchannel.com/?p=142695)

### Inferences
- The three labels map naturally onto Bifrost's `source_mpm_snow` controls rather than onto resolution changes: "powdery" = `cohesion` near 0 (the docs call 0 "essentially dry snow") and/or low `initial_firmness`; "chunky" = higher `cohesion`; "crunchy" = higher `hardening` (docs: more brittle) and higher `initial_firmness`. This is my mapping from the parameter documentation in section 2, not something the author states.
- The labels also echo the wording of Stomakhin 2013 ("chunky", "powdery", "brittle/ductile"), so the author was probably exploring the same axes the paper describes.
- The target look described in the brief (fine powder plus scattered clumps) matches the main thumbnail, which looks closest to a mix of "powdery" spread with "crunchy" clumps. A single uniform material is unlikely to give both; see section 3.
- Because the solver's `style` setting defaults to `automatic_from_sources`, which picks `chunky` (FLIP transfer) when all sources are snow, the video was most likely simulated with FLIP-style transfer rather than APIC.

### Gaps
- The 7 comments could not be read (the page fetch returns no comments, and a scripted request to YouTube's comment endpoint was blocked by the session's permission system). They may contain settings; someone should read them in a browser.
- The channel's other uploads could not be listed (channel page and RSS feed returned no usable data), so I could not check for related videos with settings.
- No accompanying blog, ArtStation or forum post by this author was found in search.
- Which of the three variants the main thumbnail shows, the drop height, ball size, particle count, detail size and renderer are all unknown. The frame-by-frame content beyond these four stills was not viewed.

## 2. Concrete values used in Bifrost MPM snow tutorials and docs

### Takeaway
Bifrost exposes a different, more artist-facing parameter set than the Stomakhin paper (firmness, hardening, cohesion, friction, vibration speed, volume preservation), and Autodesk's docs give guidance on direction but no default or recommended numbers. No tutorial or forum post with a numeric snowball recipe was found.

### Cited Findings

Solver-level settings (`mpm_solver_settings`), all READ:
- `detail_size`: voxel size in metres, must be > 0; smaller is more accurate but slower and heavier. It also scales each particle's influence region, so smaller detail size means smaller particles. — [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)
- `style`: `smooth` = "smoother motion using MLS APIC"; `chunky` = "noisier, sharper cracks using FLIP" (use `point_render_velocity` for motion blur); `automatic_from_sources` picks `chunky` if all source materials are snow, otherwise `smooth`. — [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)
- `gravity` in m/s^2 with an `enable_gravity` toggle; `scene_units_in_meters` corrects for modelling scale (example given: geometry 10x true size, set 0.1); `simulation_speed` is a visual speed multiplier. — [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)
- Time stepping is adaptive: `time_step_size` is a scale on the step that `simulate_mpm` computes itself, bounded by `min_steps` / `max_steps` per frame; `max_voxel_movement` (in voxels) triggers a retry with a smaller step, up to `max_retries`. No default numbers are listed. — [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)
- `collide_particles`: per-particle collisions; if off, collider `bounciness` and `roughness` have no effect. Colliders thinner than about 3 `detail_size` voxels may be partly ignored. `lag_colliders` uses last frame's collider to stop fast colliders overshooting. — [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)
- `detect_discontinuity` duplicates voxels near small gaps/splits to allow discontinuous motion. — [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)

Snow source settings (`source_mpm_snow`), all READ:
- `particles_per_voxel`: average particles seeded per voxel (voxel = `detail_size`). Higher adds visual detail and particle count "without improving motion resolution". — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `mass_density` in kg/m^3. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `vibration_speed` in m/s: speed of pressure waves through the snow (this is the stiffness control). Higher = stiffer but slower to compute; "use the lowest value that looks right"; for snow that should not visibly bounce it should be high enough for a wave to cross the snow body within one frame. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `volume_preservation`, 0 to 1, related to Poisson's ratio: 1 behaves like a liquid with no shape retention, 0 has no volume retention, around 0.5 is typical for solids. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `friction`: internal sliding resistance relative to compression, typically 0 to 1, larger allowed. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `cohesion`: unitless, 0 and up. 0 is "essentially dry snow"; larger values make the snow clump. It is multiplied by the current per-point firmness to give the resistance to un-packing (pulling apart). — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `initial_firmness` in m^2/s^2, any sign: starting resistance to packing; negative values mean the snow must be packed before resistance builds. Firmness evolves during the sim (stored per point as `point_firmness`). — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `hardening`: unitless. Higher makes snow firmer when packed and softer when unpacked, "producing a more brittle result"; lower is more ductile. When firmness reaches zero the snow becomes dry and cohesion drops to zero. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `viscosity` (kinematic, m^2/s) averages out nearby motion; `initial_speed` (m/s) times `direction`, plus `inherit_velocity`, set the launch velocity for a thrown ball. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- `active`: when off, particles are not simulated and act as heavy obstacles other particles collide with; per-particle control via `point_active`. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- The docs page lists no default values for any of these. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)

Workflow guidance, all READ:
- Starting point: add `basic_mpm_snow_graph` and explode it to get a pre-wired graph (emitter mesh to `source_mpm_snow` to `simulate_mpm`, with `mpm_solver_settings` and `collider` nodes). By default `use_end_frame` is on so the snow is emitted once on frame 1. — [Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- Autodesk's three snow tips: higher `cohesion` for wetter snow; reduce `friction` if the snow is wet enough to act like a liquid; `initial_firmness` controls how packed the snow is, with low values for light, fluffy snow. — [Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- Use separate source nodes when different meshes need different properties; snow can be combined with other MPM materials in one `simulate_mpm`. — [Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- Collision problems (leaking, offset): set the collider `method` to `Volume` (more accurate, slower) and/or enable `lag_colliders`. — [Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- Collider stickiness and per-particle activation were added to MPM granular in Bifrost 2.6 (released Dec 2022), described as giving control over "situations like a snowball hitting a wall". This is secondary coverage, not the official release notes. — [CG Channel](https://www.cgchannel.com/?p=142695); [Lesterbanks](https://lesterbanks.com/?p=66470)
- Tutorials that exist but whose numeric contents I could not read: Phil Radford's "How to Create a Snow Effect With Bifrost and MPM" (an object popping out of snow; the Lesterbanks page returned HTTP 403) and Autodesk's "Bifrost Master class: MPM solver". — [Lesterbanks listing](https://lesterbanks.com/2022/10/how-to-create-a-snow-effect-with-bifrost-and-mpm/); [Bifrost Master class: MPM solver](https://www.youtube.com/watch?v=GGnyd4zD5pY)

### Inferences
- Approximate mapping from Bifrost to the Stomakhin model (mine, not stated by Autodesk): `vibration_speed` c relates to Young's modulus roughly as E ~ rho * c^2 (so the paper's E0 = 1.4e5 Pa at 400 kg/m^3 corresponds to c of roughly 19 m/s); `volume_preservation` plays the role of Poisson's ratio (paper: 0.2); `hardening` corresponds to the paper's hardening coefficient; `initial_firmness` with `cohesion` replace the paper's critical compression and critical stretch as the yield controls (firmness = resistance to packing, cohesion x firmness = resistance to pulling apart). The units of `initial_firmness` (m^2/s^2 = pressure divided by density) support reading it as a density-normalised yield strength.
- The "one frame" rule for `vibration_speed` gives a usable lower bound: for a 10 cm snowball at 24 fps, c must exceed about 0.1 m x 24 = 2.4 m/s to avoid visible bounce. This is far softer than real snow, which is why low values are computationally attractive.
- For a FLIP-vs-APIC decision in a custom solver: Bifrost's own choice for snow is FLIP-style transfer, explicitly because it gives "noisier, sharper cracks". That agrees with the paper's FLIP/PIC blend of 0.95.

### Gaps
- No default values for `source_mpm_snow` or `mpm_solver_settings` are published in the help pages I read; they would have to be read off the nodes in Maya (or from the `basic_mpm_snow_graph` sample).
- No Bifrost tutorial, Autodesk forum thread, Reddit post, ArtStation or 80.lv breakdown with numeric snowball/footprint settings (detail size, particles per voxel, cohesion, firmness, hardening, friction) was found. Searches returned only Autodesk reference pages.
- The MPM `collider` node's friction, roughness, bounciness and stickiness parameters were not read directly (only mentioned in passing by other pages).
- The official Bifrost 2.6 release notes were not located; the stickiness claim rests on CG Channel and Lesterbanks.

## 3. Getting clumps versus powder, and avoiding jelly / mud / liquid looks

### Takeaway
The best-documented recipe is from the original paper: make the snowball harder and heavier on the outside and vary stiffness with a noise pattern, which is what produced Disney's chunky snowball fracture. Bifrost supports the same idea through `vary_source_property` (random or painted per-point variation of firmness, hardening, cohesion, etc.) and through multiple source nodes with different properties.

### Cited Findings
- READ (Stomakhin 2013, Results section, verbatim): "In some cases we used spatially varying constitutive parameters defined per particle to get more realistic results. For instance, the snowballs were made harder and heavier on the outside with stiffness varied with a noise pattern to get chunky fracture. This mimics our experiments with snowballs in the real world. Similarly, for the walking character, the top layer was stiffer and crunchier to mimic the effect of a night-time temperature drop." — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- READ (Stomakhin 2013, verbatim): "theta_c and theta_s determine when the material starts breaking (larger = chunky, smaller = powdery). The hardening coefficient determines how fast the material breaks once it is plastic (larger = brittle, smaller = ductile). Dry and powdery snow has smaller critical compression and stretch constants, while the opposite is true for wet and chunky snow. Icy snow has a higher hardening coefficient and Young's modulus, with the opposite producing muddy snow." — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- READ: Bifrost's `vary_source_property` compound sits between the emitter geometry and the source node and sets per-point values, either randomly (`randomize_value` with `min`, `max`, `bias` from -1 to 1, `seed`, optional `animated`) or from a painted color set (`use_color_set`), or both (the color set then multiplies the randomisation). `layer_mode` is Replace, Multiply or Add. Several can be daisy-chained. — [vary_source_property reference](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/simulation/Bifrost_Common_reference_simulation_vary_source_property_html.html)
- READ: for `source_mpm_snow` the variable properties are initial_firmness, hardening, volume_preservation, viscosity, vibration_speed, friction, cohesion, initial_speed and inherit_velocity. — [vary_source_property reference](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/simulation/Bifrost_Common_reference_simulation_vary_source_property_html.html)
- READ: the page does not offer a spatial noise option; randomisation is per point, and spatial structure has to come from the color set. — [vary_source_property reference](https://help.autodesk.com/cloudhelp/2022/ENU/Bifrost-Common/files/reference/simulation/Bifrost_Common_reference_simulation_vary_source_property_html.html)
- READ: Bifrost allows several source nodes with different properties feeding one solver. — [Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- READ: Bifrost cohesion 0 = dry snow, higher = clumps; higher hardening = more brittle; when firmness reaches zero the snow turns dry and loses cohesion. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)
- READ (Houdini 20.5 snowplow tutorial): the artist used a denser core at 10^2 times the preset stiffness fading to the preset value outward, varied density between 400 and 860 kg/m^3 "to keep chunky detail and some powder clumps", and added noise to attributes to introduce variety and steer the fracture. Fine dust was not part of the MPM sim; it was a separate secondary particle sim emitted from points selected by the plastic deformation attribute Jp, plus a cluster source where large chunks hit the floor. — [SideFX MPM snowplow tutorial](https://www.sidefx.com/tutorials/mpm-snowplow/)
- READ (Houdini rolling snowball example): to make the snowball break apart, decrease Stiffness on the snowball's MPM Source. — [SideFX MPM Configure Rolling Snowball](https://sidefx.com/docs/houdini/mpm/mpmconfigsnow.html)
- READ (Houdini troubleshooting, anti-bounce and anti-wiggle):
  - Bouncing snow: increase Critical Compression, Critical Stretch and Stiffness (E); the material compresses a little more but stops bouncing when it settles.
  - Wiggling material: increase Stiffness and decrease Cohesion by the same factor (example factor 0.01 on cohesion).
  - Unwanted sticking between materials: reduce Grid Scale toward 1 so a voxel is about one particle wide.
  - Chunky material failing to fill a container: enable Overlapping Expansion.
  — [SideFX MPM troubleshooting](https://www.sidefx.com/docs/houdini/mpm/troubleshooting.html)
- READ (Houdini MPM Source): the Critical Compression description notes that higher values make the material bouncier. — [MPM Source node](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html)
- READ (Bifrost anti-bounce): `vibration_speed` must be high enough for a wave to cross the snow within one frame if it should not visibly bounce; `volume_preservation` at 1 behaves like a liquid. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html)

### Inferences
- Conflict to be aware of: the two SideFX statements about critical compression point in opposite directions for bounce (troubleshooting says raise it to kill settling bounce; the node help says higher values are bouncier). I report both; the likely reading is that a larger elastic range stores more elastic energy (bouncier on impact) while the troubleshooting tip is about a specific settling jitter. Treat this as something to test, not a rule.
- Recipe for "fine powder with scattered clumps" in a custom MPM solver, combining the sources (inferred):
  1. Start from the paper's reference values, then make the bulk more powdery by lowering critical stretch (7.5e-3 toward 5.0e-3) and critical compression (2.5e-2 toward 1.9e-2).
  2. Multiply stiffness (and optionally hardening and the critical values) per particle by a low-frequency 3D noise evaluated at the rest position, so coherent blobs a few voxels wide are stronger. Those blobs survive as clumps; the weak matrix between them shatters to powder. Clump size is set by the noise wavelength, which must span several grid cells.
  3. Add a radial gradient: harder and denser toward the surface (paper), or a dense core (Houdini tutorial). Either gives a strength contrast that seeds fracture.
  4. Equivalent two-source version: a "strong" snow and a "weak" snow occupying complementary regions of the ball.
- Why snow reads as jelly/foam: too much elastic range relative to stiffness (critical values too large, Young's modulus too low, or in Bifrost a `vibration_speed` too low), APIC/PIC damping smoothing out cracks, and Poisson ratio / volume preservation too high. Why it reads as mud/liquid: low hardening and low Young's modulus (paper: "the opposite producing muddy snow"), critical stretch too small with nothing varied so everything yields uniformly, or friction too low.
- Per-point white-noise randomisation (what `vary_source_property` gives by default) is weaker than spatially correlated noise for clumps, because a grid cell averages over its 4 to 10 particles and washes out uncorrelated variation. A painted color set or procedural noise at clump scale is the better analogue of the paper's "noise pattern".

### Gaps
- No source gives the noise amplitude, frequency or the inside/outside ratio Disney used for the snowballs. The companion technical report was not retrieved.
- No Bifrost artist source was found that documents mixing a strong and a weak snow source or pre-fracturing a snowball; the Bifrost side of this section is capability documentation, not observed practice.
- No source discusses pre-fracturing (e.g. Voronoi) for MPM snowballs specifically.

## 4. Meshing and rendering Bifrost MPM snow

### Takeaway
Autodesk documents one finishing path (cache points, then `points_to_volume` and `volume_to_mesh`), while the reference video's grainy look suggests rendered points or a very fine mesh. The physically motivated approach from the paper and from Houdini is to rasterise particles to a density volume and render it as a scattering medium, with extra fine particles for powder.

### Cited Findings
- READ (Bifrost): for final rendering, cache particles with `file_cache` (optionally strip properties with `split_points_by_material` and `erase_component_properties`); for meshing use `points_to_volume` then `volume_to_mesh`, adjust `point_size` with `set_geo_property` before `points_to_volume`, and refine with `smooth_voxel_property`. No recommended point size is given. — [Set up a granular simulation](https://help.autodesk.com/cloudhelp/ENU/Bifrost-Common/files/simulate-dynamic-effects/create-mpm-simulations/Bifrost_Common_simulate_dynamic_effects_create_mpm_simulations_set_up_a_granular_simulation_html.html)
- READ (Bifrost): `particle_display_scale` only changes how large particles look, not the simulation; simulated particle size follows `detail_size`. With the `chunky` (FLIP) style, use `point_render_velocity` for motion blur. — [source_mpm_snow reference](https://help.autodesk.com/cloudhelp/2024/ENU/Bifrost-Common/files/reference/mpm/Bifrost_Common_reference_mpm_source_mpm_snow_html.html); [mpm_solver_settings reference](https://help.autodesk.com/cloudhelp/2025/ENU/Bifrost-Common/files/reference/Simulation/MPM/Bifrost_Common_reference_Simulation_MPM_Simulation_MPM_mpm_solver_settings_html.html)
- READ (Arnold): Arnold's points shape renders as disks, spheres or quads; a search summary of the Arnold guide also says setting Min Pixel Width switches points to a volume mode with a Step Size control (I did not open this page myself). — [Arnold points shape](https://help.autodesk.com/cloudhelp/ENU/AR-Core/files/ac-shapes/arnold_user_guide_ac_shapes_ac_points_html.html)
- READ (Stomakhin 2013 rendering): particles are rasterised to the simulation grid with the same kernels as the solver, then rendered with a volumetric path tracer using a Henyey-Greenstein phase function with mean cosine g = 0.5, extinction coefficient sigma_t = 724 m^-1, and scattering albedo [0.9, 0.95, 1.0] (RGB). Grid density distinguishes loose from packed snow, "a rendering advantage over a surface or a purely point-based method". Aliasing at render time is listed as a limitation. — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- READ (Houdini rolling snowball example): build an SDF of the snow surface (MPM Surface), rasterise particles to a density grid using the SDF as a mask to clip fuzzy detail, emit a secondary POP sim for high-frequency detail, rasterise that too, and combine both density VDBs for rendering. — [SideFX MPM Configure Rolling Snowball](https://sidefx.com/docs/houdini/mpm/mpmconfigsnow.html)
- READ (Houdini snowplow tutorial): secondary particles rasterised at 0.8 to 1.2 times particle pscale; pscale 0.0012 for that camera; secondary count kept within about 10M; snow rendered with a cloud (volume) material; avoid denoising during look development because it removes fine snow detail; extra "glint" disks scattered on the surface with a highly specular transparent material. — [SideFX MPM snowplow tutorial](https://www.sidefx.com/tutorials/mpm-snowplow/)

### Inferences
- The reference video's look (individually visible grains, hard-edged clumps, simple diffuse shading with soft shadows) is consistent with rendering the simulation particles directly as small spheres/points in Arnold with a plain white surface shader, or a mesh at a very small point size. This is my reading of the thumbnail; the author does not say.
- For reproducing that look from a custom simulator, rendering each particle as a sphere of radius around 0.5 to 1.0 times the particle spacing with a diffuse white material plus ambient occlusion / sky lighting would likely be closest to the video; a density-volume render will look softer and more like the Disney paper.

### Gaps
- No source states the renderer, point radius or shader used in the reference video.
- No Bifrost-specific Arnold recipe for snow (point radius, `aiStandardVolume` density, subsurface settings) was found.

## 5. Comparison: Stomakhin 2013 numbers and Houdini MPM snow

### Takeaway
The paper gives a complete starting parameter set and a six-way variation figure; the snowball drop in the paper used only 3.0e5 particles. Houdini's public docs describe the same parameters qualitatively and give a few example values (density 900, stiffness 28 for a rolling snowball) but not the snow preset's numeric defaults.

### Cited Findings

Stomakhin et al. 2013, Table 2 ("a useful starting point"), READ from the PDF text:

| Parameter | Symbol | Value |
|---|---|---|
| Critical compression | theta_c | 2.5e-2 |
| Critical stretch | theta_s | 7.5e-3 |
| Hardening coefficient | xi | 10 |
| Initial density | rho_0 | 4.0e2 kg/m^3 |
| Initial Young's modulus | E_0 | 1.4e5 Pa |
| Poisson's ratio | nu | 0.2 |

— [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)

Stomakhin et al. 2013, Figure 8 (snow block breaking over a wedge), READ directly from the figure image extracted from the PDF. Density and Poisson's ratio are not listed in the figure:

| Panel label | E_0 (Pa) | theta_c | theta_s | xi | Look in the figure (my description) |
|---|---|---|---|---|---|
| Reference | 1.4e5 | 2.5e-2 | 7.5e-3 | 10 | Medium chunks, some spray |
| Lower hardening | 1.4e5 | 2.5e-2 | 7.5e-3 | 5 | Larger chunky pieces, more ductile, snow stays draped on the wedge |
| Lower Young's modulus | 4.8e4 | 2.5e-2 | 7.5e-3 | 10 | Softer, rounder lumpy piles |
| Lower critical compression | 1.4e5 | 1.9e-2 | 7.5e-3 | 10 | Blocky, angular chunks with sharp faces |
| Lower critical compression & stretch | 1.4e5 | 1.9e-2 | 5.0e-3 | 10 | Smooth powdery piles, thin pouring streams |
| Lower critical stretch | 1.4e5 | 2.5e-2 | 5.0e-3 | 10 | Smoothest, most sand-like/powdery piles |

— [Stomakhin et al. 2013, Figure 8](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)

Other paper numbers, READ:
- Velocity update blends PIC and FLIP with alpha = 0.95 (95% FLIP). — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- 4 to 10 particles per grid cell for initially packed snow gave plausible results; particles were randomly seeded; no reseeding was needed. — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Time step: explicit integration often needed dt of about 1e-5 s; the semi-implicit scheme allowed dt of about 0.5e-3 s for all examples, with 10 to 30 conjugate residual iterations. — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Table 3 (8-core Xeon X5550): Snowball drop 3.0e5 particles, grid 600 x 300 x 600, 5.2 min/frame; Snowball smash 3.0e5 particles, grid 200 x 240 x 600, 7.3 min/frame; Double smash 6.0e5 particles, grid 800 x 300 x 800, 13.3 min/frame; Rolling snowball 7.2e6 particles, grid 200 x 240 x 470, 35.7 min/frame; Walking character 3.0e6 particles, grid 370 x 120 x 300, 15.7 min/frame. — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Collisions: all inelastic, against level sets, applied on the grid and again on particles. Coulomb friction with coefficient mu: if the tangential speed is at most mu times the normal closing speed the relative velocity is zeroed (stick), otherwise dynamic friction reduces the tangential velocity. A separate "sticky" mode zeroes relative velocity unconditionally for walls and overhangs; Figure 2 (snowball smash) compares sticky and non-sticky walls. No value of mu is given. — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- Limitation stated by the authors: parameters were tuned by hand and air interaction is neglected, which matters for powder snow. — [Stomakhin et al. 2013](https://www.math.ucdavis.edu/~jteran/papers/SSCTS13.pdf)
- A related Disney patent lists a different example set: E0 = 4.8e5, theta_c = 2.5e-2, theta_s = 5.0e-3, xi = 10 (from a search summary; I did not open the patent). — [US10019827](https://patents.google.com/patent/US10019827)

Houdini MPM (solver introduced in Houdini 20.5; the unversioned docs URL now serves later versions), READ:
- Snow uses the "Chunky" behaviour: elastic plus plastic, for "snow, soil, and concrete"; past a threshold it accumulates plastic deformation, causing volume loss and increased density. — [MPM Source node](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html)
- Material parameters and attribute names: Density (`density`), Critical Compression (`c_compress`, lower limit on J = det F before deformation becomes plastic), Critical Stretch (`c_stretch`, upper limit on J), Compression Hardening (`hardening`, raises stiffness as the material is plastically compressed), Stiffness (`E`, with a powers-of-10 multiplier; strongly affects sim speed), Volume Preservation (`nu`). The page lists no default numbers. — [MPM Source node](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsource.html)
- Rolling snowball example: Snow preset on both the ball and the slope; ball Density raised to 900 so it sinks into the slope; ball Stiffness raised to 28 so it holds its shape; initial velocity added (value not given); static collider with default settings. — [SideFX MPM Configure Rolling Snowball](https://sidefx.com/docs/houdini/mpm/mpmconfigsnow.html)
- Snowplow tutorial (Houdini 20.5): start from Snow preset with Chunky behaviour, "well balanced" and needing little change; stiffness is the main performance/look lever; real snow-to-ice density range quoted as about 300 to 917 kg/m^3; look development at about 7M points, final at 20 to 24M; MPM can reach about 80M points; final caches about 2 TB on an RTX 3090 with 128 GB RAM; collider stickiness is a continuous slider tuned per surface. — [SideFX MPM snowplow tutorial](https://www.sidefx.com/tutorials/mpm-snowplow/)
- Stretching (J above 1) is associated with fracturing, and SideFX suggests using J to drive secondary debris emission. — [Houdini MPM deformation gradient page](https://sidefx.com/docs/houdini/mpm/deformationgradient.html)

### Inferences
- Houdini's thresholds are defined on the volume ratio J, whereas the paper clamps each singular value of the elastic deformation gradient to [1 - theta_c, 1 + theta_s]. The numbers are therefore not directly interchangeable between the two.
- The Houdini "Stiffness 28" is almost certainly a mantissa used with the separate powers-of-10 Stiffness Multiplier, so it cannot be compared to 1.4e5 Pa without knowing the multiplier.
- Figure 8 suggests critical stretch is the most powerful single dial toward powder (both lower-theta_s panels lose their chunks), while lowering only critical compression gives the blockiest result. For powder plus clumps, a low theta_s matrix with noise-boosted stiffness/theta_s in blobs is the logical combination.
- The paper's snowball drop shows the look is achievable at modest particle counts (3.0e5) if the grid is fine relative to the ball; the reference video's grain count looks to be of a similar order or somewhat higher, but that is a visual guess.

### Gaps
- Numeric defaults of Houdini's Snow preset (critical compression, critical stretch, hardening, stiffness and multiplier, density, nu) are not in the pages I read; they need to be read from the node in Houdini. A search summary claimed the English rolling-snowball page omits the "Stiffness 28" line while my fetch of the same URL returned it, so that value should be re-checked against the live page.
- The paper does not give the snowball's radius, drop height, impact speed, grid spacing in metres or friction coefficient for the snowball drop/smash examples. Only grid dimensions in cells are given.
- The paper's supplementary technical report was not retrieved, so any extra parameter detail there is not covered.
- No SideFX source specifically about a snowball smash against a wall or ground (as opposed to the rolling snowball and snowplow) was found.
