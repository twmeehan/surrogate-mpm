// Shared data layout. All pointers are device (GPU) memory.
#pragma once
#include <cuda_runtime.h>
#include "scene.h"

struct SimParams {
    int   grid_res      = 128;      // nodes per unit length (dense grid); at 64 the ball does not break up
    float box_x         = 1.0f;     // length of the box along x; it is always 1 high (y)
    int   res_x         = 128;      // nodes along x = box_x * grid_res; y has grid_res nodes
    float box_z         = 1.0f;     // depth of the box along z; the scene is centred at z = box_z / 2
    int   res_z         = 128;      // nodes along z = box_z * grid_res
    int   active_j      = 0;        // grid layers (along y) in use this frame, set by the main loop; the layers above hold no snow and are skipped
    float dx            = 1.0f / 128;
    float dt            = 5e-5f;
    float gravity       = -9.81f;
    float flip_blend    = 0.95f;    // FLIP/PIC blend
    // The PIC part of the blend damps velocity a fixed amount per step, so the
    // damping per second depends on dt. With flip_ref > 0, flip_blend is taken
    // to be the blend for a step of flip_ref seconds and is rescaled to
    // flip_blend^(dt / flip_ref), which keeps the damping per second fixed.
    float flip_ref      = 0.0f;
    // Implicit grid update (implicit=1 on the command line): conjugate-residual
    // solve, stopped when the residual falls below imp_tol times the size of the
    // right-hand side or after imp_iters iterations. imp_beta = 1 is backward
    // Euler, 0.5 the trapezoidal rule.
    float imp_tol       = 1e-3f;
    float imp_iters     = 30.0f;
    float imp_beta      = 1.0f;
    // Yield-aware stiffness (imp_plastic=N, N extra solves per step). The plain
    // solve treats the snow as elastic for the whole step, so at a large step it
    // resists strain far past the yield limits and the snow cannot tear. Each
    // extra solve predicts every particle's strain from the current solution;
    // along any principal axis that would end beyond a yield limit the
    // stiffness is replaced by the plastic one: none in tension, and in
    // compression the hardening rate (crit_compress * hardening, as a fraction
    // of elastic) until hardening saturates.
    float imp_plastic   = 0.0f;
    float imp_tension   = 0.0f;     // fraction of the elastic stiffness kept along a strain that is tearing

    // Snow material (Stomakhin et al. 2013). The two critical values are tuned
    // from the paper's 2.5e-2 / 7.5e-3: whether the ball breaks up depends on
    // their ratio, and only a narrow band around 0.26 crumbles (higher gives a
    // solid dome, lower bursts apart).
    float youngs        = 1.4e5f;
    float poisson       = 0.2f;
    float hardening     = 10.0f;
    float crit_compress = 1.5e-2f;
    float crit_stretch  = 3.9e-3f;
    float density       = 400.0f;
    float max_hardening = 20.0f;    // cap on the hardening factor, keeps dt stable
    float min_hardening = 0.0f;     // floor on it: torn snow keeps this fraction of its stiffness
    // Internal damping in Pa*s (0 = off). Adds a viscous stress 2 * viscosity * (rate of
    // strain), which kills elastic ringing so snow lands dead instead of jiggling.
    // Needs apic=1 (it uses the APIC velocity gradient). Explicit stepping is only
    // stable for viscosity below about density * dx^2 / (6 * dt), roughly 80 at defaults.
    float viscosity     = 0.0f;

    // Shear damage for the default model (0 = off, as in the 2013 paper). Every bit
    // of plastic stretching, including shear, weakens the snow by exp(-damage * amount),
    // so sheared snow cracks into pieces instead of bending like dough.
    float damage        = 0.0f;

    // Chunky strength variation (Stomakhin et al. 2013 also randomise the
    // material). The starting shape is divided into irregular cells about
    // noise_scale across. Inside a cell the tensile yield strain is scaled up by as
    // much as 1 + 1.2 * noise; in the seams between cells (noise_seam wide, as
    // a fraction of noise_scale) it is scaled down to 1 - noise. The seams
    // tear first, so the snow breaks into clumps. 0 = uniform snow.
    float noise         = 0.0f;
    float noise_seam    = 0.15f;
    float noise_scale   = 0.03f;

    // Loose grains. In plain MPM, snow that has been torn apart keeps pushing
    // on its neighbours through the grid even when only a few particles are
    // left per cell, so debris settles as a puffed-up foam many times its real
    // volume. With loose > 0, a torn particle (plastic volume above 1) whose
    // local density has fallen below loose * density carries no stress: it
    // flies and falls as a free grain. Once grains pile back up past that
    // density they act as fresh loose snow with plastic volume loose_jp.
    // 0 = off. About 0.3 separates debris from the surface of intact snow.
    float loose         = 0.0f;
    // Brittle compaction. Hardening makes crushed snow the strongest part of
    // the body, so the core of an impact survives as one smooth lump. With
    // brittle > 0 the tensile yield strain of compacted snow is scaled by
    // exp(-brittle * (1 - J_p)), never below brittle_min: crushed snow stays
    // stiff but shatters when the load comes off. 0 = off.
    float brittle       = 0.0f;
    // Sticky far wall: packed snow freezes onto the +x wall. A wall node whose
    // density is above stick_wall * density is held still, so the compacted
    // centre of a splat stays on the wall while looser snow slides off. 0 = off.
    float stick_wall    = 0.0f;
    // Uneven stiffness (Stomakhin et al. 2013: "stiffness varied with a noise
    // pattern", snowballs "harder on the outside"). Each particle's elastic
    // moduli are scaled by exp(stiff_noise * n), n a smooth noise in [-1, 1]
    // with features about stiff_scale across, and, for the ball, by up to
    // 1 + shell in the outer third of the radius. Both 0 = uniform.
    float stiff_noise   = 0.0f;
    float stiff_scale   = 0.06f;
    float shell         = 0.0f;
    float brittle_min   = 0.03f;
    float loose_jp      = 1.1f;

    // Alternative material, model = 1: Non-Associated Cam-Clay plasticity
    // (Wolper et al. 2019, CD-MPM). Uses youngs, poisson and density from above;
    // the crit_* and *hardening values are ignored. Strength depends on pressure,
    // so broken snow still has friction and piles up instead of flowing.
    int   model         = 0;        // 0: Stomakhin 2013 (above), 1: Cam-Clay
    float cc_alpha0     = -0.02f;   // initial log of plastic volume; more negative = pre-compacted, stronger
    float cc_beta       = 0.3f;     // cohesion: tensile strength as a fraction of compressive strength
    float cc_xi         = 1.5f;     // hardening rate: how fast strength changes with compaction or dilation
    float cc_M          = 1.85f;    // friction: slope of the critical-state line
    float cc_alpha_max  = 0.0f;     // upper limit on the hardening state. At 0, loosened snow regains
                                    // strength as soon as it is pressed again (it piles); larger values
                                    // make it remember being pulled apart and flow until recompacted.

    // Particle/grid transfer: 0 = FLIP/PIC blend (flip_blend), 1 = APIC (Jiang et al. 2015)
    int   apic          = 0;

    float wall          = 3.0f / 64; // thickness of the solid border around the domain
    float friction      = 0.5f;     // Coulomb friction against the domain walls
    float sticky        = 1.0f;     // 1: snow that touches a wall sticks to it (no sliding, no lift-off)

    // Scene: a snowball thrown at the floor (scene 0), or a block of snow (scene 1).
    // Both use ball_x / ball_y as the centre and throw_vx / throw_vy as the
    // starting velocity; set those to 0 to simply drop the shape.
    int   scene         = 0;
    int   particles     = 500000;   // target count; the actual count is within about 1% of this
    float ball_radius   = 0.12f;
    float ball_x        = 0.30f;    // centre; z is always mid-domain
    float ball_y        = 0.60f;
    float throw_vx      = 2.0f;
    float throw_vy      = -8.0f;
    float block_w       = 0.20f;    // block size along x, y, z before tilting
    float block_h       = 0.36f;
    float block_d       = 0.20f;
    float block_tilt    = 0.0f;     // degrees, rotation about the z axis: lands on an edge

    // Scene file (scene_file=PATH, see scene.h): several snow bodies and up to
    // MAX_OBSTACLES static solid obstacles. Snow is pushed out of obstacles like
    // out of the walls: no motion into the surface, Coulomb friction along it.
    int      num_obstacles = 0;
    Obstacle obstacles[MAX_OBSTACLES];
    // Shifts the chunk and stiffness patterns and the particle jitter, so runs
    // with the same shapes differ in detail. 0 reproduces earlier runs.
    int   seed          = 0;
    // pair_solid=1: training pairs also carry the distance and direction to
    // the nearest solid surface at each node (format version + 10).
    int   pair_solid    = 0;
    // Contact between snow bodies. With fields > 1 each body is sent to its own
    // grid velocity field (body index modulo fields), so separate bodies no longer
    // merge on touching: where fields share a node they cannot move into each
    // other, slide with Coulomb friction contact_friction, and are free to separate
    // (Bardenhagen et al. 2000). Where they hit each other faster than
    // contact_vmin, a fraction contact_rest of the approach speed is reversed
    // instead of removed, so the surfaces spring back. Snow within one body
    // behaves as before. Set automatically for scene files with more than one
    // body (up to MAX_FIELDS); contact=0 turns it off.
    int   fields        = 1;
    float contact_friction = 0.3f;
    float contact_rest  = 0.0f;
    float contact_vmin  = 0.5f;
    // Release (needs fields): snow whose plastic volume J_p passes 1 + release has
    // torn apart. It moves for good from its body's field to that body's debris
    // field, keeps its momentum, and carries no tension from then on, so it is no
    // longer held back by its body and flies on (Homel & Herbold 2017 move failed
    // material to its own field in the same way). 0 = off.
    float release       = 0.0f;
    int   body_fields   = 1;        // fields 0 .. body_fields-1 hold intact snow; the rest are debris
    // Influence probe (diagnostic, implicit only): at the listed steps the solve
    // is also run with the velocity at the heaviest node nudged by probe_dv along
    // x, both solves converged tightly, and how far the change spreads is printed.
    int   probe_steps[4] = {-1, -1, -1, -1};
    float probe_dv      = 0.05f;
    // Particles per grid cell for scene files (0: spread sp.particles over the
    // bodies' total volume, so the density varies with the scene). The dataset
    // uses a fixed value so every scene is sampled alike.
    float ppc           = 0.0f;
};

// Structure-of-arrays, one entry per particle.
struct Particles {
    int     count  = 0;
    float3* pos    = nullptr;
    float3* vel    = nullptr;
    float*  mass   = nullptr;
    float*  volume = nullptr;
    float*  F_e    = nullptr;   // elastic deformation gradient, 9 floats each
    float*  F_p    = nullptr;   // plastic deformation gradient, 9 floats each
    float*  alpha  = nullptr;   // Cam-Clay hardening state (starts at cc_alpha0); in the default model, accumulated damage
    float*  C      = nullptr;   // APIC affine velocity matrix, 9 floats each
    float*  dens   = nullptr;   // local density from the grid, as a fraction of sp.density
    float*  stiff  = nullptr;   // per-particle multiplier on the elastic moduli (1 = nominal)
    float*  strength = nullptr; // per-particle multiplier on the yield strains (1 = nominal)
    int*    field  = nullptr;   // which grid velocity field the particle uses (0 unless sp.fields > 1)
};

// Dense grid, res_x * grid_res * res_z nodes.
#define MAX_FIELDS 4

// fields copies of each array, one after the other: field f of node n is at f * num_nodes + n.
struct Grid {
    int     num_nodes = 0;          // nodes per field
    int     fields    = 1;
    float*  mass      = nullptr;
    float3* vel       = nullptr;   // velocity after P2G (before grid update)
    float3* vel_new   = nullptr;   // velocity after grid update
    float3* force     = nullptr;
    float3* mpos      = nullptr;   // mass-weighted particle position (contact gap check)
};

enum class GridUpdateMode { Explicit, Implicit, Surrogate, Hybrid };

// What the last implicit solve did, exposed read-only for the dataset writer.
struct ImplicitView {
    bool valid = false;
    const float3* b = nullptr;          // right-hand side (v* after contact and wall/obstacle constraints), list nodes only
    const unsigned char* mask = nullptr;// per node: bit a = axis a held at b during the solve, list nodes only
    const int* list = nullptr;          // nodes with mass, all fields (index = field * num_nodes + node)
    int count = 0;
    const float* pc = nullptr;          // per particle: operator data of the final pass
    int pc_stride = 0;
    int iters[4] = {0, 0, 0, 0};        // iterations per pass
    int passes = 0, iters_total = 0;
    bool hit_max = false;               // last pass stopped at the iteration cap above tolerance
    bool converged = false;             // global: residual of the last pass below tolerance
    double rr = 0.0, bb = 0.0;          // mass-weighted squared norms of the residual and of b, all fields
    float tol = 0.0f, scale = 0.0f;     // tolerance, beta * dt^2
};

