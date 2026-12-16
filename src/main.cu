#include "solver.h"
#include "dataset.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
#include <cmath>

// Where a run writes, and what. The defaults reproduce the viewing run:
// particle frames in frames/, no training data.
struct Output {
    std::string dir          = ".";   // out=DIR: frames go to DIR/frames, pairs to DIR/pairs
    int         contact      = 1;     // contact=0: bodies in a scene file share one grid field and merge on touching
    int         pairs_every  = 0;     // pairs_every=N: write a training pair every N steps (0: none)
    int         write_frames = 1;     // write_frames=0: print the per-frame summary only
    float       implicit     = 1.0f;  // implicit grid update (the default); implicit=0: the explicit update
    std::string scene_file;           // scene_file=PATH: bodies and obstacles (see scene.h)
};

// Optional overrides on the command line, e.g.  ./build/mpm hardening=5 friction=0.3
static DatasetConfig ds;   // dataset=DIR and the ds_* options (see dataset.h)

static void apply_overrides(SimParams& sp, int& frames, float& fps, Output& out, int argc, char** argv) {
    float active_flag = 1.0f;
    struct { const char* name; float* value; } table[] = {
        {"dt", &sp.dt}, {"youngs", &sp.youngs}, {"poisson", &sp.poisson},
        {"hardening", &sp.hardening}, {"max_hardening", &sp.max_hardening},
        {"min_hardening", &sp.min_hardening},
        {"crit_compress", &sp.crit_compress}, {"crit_stretch", &sp.crit_stretch},
        {"friction", &sp.friction}, {"sticky", &sp.sticky}, {"flip_blend", &sp.flip_blend},
        {"ball_radius", &sp.ball_radius}, {"ball_x", &sp.ball_x}, {"ball_y", &sp.ball_y},
        {"throw_vx", &sp.throw_vx}, {"throw_vy", &sp.throw_vy},
        {"block_w", &sp.block_w}, {"block_h", &sp.block_h}, {"block_d", &sp.block_d},
        {"block_tilt", &sp.block_tilt}, {"box_x", &sp.box_x}, {"box_z", &sp.box_z},
        {"damage", &sp.damage}, {"brittle", &sp.brittle}, {"contact_friction", &sp.contact_friction}, {"contact_rest", &sp.contact_rest}, {"contact_vmin", &sp.contact_vmin}, {"release", &sp.release}, {"probe_dv", &sp.probe_dv}, {"stick_wall", &sp.stick_wall}, {"active", &active_flag}, {"implicit", &out.implicit}, {"imp_tol", &sp.imp_tol}, {"imp_iters", &sp.imp_iters}, {"imp_beta", &sp.imp_beta}, {"imp_plastic", &sp.imp_plastic}, {"flip_ref", &sp.flip_ref}, {"imp_tension", &sp.imp_tension}, {"stiff_noise", &sp.stiff_noise}, {"stiff_scale", &sp.stiff_scale}, {"shell", &sp.shell}, {"brittle_min", &sp.brittle_min}, {"noise", &sp.noise}, {"noise_seam", &sp.noise_seam}, {"loose", &sp.loose}, {"loose_jp", &sp.loose_jp}, {"noise_scale", &sp.noise_scale}, {"viscosity", &sp.viscosity}, {"cc_alpha0", &sp.cc_alpha0}, {"cc_beta", &sp.cc_beta}, {"cc_xi", &sp.cc_xi}, {"cc_M", &sp.cc_M}, {"cc_alpha_max", &sp.cc_alpha_max},
    };
    for (int a = 1; a < argc; ++a) {
        const char* eq = std::strchr(argv[a], '=');
        bool known = false;
        if (eq) {
            std::string key(argv[a], eq - argv[a]);
            if (key == "frames") { frames = std::atoi(eq + 1); known = true; }
            if (key == "grid_res") {
                sp.grid_res = std::atoi(eq + 1); sp.dx = 1.0f / sp.grid_res; known = true;
            }
            if (key == "particles") { sp.particles = std::atoi(eq + 1); known = true; }
            if (key == "ppc")       { sp.ppc = (float)std::atof(eq + 1); known = true; }
            if (key == "apic") { sp.apic = std::atoi(eq + 1); known = true; }
            if (key == "model") {            // model=snow (Stomakhin 2013, default) or model=camclay
                std::string v(eq + 1);
                if (v == "snow" || v == "camclay") { sp.model = v == "camclay"; known = true; }
            }
            if (key == "scene") {            // scene=ball (default) or scene=block
                std::string v(eq + 1);
                if (v == "ball" || v == "block") { sp.scene = v == "block"; known = true; }
            }
            if (key == "fps")    { fps = (float)std::atof(eq + 1); known = true; }
            if (key == "out")          { out.dir = eq + 1; known = true; }
            if (key == "scene_file")   { out.scene_file = eq + 1; known = true; }
            if (key == "seed")         { sp.seed = std::atoi(eq + 1); known = true; }
            if (key == "contact")      { out.contact = std::atoi(eq + 1); known = true; }
            if (key == "pair_solid")   { sp.pair_solid = std::atoi(eq + 1); known = true; }
            if (key == "probe") {          // probe=STEP[,STEP...] (up to 4)
                const char* c = eq + 1;
                for (int k = 0; k < 4 && *c; ++k) {
                    sp.probe_steps[k] = std::atoi(c);
                    const char* comma = std::strchr(c, ',');
                    if (!comma) break;
                    c = comma + 1;
                }
                known = true;
            }
            if (key == "pairs_every")  { out.pairs_every = std::atoi(eq + 1); known = true; }
            if (key == "dataset")      { ds.dir = eq + 1; known = true; }
            struct { const char* name; int* value; } ints[] = {
                {"traj", &ds.traj}, {"ds_pad", &ds.pad}, {"ds_target", &ds.target}, {"ds_max_samples", &ds.max_samples},
                {"ds_min_gap", &ds.min_gap}, {"ds_max_gap", &ds.max_gap}, {"ds_op_every", &ds.op_every},
                {"ds_verify", &ds.verify}, {"ds_half_target", &ds.half_target}, {"ds_checksum", &ds.checksum}};
            for (auto& t : ints) if (key == t.name) { *t.value = std::atoi(eq + 1); known = true; }
            struct { const char* name; float* value; } fl[] = {
                {"ds_wmean", &ds.wmean}, {"ds_w_flight", &ds.w_flight}, {"ds_w_impact", &ds.w_impact},
                {"ds_w_deform", &ds.w_deform}, {"ds_w_contact", &ds.w_contact}, {"ds_w_settle", &ds.w_settle},
                {"ds_settle_speed", &ds.settle_speed}, {"ds_impact_speed", &ds.impact_speed}, {"ds_yield_frac", &ds.yield_frac}};
            for (auto& t : fl) if (key == t.name) { *t.value = (float)std::atof(eq + 1); known = true; }
            if (key == "write_frames") { out.write_frames = std::atoi(eq + 1); known = true; }
            for (auto& t : table)
                if (key == t.name) { *t.value = (float)std::atof(eq + 1); known = true; }
        }
        if (!known) { std::printf("unknown option: %s\n", argv[a]); std::exit(1); }
    }
    // Implicit defaults: 8x the explicit time step, with two yield-aware passes
    // (validated against the explicit final on the high-resolution drop):
    // the explicit step for this grid is 5e-5 * 128 / grid_res. Any of dt, flip_ref
    // or imp_plastic given on the command line is kept as given.
    if (out.implicit > 0.5f) {
        auto given = [&](const char* key) {
            const size_t n = std::strlen(key);
            for (int a = 1; a < argc; ++a)
                if (std::strncmp(argv[a], key, n) == 0 && argv[a][n] == '=') return true;
            return false;
        };
        const float dt_explicit = 5e-5f * 128.0f / sp.grid_res;
        if (!given("dt"))          sp.dt = 8.0f * dt_explicit;
        if (!given("flip_ref"))    sp.flip_ref = dt_explicit;
        if (!given("imp_plastic")) sp.imp_plastic = 2.0f;
    }
    if (sp.flip_ref > 0.0f) sp.flip_blend = std::pow(sp.flip_blend, sp.dt / sp.flip_ref);
    if (active_flag < 0.5f) sp.active_j = -1;      // active=0: process the whole grid every step
    sp.res_x = (int)(sp.box_x * sp.grid_res + 0.5f);     // after the loop: either option may come first
    sp.res_z = (int)(sp.box_z * sp.grid_res + 0.5f);
}

int main(int argc, char** argv) {
    SimParams sp;
    Particles particles;
    Grid grid;

    int   frames = 120;
    bool  active_layers = true;   // active=0 processes the whole grid every step
    float fps    = 60;      // output frames per simulated second; 240 gives 4x slow motion
    Output out;
    apply_overrides(sp, frames, fps, out, argc, argv);
    if (sp.active_j < 0 || out.pairs_every > 0) active_layers = false;
    const std::string frame_dir = out.dir + "/frames", pair_dir = out.dir + "/pairs";

    std::vector<Body> bodies;
    SceneSpec scene;
    if (!out.scene_file.empty()) {
        std::string err;
        if (!read_scene(out.scene_file, scene, err)) { std::printf("%s\n", err.c_str()); return 1; }
        sp.num_obstacles = (int)scene.obstacles.size();
        for (int i = 0; i < sp.num_obstacles; ++i) sp.obstacles[i] = scene.obstacles[i];
        bodies = scene.bodies;
        if (!bodies.empty()) sp.scene = 2;    // per-body shapes; the ball-only shell option is off
        std::printf("scene %s: %d bodies, %d obstacles%s\n", out.scene_file.c_str(), (int)bodies.size(), sp.num_obstacles,
                    scene.moving() ? " (some moving)" : "");
    }
    if (sp.release > 0.0f) {                   // one field per body plus a debris field per body
        sp.body_fields = std::min(std::max((int)bodies.size(), 1), MAX_FIELDS / 2);
        sp.fields = 2 * sp.body_fields;
        if (out.pairs_every > 0) {
            std::printf("training pairs do not support several grid fields yet\n");
            return 1;
        }
        std::printf("release: J_p above %.3f moves snow to debris fields; %d grid fields, contact friction %.2f\n", 1.0f + sp.release, sp.fields, sp.contact_friction);
    } else if (out.contact != 0 && bodies.size() > 1) {
        sp.fields = std::min((int)bodies.size(), MAX_FIELDS);
        sp.body_fields = sp.fields;
        if (out.pairs_every > 0) {
            std::printf("training pairs do not support contact between bodies yet; add contact=0 to merge the bodies instead\n");
            return 1;
        }
        std::printf("contact: %d grid fields, friction %.2f, restitution %.2f above %.2f m/s\n", sp.fields, sp.contact_friction, sp.contact_rest, sp.contact_vmin);
    }
    allocate(grid, sp);
    if (bodies.empty()) init_scene(particles, sp);   // allocates and fills the particles
    else                init_scene(particles, sp, bodies);
    std::printf("%d particles\n", particles.count);
    if (out.implicit > 0.5f) std::printf("implicit update: dt %.3g, flip_ref %.3g, imp_plastic %g\n", sp.dt, sp.flip_ref, sp.imp_plastic);
    else                     std::printf("explicit update: dt %.3g\n", sp.dt);

    const float frame_dt        = 1.0f / fps;
    const int   steps_per_frame = (int)(frame_dt / sp.dt);
    const bool  moving          = scene.moving();

    if (!ds.dir.empty()) {
        if (out.implicit < 0.5f) { std::printf("dataset needs the implicit update\n"); return 1; }
        ds.expected_steps = (long)frames * steps_per_frame;
        dataset_begin(ds, sp, particles, grid);
    }
    const auto wall_start = std::chrono::steady_clock::now();

    int step_number = 0;
    sp.active_j = sp.grid_res;
    for (int f = 0; f < frames; ++f) {
        // Skip the grid layers above the snow. The margin covers the furthest
        // any particle could rise before the next frame (twice its speed, in
        // case an impact redirects and speeds it up) plus the stencil.
        if (active_layers) {
            float vmax = 0.0f;
            const float top = particle_top(particles, &vmax) + 2.0f * vmax * frame_dt + 5.0f * sp.dx;
            const int want = std::min(sp.grid_res, (int)std::ceil(top / sp.dx));
            if (want < sp.active_j) {          // shrinking: zero the layers being dropped
                sp.active_j = sp.grid_res;
                clear_grid(grid, sp);
            }
            sp.active_j = want;
        }
        for (int s = 0; s < steps_per_frame; ++s, ++step_number) {
            if (moving)                         // moving obstacles: position and velocity at the start of this step
                for (int o = 0; o < sp.num_obstacles; ++o)
                    sp.obstacles[o] = obstacle_at(scene.obstacles[o], scene.motions[o], step_number * sp.dt);
            const bool pair = out.pairs_every > 0 && step_number % out.pairs_every == 0;
            step(particles, grid, sp, out.implicit > 0.5f ? GridUpdateMode::Implicit : GridUpdateMode::Explicit,
                 pair ? pair_dir.c_str() : nullptr, step_number);
        }
        cudaDeviceSynchronize();
        dump_frame(particles, grid, f, out.write_frames ? frame_dir.c_str() : nullptr);
        if (f == 0 && moving && out.write_frames) {   // simulated time per frame, so the renderer can place moving obstacles
            std::string path = frame_dir + "/frame_time.txt";
            if (FILE* ft = std::fopen(path.c_str(), "w")) { std::fprintf(ft, "%.9g\n", steps_per_frame * sp.dt); std::fclose(ft); }
        }
    }

    dataset_end(std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count());
    if (out.implicit > 0.5f) {
        double it = 0.0, res = 0.0;
        implicit_stats(&it, &res);
        std::printf("implicit: %.2f iterations per step, mean final residual %.2e\n", it, res);
    }
    // Remove frames left over from an earlier, longer run.
    for (int f = frames; out.write_frames; ++f) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%04d.bin", frame_dir.c_str(), f);
        if (std::remove(path) != 0) break;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) std::printf("CUDA error: %s\n", cudaGetErrorString(err));

    release(particles);
    release(grid);
    return 0;
}
