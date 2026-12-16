#include "solver.h"
#include "dataset.h"

__global__ void advect_kernel(Particles p, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    // Move with the particle velocity, then keep the particle (and so its
    // 3x3x3 stencil) inside the grid. Grid collisions should already stop
    // particles well before this limit; the clamp is only a safety net.
    const float lo = 1.5f * sp.dx, hi = (sp.grid_res - 2.5f) * sp.dx, hi_x = (sp.res_x - 2.5f) * sp.dx, hi_z = (sp.res_z - 2.5f) * sp.dx;
    p.pos[i].x = fminf(fmaxf(p.pos[i].x + sp.dt * p.vel[i].x, lo), hi_x);
    p.pos[i].y = fminf(fmaxf(p.pos[i].y + sp.dt * p.vel[i].y, lo), hi);
    p.pos[i].z = fminf(fmaxf(p.pos[i].z + sp.dt * p.vel[i].z, lo), hi_z);
    // Same safety net for obstacles: a particle that has crossed a surface is
    // put back on it. The grid response should make this rare.
    if (sp.num_obstacles > 0) {
        float nx, ny, nz;
        const float d = scene_sdf(sp.obstacles, sp.num_obstacles, p.pos[i].x, p.pos[i].y, p.pos[i].z, &nx, &ny, &nz);
        if (d < 0.0f) { p.pos[i].x -= d * nx; p.pos[i].y -= d * ny; p.pos[i].z -= d * nz; }
    }
}

void advect_particles(Particles& p, const SimParams& sp) {
    const int B = 256;
    advect_kernel<<<(p.count + B - 1) / B, B>>>(p, sp);
}

// One full MPM timestep.
void step(Particles& p, Grid& g, const SimParams& sp, GridUpdateMode mode,
          const char* pair_dir, int pair_step) {
    clear_grid(g, sp);
    p2g(p, g, sp);
    compute_grid_forces(p, g, sp);

    switch (mode) {
        case GridUpdateMode::Explicit:  grid_update_explicit(g, sp);          break;
        case GridUpdateMode::Implicit: {
            bool probe = false;
            for (int k = 0; k < 4; ++k) probe |= sp.probe_steps[k] == pair_step;
            if (probe) probe_influence(p, g, sp, pair_step);   // ends with the normal solve, tightly converged
            else       grid_update_implicit(p, g, sp, (int)sp.imp_iters);
            if (!probe && dataset_active()) dataset_after_solve(p, g, sp, pair_step);   // reads only
            break;
        }
        case GridUpdateMode::Surrogate: grid_update_surrogate(g, sp);         break;
        case GridUpdateMode::Hybrid:    // CNN guess, then a few real solver iterations
            grid_update_surrogate(g, sp);
            grid_update_implicit(p, g, sp, 3);
            break;
    }
    if (pair_dir) dump_grid_pair(g, sp, pair_step, pair_dir);

    grid_collisions(g, sp);
    g2p(p, g, sp);
    update_plasticity(p, sp);
    advect_particles(p, sp);
}
