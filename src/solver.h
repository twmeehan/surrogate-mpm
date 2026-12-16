// One function per MPM stage. Each launches CUDA kernels; nothing runs on the CPU.
#pragma once
#include "types.h"
#include <vector>

// state.cu
void allocate(Particles& p, int count);
void allocate(Grid& g, const SimParams& sp);
void release(Particles& p);
void release(Grid& g);
void init_scene(Particles& p, const SimParams& sp);   // allocates p and fills the scene
void init_scene(Particles& p, const SimParams& sp, const std::vector<Body>& bodies);

// p2g.cu
void clear_grid(Grid& g, const SimParams& sp);
float particle_top(const Particles& p, float* vmax);   // highest particle and fastest speed
void p2g(const Particles& p, Grid& g, const SimParams& sp);

// grid_update.cu -- the stage the surrogate replaces
void compute_grid_forces(const Particles& p, Grid& g, const SimParams& sp);
void grid_update_explicit(Grid& g, const SimParams& sp);
void grid_update_implicit(const Particles& p, Grid& g, const SimParams& sp, int max_iters);
void grid_update_surrogate(Grid& g, const SimParams& sp);
void implicit_stats(double* avg_iters, double* avg_residual);   // per solve, over the run
const ImplicitView& implicit_last();                            // the last implicit solve (read-only views)
void implicit_field_residuals(const Particles& p, const Grid& g, const SimParams& sp, double* rr_f, double* bb_f);

// collisions.cu
void probe_influence(const Particles& p, Grid& g, SimParams sp, int step);
void grid_contact(Grid& g, const SimParams& sp);   // contact between body fields only
void grid_collisions(Grid& g, const SimParams& sp);

// g2p.cu
void g2p(Particles& p, const Grid& g, const SimParams& sp);

// plasticity.cu
void update_plasticity(Particles& p, const SimParams& sp);

// solver.cu
void advect_particles(Particles& p, const SimParams& sp);
// With pair_dir set, the grid update's input and output are written there
// (see dump_grid_pair) under the step number pair_step.
void step(Particles& p, Grid& g, const SimParams& sp, GridUpdateMode mode,
          const char* pair_dir = nullptr, int pair_step = 0);

// io.cu
void dump_frame(const Particles& p, const Grid& g, int frame, const char* dir);      // for viewing
void dump_grid_pair(const Grid& g, const SimParams& sp, int step, const char* dir);  // training data
