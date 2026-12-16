// Training data for a learned warm start of the implicit grid solve.
//
// After each implicit solve the writer decides, from cheap GPU statistics,
// whether to keep this step. A kept step gives one record per snow body (grid
// field): a dense crop around that field's nodes with mass, padded and rounded
// up to multiples of 16, holding the solve's inputs, the velocity correction
// it produced and what is needed to rebuild and score it. Format: see
// dataset.cu and tools/dataset_format.md.
#pragma once
#include "types.h"
#include <string>

struct DatasetConfig {
    std::string dir;            // trajectory directory; empty = off
    int   traj        = 0;      // trajectory id, stored in every record
    int   pad         = 4;      // cells of padding around each field's bounding box
    int   target      = 100;    // samples wanted per trajectory (all fields share a step)
    int   max_samples = 200;    // hard cap
    int   min_gap     = 5;      // steps between samples, at least
    int   max_gap     = 250;    // a sample is forced after this many steps
    float wmean       = 1.0f;   // expected mean sampling weight per step (sets the budget)
    // sampling weight per phase (the highest of the fields' phases counts)
    float w_flight = 0.3f, w_impact = 6.0f, w_deform = 3.0f, w_contact = 1.5f, w_settle = 0.25f;
    // phase thresholds
    float settle_speed = 0.15f;     // m/s, mass-weighted rms speed below which a field is settling
    float impact_speed = 0.5f;      // m/s, touching something and faster than this: impact
    float yield_frac   = 0.02f;     // fraction of particles yielding: deformation
    int   op_every    = 0;      // write the particle operator state every n-th sample (0: never)
    int   verify      = 0;      // also write every nodal value of the field from the full grid (validation)
    int   half_target = 0;      // store the target in fp16 (default fp32)
    int   checksum    = 0;      // check that collection leaves the simulation state untouched
    long  expected_steps = 0;   // set by main
};

void dataset_begin(const DatasetConfig& cfg, const SimParams& sp, const Particles& p, const Grid& g);
// Call right after the implicit solve, before collisions. Reads only.
void dataset_after_solve(const Particles& p, const Grid& g, const SimParams& sp, int step);
void dataset_end(double wall_seconds);
bool dataset_active();
