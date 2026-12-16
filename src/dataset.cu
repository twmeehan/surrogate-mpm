// Training data for a learned warm start of the implicit grid solve (see dataset.h).
//
// Everything that touches simulation data runs in CUDA kernels and only reads
// it: the per-step statistics, the bounding boxes, the crop features, the
// packing and the operator dump. The host decides when to sample, copies the
// packed crops back and hands them to a writer thread that compresses (zlib)
// and writes them, so file I/O never blocks the simulation.
//
// Per trajectory directory:
//   samples.bin   records: RecordHeader, then its compressed blocks
//   index.jsonl   one line per record (header values and file offset)
//   operator.bin  optional: particle state that defines the implicit operator
//   stats.json    summary of the run (written at the end)
#include "dataset.h"
#include "solver.h"
#include "stencil.h"
#include "svd.h"
#include <cuda_fp16.h>
#include <zlib.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

const int K  = 14;    // particle features scattered to the grid (mass-weighted means)
const int C  = 36;    // input channels
const int NS = 9;     // statistics per field per step

// Input channels, in order (all fp16, channel-major, x fastest, then y, then z):
//   0      mass / (density dx^3)
//   1-3    b: the solve's right-hand side and starting guess (v* after body
//          contact and wall/obstacle constraints), m/s
//   4-6    dt * force / mass, m/s
//   7-9    1 where that velocity component is held at b during the solve
//   10     elastic stiffness factor: hardening * stiffness noise (0 for loose grains)
//   11     log J_p (plastic volume change)
//   12     J_e - 1 (elastic volume change)
//   13-18  elastic left stretch V - I, symmetric: xx yy zz xy xz yz
//   19     tension headroom: (1 + crit_stretch * strength) - largest stretch
//   20     compression headroom: smallest stretch - (1 - crit_compress)
//   21     tensile strength multiplier (chunk noise)
//   22     fraction of loose grains
//   23     fraction of snow whose hardening is inside its clamp (it can still harden)
//   24     signed distance to the nearest solid (walls, obstacles), cells, clamped to +-16
//   25-27  outward normal of that solid
//   28-30  velocity of that solid, m/s
//   31     mass of the other fields / (density dx^3)
//   32-34  mass-weighted b of the other fields, m/s
//   35     1 where the node has mass (the solve's unknowns); edge nodes can
//          hold masses far below fp16 range, so channel 0 alone can read 0
// Channels 10-23 are particle values averaged with the transfer weights times
// particle mass; 0 where the node has no mass.

#pragma pack(push, 1)
struct RecordHeader {
    char     magic[4];              // "MPMS"
    int32_t  version;               // 1
    int32_t  traj, field, fields, step, sample;
    float    time, dt, dx, density;
    int32_t  grid[3];               // nodes along x, y, z of the full grid
    int32_t  origin[3], size[3];    // crop: first node and node count along x, y, z
    int32_t  channels;
    int32_t  target_dtype;          // 0 fp32, 1 fp16
    int32_t  active_in_crop, active_in_field;
    int32_t  particles;             // particles of this field
    int32_t  iters[4], passes, iters_total, hit_max, converged_global, converged_field;
    double   rr_global, bb_global, rr_field, bb_field;
    float    tol;
    int32_t  phase, phase_flags;
    float    speed, corr, solid_frac, contact_frac, yield_frac, loose_frac;
    int32_t  op_written;            // operator state for this record is in operator.bin
    int32_t  nblocks;               // input, target, recon, [verify]
    uint64_t comp[4], raw[4];       // compressed and raw byte sizes of the blocks
};
constexpr int OP_FLOATS = 39;      // floats per particle in operator.bin (37 in version 1)

struct OpHeader {
    char     magic[4];              // "MPMO"
    int32_t  version;               // 1
    int32_t  traj, field, step, sample, count, floats;   // floats per particle (37)
    float    scale, dt, dx;         // beta dt^2
    uint64_t comp, raw;
};
#pragma pack(pop)

struct Crop { int org[3], size[3], vol, off; };    // off: start in the feature buffer (floats)
struct Crops { Crop c[MAX_FIELDS]; };

DatasetConfig cfg;
bool on = false;
std::string samples_path, index_path, op_path;

// device buffers
double* d_stats = nullptr;
int*    d_bbox  = nullptr;
int*    d_count = nullptr;
float*  d_feat  = nullptr;  size_t feat_cap = 0;
__half* d_in    = nullptr;  size_t in_cap = 0;
float*  d_tgt   = nullptr;  size_t tgt_cap = 0;
float*  d_rec   = nullptr;  size_t rec_cap = 0;
float*  d_ver   = nullptr;  size_t ver_cap = 0;
float*  d_op    = nullptr;  size_t op_cap = 0;
unsigned long long* d_hash = nullptr;

template <typename T> void ensure(T*& p, size_t& cap, size_t n) {
    if (n <= cap) return;
    cudaFree(p);
    cudaMalloc(&p, n * sizeof(T));
    cap = n;
}

// sampling state and statistics
long   steps = 0;
int    samples = 0, since = 1 << 30;
double budget_acc = 0.0, weight_sum = 0.0;
double hook_seconds = 0.0;
std::map<int, long> iter_hist;
long   phase_steps[5] = {0}, phase_samples[5] = {0};
long   unconverged_steps = 0, hitmax_steps = 0, unconverged_records = 0;
long   checksum_checks = 0, checksum_mismatch = 0;
std::vector<int>    crop_dims;      // 3 per record
std::vector<int>    active_nodes;
std::vector<double> empty_frac;
long   total_raw = 0;

// writer thread
struct Job {
    bool op = false;
    RecordHeader h{};
    OpHeader oh{};
    std::vector<std::vector<uint8_t>> blocks;
    std::string index_extra;
};
std::deque<Job*> queue;
std::mutex mtx;
std::condition_variable cv_work, cv_space;
bool stop_writer = false;
std::thread writer;
FILE* f_samples = nullptr; FILE* f_index = nullptr; FILE* f_op = nullptr;
uint64_t samples_offset = 0, op_offset = 0;
uint64_t total_comp = 0, op_comp = 0;
long records_written = 0, op_records = 0;

std::vector<uint8_t> deflate(const std::vector<uint8_t>& raw) {
    uLongf n = compressBound(raw.size());
    std::vector<uint8_t> out(n);
    if (compress2(out.data(), &n, raw.data(), raw.size(), 1) != Z_OK) { std::printf("zlib failed\n"); std::exit(1); }
    out.resize(n);
    return out;
}

void writer_loop() {
    for (;;) {
        Job* j = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_work.wait(lk, [] { return stop_writer || !queue.empty(); });
            if (queue.empty()) return;
            j = queue.front(); queue.pop_front();
        }
        cv_space.notify_all();
        if (j->op) {
            std::vector<uint8_t> c = deflate(j->blocks[0]);
            j->oh.raw = j->blocks[0].size(); j->oh.comp = c.size();
            std::fwrite(&j->oh, sizeof(OpHeader), 1, f_op);
            std::fwrite(c.data(), 1, c.size(), f_op);
            op_offset += sizeof(OpHeader) + c.size(); op_comp += c.size(); ++op_records;
        } else {
            std::vector<std::vector<uint8_t>> c;
            for (size_t b = 0; b < j->blocks.size(); ++b) {
                c.push_back(deflate(j->blocks[b]));
                j->h.raw[b] = j->blocks[b].size(); j->h.comp[b] = c.back().size();
            }
            const uint64_t at = samples_offset;
            std::fwrite(&j->h, sizeof(RecordHeader), 1, f_samples);
            uint64_t bytes = sizeof(RecordHeader);
            for (auto& v : c) { std::fwrite(v.data(), 1, v.size(), f_samples); bytes += v.size(); }
            samples_offset += bytes; total_comp += bytes; ++records_written;
            const RecordHeader& h = j->h;
            std::fprintf(f_index,
                "{\"offset\": %llu, \"bytes\": %llu, \"traj\": %d, \"field\": %d, \"step\": %d, \"sample\": %d, \"time\": %.6f, "
                "\"origin\": [%d, %d, %d], \"size\": [%d, %d, %d], \"active_in_crop\": %d, \"active_in_field\": %d, "
                "\"particles\": %d, \"iters\": [%d, %d, %d], \"iters_total\": %d, \"hit_max\": %d, \"converged_global\": %d, "
                "\"converged_field\": %d, \"rel_res_global\": %.4e, \"rel_res_field\": %.4e, \"phase\": %d, \"phase_flags\": %d, "
                "\"speed\": %.4f, \"corr\": %.5f, \"solid_frac\": %.4f, \"contact_frac\": %.4f, \"yield_frac\": %.4f, "
                "\"loose_frac\": %.4f, \"op\": %d%s}\n",
                (unsigned long long)at, (unsigned long long)bytes, h.traj, h.field, h.step, h.sample, h.time,
                h.origin[0], h.origin[1], h.origin[2], h.size[0], h.size[1], h.size[2], h.active_in_crop, h.active_in_field,
                h.particles, h.iters[0], h.iters[1], h.iters[2], h.iters_total, h.hit_max, h.converged_global,
                h.converged_field, h.bb_global > 0 ? std::sqrt(h.rr_global / h.bb_global) : 0.0,
                h.bb_field > 0 ? std::sqrt(h.rr_field / h.bb_field) : 0.0, h.phase, h.phase_flags,
                h.speed, h.corr, h.solid_frac, h.contact_frac, h.yield_frac, h.loose_frac, h.op_written,
                j->index_extra.c_str());
        }
        delete j;
    }
}

void enqueue(Job* j) {
    std::unique_lock<std::mutex> lk(mtx);
    cv_space.wait(lk, [] { return queue.size() < 12; });     // bound host memory
    queue.push_back(j);
    cv_work.notify_one();
}

// ---------------------------------------------------------------------------
// Kernels (read-only on simulation data)

// Per field: [0] mass, [1] mass |b|^2, [2] mass |x - b|^2, [3] nodes, [4] held nodes,
// [5] nodes shared with another field, [6] particles, [7] yielding, [8] loose.
__global__ void node_stats_kernel(Grid g, const int* list, int count, const float3* b, const unsigned char* mask,
                                  double* out, int F) {
    __shared__ float sh[MAX_FIELDS * 6];
    if (threadIdx.x < MAX_FIELDS * 6) sh[threadIdx.x] = 0.0f;
    __syncthreads();
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count) {
        const int n = list[t], N = g.num_nodes, f = n / N, nn = n - f * N;
        const float m = g.mass[n];
        const float3 x = g.vel_new[n], v = b[n];
        const float dx = x.x - v.x, dy = x.y - v.y, dz = x.z - v.z;
        bool shared = false;
        for (int q = 0; q < F; ++q) if (q != f && g.mass[q * N + nn] > 0.0f) shared = true;
        atomicAdd(&sh[f * 6 + 0], m);
        atomicAdd(&sh[f * 6 + 1], m * (v.x * v.x + v.y * v.y + v.z * v.z));
        atomicAdd(&sh[f * 6 + 2], m * (dx * dx + dy * dy + dz * dz));
        atomicAdd(&sh[f * 6 + 3], 1.0f);
        if (mask[n]) atomicAdd(&sh[f * 6 + 4], 1.0f);
        if (shared)  atomicAdd(&sh[f * 6 + 5], 1.0f);
    }
    __syncthreads();
    if (threadIdx.x < F * 6) {
        const int f = threadIdx.x / 6, k = threadIdx.x % 6;
        if (sh[threadIdx.x] != 0.0f) atomicAdd(&out[f * NS + k], (double)sh[threadIdx.x]);
    }
}

__global__ void particle_stats_kernel(Particles p, const float* pc, int stride, double* out, int F) {
    __shared__ float sh[MAX_FIELDS * 3];
    if (threadIdx.x < MAX_FIELDS * 3) sh[threadIdx.x] = 0.0f;
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.count) {
        const int f = min(p.field[i], F - 1);
        const float* c = pc + (size_t)stride * i;
        const bool loose = c[24] == 0.0f && c[25] == 0.0f;
        const bool yielding = !loose && (c[27] != 0.0f || c[34] != 0.0f || c[41] != 0.0f);
        atomicAdd(&sh[f * 3 + 0], 1.0f);
        if (yielding) atomicAdd(&sh[f * 3 + 1], 1.0f);
        if (loose)    atomicAdd(&sh[f * 3 + 2], 1.0f);
    }
    __syncthreads();
    if (threadIdx.x < F * 3) {
        const int f = threadIdx.x / 3, k = threadIdx.x % 3;
        if (sh[threadIdx.x] != 0.0f) atomicAdd(&out[f * NS + 6 + k], (double)sh[threadIdx.x]);
    }
}

// Bounding box of each field's nodes with mass: [lo x y z, hi x y z] per field.
__global__ void bbox_kernel(const int* list, int count, int N, SimParams sp, int* bb) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int n = list[t], f = n / N, nn = n - f * N;
    const int idx[3] = {nn % sp.res_x, (nn / sp.res_x) % sp.grid_res, nn / (sp.res_x * sp.grid_res)};
    for (int a = 0; a < 3; ++a) {
        atomicMin(&bb[f * 6 + a], idx[a]);
        atomicMax(&bb[f * 6 + 3 + a], idx[a]);
    }
}

// Mass-weighted particle features scattered into each field's crop (channel-major).
__global__ void features_kernel(Particles p, SimParams sp, Crops crops, float* feat) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    const int f = p.field[i];
    if (f >= MAX_FIELDS) return;
    const Crop c = crops.c[f];
    if (c.vol == 0) return;

    const float* F = &p.F_e[9 * i];
    const float J_p = det3(&p.F_p[9 * i]);
    const float hraw = expf(sp.hardening * (1.0f - J_p) - sp.damage * p.alpha[i]);
    const float h = fminf(fmaxf(hraw, sp.min_hardening), sp.max_hardening);
    const bool loose = sp.loose > 0.0f && p.dens[i] < sp.loose && J_p > 1.02f;
    float U[9], S[3], V[9];
    svd3(F, U, S, V);
    float smax = fmaxf(S[0], fmaxf(S[1], S[2])), smin = fminf(S[0], fminf(S[1], S[2]));
    float cs = sp.crit_stretch * p.strength[i];
    if (sp.brittle > 0.0f) cs *= fmaxf(expf(-sp.brittle * fmaxf(1.0f - J_p, 0.0f)), sp.brittle_min);
    if (f >= sp.body_fields) cs = 0.0f;
    float q[K];
    q[0] = loose ? 0.0f : h * p.stiff[i];
    q[1] = logf(fmaxf(J_p, 1e-6f));
    q[2] = det3(F) - 1.0f;
    float Vl[9];                                    // left stretch U S U^T
    for (int r = 0; r < 3; ++r)
    for (int s = 0; s < 3; ++s)
        Vl[3 * r + s] = U[3 * r] * S[0] * U[3 * s] + U[3 * r + 1] * S[1] * U[3 * s + 1] + U[3 * r + 2] * S[2] * U[3 * s + 2];
    q[3] = Vl[0] - 1.0f; q[4] = Vl[4] - 1.0f; q[5] = Vl[8] - 1.0f;
    q[6] = Vl[1]; q[7] = Vl[2]; q[8] = Vl[5];
    q[9]  = 1.0f + cs - smax;
    q[10] = smin - (1.0f - sp.crit_compress);
    q[11] = p.strength[i];
    q[12] = loose ? 1.0f : 0.0f;
    q[13] = (hraw > sp.min_hardening && hraw < sp.max_hardening) ? 1.0f : 0.0f;

    const float pm = p.mass[i];
    Stencil st = make_stencil(p.pos[i], sp);
    for (int cz = 0; cz < 3; ++cz)
    for (int cy = 0; cy < 3; ++cy)
    for (int cx = 0; cx < 3; ++cx) {
        const int li = st.base[0] + cx - c.org[0], lj = st.base[1] + cy - c.org[1], lk = st.base[2] + cz - c.org[2];
        if (li < 0 || lj < 0 || lk < 0 || li >= c.size[0] || lj >= c.size[1] || lk >= c.size[2]) continue;
        const int v = (lk * c.size[1] + lj) * c.size[0] + li;
        const float w = st.w[0][cx] * st.w[1][cy] * st.w[2][cz] * pm;
        for (int k = 0; k < K; ++k) atomicAdd(&feat[c.off + (size_t)k * c.vol + v], w * q[k]);
    }
}

// Nearest solid at a node: the six box walls and the obstacles (as in io.cu).
__device__ float solid_at_node(int i, int j, int k, const SimParams& sp, float* n, float* vel) {
    const float x[3] = {i * sp.dx, j * sp.dx, k * sp.dx};
    const float hi[3] = {(sp.res_x - 1) * sp.dx - sp.wall, (sp.grid_res - 1) * sp.dx - sp.wall, (sp.res_z - 1) * sp.dx - sp.wall};
    float best = 1e30f;
    n[0] = 0; n[1] = 1; n[2] = 0; vel[0] = vel[1] = vel[2] = 0.0f;
    for (int a = 0; a < 3; ++a) {
        const float dlo = x[a] - sp.wall, dhi = hi[a] - x[a];
        if (dlo < best) { best = dlo; n[0] = n[1] = n[2] = 0; n[a] = 1; }
        if (dhi < best) { best = dhi; n[0] = n[1] = n[2] = 0; n[a] = -1; }
    }
    if (sp.num_obstacles > 0) {
        float ox, oy, oz; int w;
        const float d = scene_sdf(sp.obstacles, sp.num_obstacles, x[0], x[1], x[2], &ox, &oy, &oz, &w);
        if (d < best) {
            best = d; n[0] = ox; n[1] = oy; n[2] = oz;
            vel[0] = sp.obstacles[w].vx; vel[1] = sp.obstacles[w].vy; vel[2] = sp.obstacles[w].vz;
        }
    }
    return best;
}

__global__ void pack_kernel(Grid g, const float3* b, const unsigned char* mask, SimParams sp, Crop c, int f, int F,
                            const float* feat, __half* in, float* tgt, __half* tgt_h, float* rec, int* active) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= c.vol) return;
    const int li = v % c.size[0], lj = (v / c.size[0]) % c.size[1], lk = v / (c.size[0] * c.size[1]);
    const int gi = c.org[0] + li, gj = c.org[1] + lj, gk = c.org[2] + lk;
    const bool inside = gi >= 0 && gj >= 0 && gk >= 0 && gi < sp.res_x && gj < sp.grid_res && gk < sp.res_z;
    const int N = g.num_nodes;
    const int nn = inside ? node_index(gi, gj, gk, sp) : 0;
    const int n = f * N + nn;
    const float m = inside ? g.mass[n] : 0.0f;
    const float cell_mass = sp.density * sp.dx * sp.dx * sp.dx;
    float ch[C];
    for (int k = 0; k < C; ++k) ch[k] = 0.0f;
    float3 bv = make_float3(0, 0, 0), dv = make_float3(0, 0, 0);
    if (m > 0.0f) {
        bv = b[n];
        const float3 x = g.vel_new[n], fo = g.force[n];
        dv = make_float3(x.x - bv.x, x.y - bv.y, x.z - bv.z);
        ch[0] = m / cell_mass;
        ch[1] = bv.x; ch[2] = bv.y; ch[3] = bv.z;
        ch[4] = sp.dt * fo.x / m; ch[5] = sp.dt * fo.y / m; ch[6] = sp.dt * fo.z / m;
        const unsigned char mk = mask[n];
        ch[7] = (mk & 1) ? 1.0f : 0.0f; ch[8] = (mk & 2) ? 1.0f : 0.0f; ch[9] = (mk & 4) ? 1.0f : 0.0f;
        for (int k = 0; k < K; ++k) ch[10 + k] = feat[c.off + (size_t)k * c.vol + v] / m;
        ch[35] = 1.0f;
        atomicAdd(active, 1);
    }
    if (inside) {
        float nrm[3], sv[3];
        const float d = solid_at_node(gi, gj, gk, sp, nrm, sv) / sp.dx;
        ch[24] = fminf(fmaxf(d, -16.0f), 16.0f);
        ch[25] = nrm[0]; ch[26] = nrm[1]; ch[27] = nrm[2];
        ch[28] = sv[0]; ch[29] = sv[1]; ch[30] = sv[2];
        float om = 0.0f, ox = 0.0f, oy = 0.0f, oz = 0.0f;
        for (int q = 0; q < F; ++q) {
            if (q == f) continue;
            const float mq = g.mass[q * N + nn];
            if (mq <= 0.0f) continue;
            const float3 bq = b[q * N + nn];
            om += mq; ox += mq * bq.x; oy += mq * bq.y; oz += mq * bq.z;
        }
        if (om > 0.0f) { ch[31] = om / cell_mass; ch[32] = ox / om; ch[33] = oy / om; ch[34] = oz / om; }
    } else {
        ch[24] = -16.0f;                            // outside the grid: inside the solid border
    }
    // Nodes with tiny masses at the edge of the snow can have huge velocities
    // (force / mass, harmless to the solve, which weights by mass); saturate
    // rather than overflow fp16. The fp32 reconstruction block keeps b exact.
    for (int k = 0; k < C; ++k) in[(size_t)k * c.vol + v] = __float2half_rn(fminf(fmaxf(ch[k], -65000.0f), 65000.0f));
    if (tgt_h) {
        tgt_h[v] = __float2half_rn(dv.x); tgt_h[c.vol + v] = __float2half_rn(dv.y); tgt_h[2 * (size_t)c.vol + v] = __float2half_rn(dv.z);
    } else {
        tgt[v] = dv.x; tgt[c.vol + v] = dv.y; tgt[2 * (size_t)c.vol + v] = dv.z;
    }
    rec[v] = bv.x; rec[c.vol + v] = bv.y; rec[2 * (size_t)c.vol + v] = bv.z; rec[3 * (size_t)c.vol + v] = m;
}

// Validation: every node of field f with mass, straight from the full grid:
// node index (as int bits), b xyz, x xyz, mass.
__global__ void verify_kernel(Grid g, const int* list, int count, const float3* b, int f, float* out, int* n_out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int n = list[t], N = g.num_nodes;
    if (n / N != f) return;
    const int at = atomicAdd(n_out, 1);
    float* o = out + 8 * (size_t)at;
    o[0] = __int_as_float(n - f * N);
    o[1] = b[n].x; o[2] = b[n].y; o[3] = b[n].z;
    o[4] = g.vel_new[n].x; o[5] = g.vel_new[n].y; o[6] = g.vel_new[n].z;
    o[7] = g.mass[n];
}

// Operator state of field f's particles: pos (3), volume, F_e (9), then the
// final pass's cached values from index 24: mu, lambda, J_e - 1 and the yield
// projection (3 axes x weight, u (3), v (3)). R, (tr S I - S)^-1 and cof(F_e)
// follow from F_e. 37 floats per particle.
// Two more (version 2) let the solver's yield classification be replayed:
// [37] the raw hardening factor exp(hardening (1 - J_p) - damage alpha), unclamped;
// [38] the particle's tension limit cs, as hessian_prep_kernel computes it.
__global__ void operator_kernel(Particles p, const float* pc, int stride, int f, float* out, int* n_out, SimParams sp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count || p.field[i] != f) return;
    const int at = atomicAdd(n_out, 1);
    float* o = out + OP_FLOATS * (size_t)at;
    o[0] = p.pos[i].x; o[1] = p.pos[i].y; o[2] = p.pos[i].z; o[3] = p.volume[i];
    for (int k = 0; k < 9; ++k) o[4 + k] = p.F_e[9 * i + k];
    const float* c = pc + (size_t)stride * i;
    for (int k = 0; k < 24; ++k) o[13 + k] = c[24 + k];
    const float* Fp = &p.F_p[9 * i];
    const float J_p = Fp[0] * (Fp[4] * Fp[8] - Fp[5] * Fp[7]) - Fp[1] * (Fp[3] * Fp[8] - Fp[5] * Fp[6])
                    + Fp[2] * (Fp[3] * Fp[7] - Fp[4] * Fp[6]);
    o[37] = expf(sp.hardening * (1.0f - J_p) - sp.damage * p.alpha[i]);
    float cs = sp.crit_stretch * p.strength[i];
    if (sp.brittle > 0.0f) cs *= fmaxf(expf(-sp.brittle * fmaxf(1.0f - J_p, 0.0f)), sp.brittle_min);
    if (p.field[i] >= sp.body_fields) cs = 0.0f;
    o[38] = cs;
}

// Order-independent hash of a buffer of 32-bit words.
__global__ void hash_kernel(const uint32_t* w, size_t n, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        s += (unsigned long long)(w[i] + 0x9e3779b9u) * (2ull * i + 1ull);
    atomicAdd(out, s);
}

unsigned long long hash_state(const Particles& p, const Grid& g) {
    cudaMemset(d_hash, 0, sizeof(unsigned long long));
    auto h = [&](const void* ptr, size_t words) {
        if (ptr && words) hash_kernel<<<256, 256>>>((const uint32_t*)ptr, words, d_hash);
    };
    const size_t P = p.count, NF = (size_t)g.num_nodes * g.fields;
    h(p.pos, 3 * P); h(p.vel, 3 * P); h(p.mass, P); h(p.volume, P); h(p.F_e, 9 * P); h(p.F_p, 9 * P);
    h(p.alpha, P); h(p.C, 9 * P); h(p.dens, P); h(p.stiff, P); h(p.strength, P); h(p.field, P);
    h(g.mass, NF); h(g.vel, 3 * NF); h(g.vel_new, 3 * NF); h(g.force, 3 * NF); h(g.mpos, 3 * NF);
    unsigned long long r = 0;
    cudaMemcpy(&r, d_hash, sizeof(r), cudaMemcpyDeviceToHost);
    return r;
}

int round16(int n) { return (n + 15) / 16 * 16; }

const char* phase_name(int k) {
    static const char* names[5] = {"flight", "impact", "deformation", "contact", "settling"};
    return names[k];
}

}   // namespace

bool dataset_active() { return on; }

void dataset_begin(const DatasetConfig& c, const SimParams& sp, const Particles& p, const Grid& g) {
    cfg = c;
    on = !cfg.dir.empty();
    if (!on) return;
    mkdir(cfg.dir.c_str(), 0755);
    samples_path = cfg.dir + "/samples.bin";
    index_path   = cfg.dir + "/index.jsonl";
    op_path      = cfg.dir + "/operator.bin";
    f_samples = std::fopen(samples_path.c_str(), "wb");
    f_index   = std::fopen(index_path.c_str(), "w");
    if (cfg.op_every > 0) f_op = std::fopen(op_path.c_str(), "wb");
    if (!f_samples || !f_index || (cfg.op_every > 0 && !f_op)) { std::printf("cannot write to %s\n", cfg.dir.c_str()); std::exit(1); }
    cudaMalloc(&d_stats, MAX_FIELDS * NS * sizeof(double));
    cudaMalloc(&d_bbox, MAX_FIELDS * 6 * sizeof(int));
    cudaMalloc(&d_count, 8 * sizeof(int));
    cudaMalloc(&d_hash, sizeof(unsigned long long));
    writer = std::thread(writer_loop);
    std::printf("dataset: %s, trajectory %d, %d grid fields, %d particles, pad %d, target %d samples over %ld steps\n",
                cfg.dir.c_str(), cfg.traj, g.fields, p.count, cfg.pad, cfg.target, cfg.expected_steps);
}

void dataset_after_solve(const Particles& p, const Grid& g, const SimParams& sp, int step) {
    if (!on) return;
    const auto t0 = std::chrono::steady_clock::now();
    const ImplicitView& iv = implicit_last();
    ++steps; ++since;
    iter_hist[iv.iters_total]++;
    if (iv.valid && !iv.converged) ++unconverged_steps;
    if (iv.valid && iv.hit_max) ++hitmax_steps;
    if (!iv.valid || iv.count == 0) { hook_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); return; }

    unsigned long long hash0 = 0;
    const bool do_hash = cfg.checksum > 0;
    if (do_hash) hash0 = hash_state(p, g);

    // 1. cheap per-field statistics -> phase and sampling weight
    const int F = g.fields, B = 256;
    cudaMemset(d_stats, 0, MAX_FIELDS * NS * sizeof(double));
    node_stats_kernel<<<(iv.count + B - 1) / B, B>>>(g, iv.list, iv.count, iv.b, iv.mask, d_stats, F);
    particle_stats_kernel<<<(p.count + B - 1) / B, B>>>(p, iv.pc, iv.pc_stride, d_stats, F);
    double st[MAX_FIELDS * NS];
    cudaMemcpy(st, d_stats, F * NS * sizeof(double), cudaMemcpyDeviceToHost);
    int phase[MAX_FIELDS], flags[MAX_FIELDS];
    float speed[MAX_FIELDS], corr[MAX_FIELDS], solid[MAX_FIELDS], contact[MAX_FIELDS], yieldf[MAX_FIELDS], loosef[MAX_FIELDS];
    double w = 0.0;
    for (int f = 0; f < F; ++f) {
        const double* s = st + f * NS;
        phase[f] = -1; flags[f] = 0;
        if (s[3] <= 0.0) continue;
        speed[f]   = (float)std::sqrt(s[1] / s[0]);
        corr[f]    = (float)std::sqrt(s[2] / s[0]);
        solid[f]   = (float)(s[4] / s[3]);
        contact[f] = (float)(s[5] / s[3]);
        yieldf[f]  = s[6] > 0 ? (float)(s[7] / s[6]) : 0.0f;
        loosef[f]  = s[6] > 0 ? (float)(s[8] / s[6]) : 0.0f;
        const bool touching = solid[f] > 0.0f || contact[f] > 0.0f;
        const bool deforming = yieldf[f] >= cfg.yield_frac;
        if (speed[f] < cfg.settle_speed) flags[f] |= 16;
        if (touching && speed[f] >= cfg.impact_speed) flags[f] |= 2;
        if (deforming) flags[f] |= 4;
        if (touching) flags[f] |= 8;
        if (contact[f] > 0.0f) flags[f] |= 32;
        if (!touching && !deforming && speed[f] >= cfg.settle_speed) flags[f] |= 1;
        phase[f] = (flags[f] & 16) ? 4 : (flags[f] & 2) ? 1 : deforming ? 2 : touching ? 3 : 0;
        const float wt[5] = {cfg.w_flight, cfg.w_impact, cfg.w_deform, cfg.w_contact, cfg.w_settle};
        w = std::max(w, (double)wt[phase[f]]);
    }
    int top = -1;                                // the step's phase: the field with the highest weight
    {
        const float wt[5] = {cfg.w_flight, cfg.w_impact, cfg.w_deform, cfg.w_contact, cfg.w_settle};
        for (int f = 0; f < F; ++f) if (phase[f] >= 0 && (top < 0 || wt[phase[f]] > wt[top])) top = phase[f];
    }
    if (top >= 0) phase_steps[top]++;

    // 2. sampling decision
    // Weight per sample: the expected total weight over the run (expected steps
    // times the mean weight per step, wmean, measured at 1.05 over the pilot)
    // divided by the samples wanted. Impact-heavy scenes get more samples, up
    // to max_samples.
    weight_sum += w;
    const double budget = cfg.expected_steps > 0 ? (double)cfg.expected_steps * cfg.wmean / cfg.target : 50.0;
    budget_acc += w;
    const bool take = samples < cfg.max_samples &&
                      ((budget_acc >= budget && since >= cfg.min_gap) || since >= cfg.max_gap);
    if (!take) {
        if (do_hash) { ++checksum_checks; if (hash_state(p, g) != hash0) ++checksum_mismatch; }
        hook_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    budget_acc = std::min(budget_acc - budget, budget);
    if (budget_acc < 0) budget_acc = 0;
    since = 0;
    if (top >= 0) phase_samples[top]++;
    const int sample = samples++;

    // 3. crops: bounding box per field, padded, rounded up to 16, kept inside the grid
    int bb[MAX_FIELDS * 6];
    for (int f = 0; f < MAX_FIELDS; ++f) for (int a = 0; a < 3; ++a) { bb[f * 6 + a] = 1 << 30; bb[f * 6 + 3 + a] = -1; }
    cudaMemcpy(d_bbox, bb, sizeof(bb), cudaMemcpyHostToDevice);
    bbox_kernel<<<(iv.count + B - 1) / B, B>>>(iv.list, iv.count, g.num_nodes, sp, d_bbox);
    cudaMemcpy(bb, d_bbox, sizeof(bb), cudaMemcpyDeviceToHost);
    const int res[3] = {sp.res_x, sp.grid_res, sp.res_z};
    Crops crops{};
    size_t feat_total = 0;
    for (int f = 0; f < F; ++f) {
        Crop& c = crops.c[f];
        if (bb[f * 6 + 3] < 0) { c.vol = 0; continue; }
        c.vol = 1;
        for (int a = 0; a < 3; ++a) {
            const int lo = bb[f * 6 + a] - cfg.pad, hi = bb[f * 6 + 3 + a] + cfg.pad;
            const int need = hi - lo + 1;
            // never larger than the grid: padding stops at the walls, every voxel is a grid node
            const int size = std::min(round16(need), res[a]);
            int org = lo - (size - need) / 2;                 // centre the rounding slack
            org = std::min(std::max(org, 0), res[a] - size);
            c.org[a] = org; c.size[a] = size; c.vol *= size;
        }
        c.off = (int)feat_total;
        feat_total += (size_t)K * c.vol;
    }
    ensure(d_feat, feat_cap, std::max<size_t>(feat_total, 1));
    cudaMemset(d_feat, 0, feat_total * sizeof(float));
    features_kernel<<<(p.count + B - 1) / B, B>>>(p, sp, crops, d_feat);

    // 4. exact residual per field (extra operator pass, own buffers)
    double rr_f[MAX_FIELDS], bb_f[MAX_FIELDS];
    implicit_field_residuals(p, g, sp, rr_f, bb_f);

    // 5. pack each field and hand it to the writer
    const float time = (step + 1) * sp.dt;          // time at the end of this step
    for (int f = 0; f < F; ++f) {
        const Crop& c = crops.c[f];
        if (c.vol == 0) continue;
        const size_t V = c.vol;
        ensure(d_in, in_cap, (size_t)C * V);
        ensure(d_tgt, tgt_cap, 3 * V);
        ensure(d_rec, rec_cap, 4 * V);
        cudaMemset(d_count, 0, 8 * sizeof(int));
        pack_kernel<<<(int)((V + B - 1) / B), B>>>(g, iv.b, iv.mask, sp, c, f, F, d_feat, d_in,
                                                   cfg.half_target ? nullptr : d_tgt,
                                                   cfg.half_target ? (__half*)d_tgt : nullptr, d_rec, d_count);
        Job* j = new Job;
        RecordHeader& h = j->h;
        std::memcpy(h.magic, "MPMS", 4);
        h.version = 1; h.traj = cfg.traj; h.field = f; h.fields = F; h.step = step; h.sample = sample;
        h.time = time; h.dt = sp.dt; h.dx = sp.dx; h.density = sp.density;
        for (int a = 0; a < 3; ++a) { h.grid[a] = res[a]; h.origin[a] = c.org[a]; h.size[a] = c.size[a]; }
        h.channels = C; h.target_dtype = cfg.half_target ? 1 : 0;
        h.active_in_field = (int)st[f * NS + 3];
        h.particles = (int)st[f * NS + 6];
        for (int k = 0; k < 4; ++k) h.iters[k] = iv.iters[k];
        h.passes = iv.passes; h.iters_total = iv.iters_total; h.hit_max = iv.hit_max; h.converged_global = iv.converged;
        h.rr_global = iv.rr; h.bb_global = iv.bb; h.rr_field = rr_f[f]; h.bb_field = bb_f[f]; h.tol = iv.tol;
        h.converged_field = rr_f[f] <= (double)iv.tol * iv.tol * bb_f[f];
        if (!h.converged_field) ++unconverged_records;
        h.phase = phase[f]; h.phase_flags = flags[f];
        h.speed = speed[f]; h.corr = corr[f]; h.solid_frac = solid[f]; h.contact_frac = contact[f];
        h.yield_frac = yieldf[f]; h.loose_frac = loosef[f];
        const bool op = cfg.op_every > 0 && sample % cfg.op_every == 0;
        h.op_written = op;
        h.nblocks = cfg.verify ? 4 : 3;
        const size_t tbytes = 3 * V * (cfg.half_target ? 2 : 4);
        j->blocks.resize(h.nblocks);
        j->blocks[0].resize((size_t)C * V * 2);
        j->blocks[1].resize(tbytes);
        j->blocks[2].resize(4 * V * 4);
        cudaMemcpy(j->blocks[0].data(), d_in, j->blocks[0].size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(j->blocks[1].data(), d_tgt, tbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(j->blocks[2].data(), d_rec, j->blocks[2].size(), cudaMemcpyDeviceToHost);
        int cnt[2] = {0, 0};
        cudaMemcpy(cnt, d_count, sizeof(int), cudaMemcpyDeviceToHost);
        h.active_in_crop = cnt[0];
        if (cfg.verify) {
            ensure(d_ver, ver_cap, 8 * (size_t)std::max(h.active_in_field, 1));
            cudaMemset(d_count + 1, 0, sizeof(int));
            verify_kernel<<<(iv.count + B - 1) / B, B>>>(g, iv.list, iv.count, iv.b, f, d_ver, d_count + 1);
            cudaMemcpy(&cnt[1], d_count + 1, sizeof(int), cudaMemcpyDeviceToHost);
            j->blocks[3].resize((size_t)cnt[1] * 8 * 4);
            cudaMemcpy(j->blocks[3].data(), d_ver, j->blocks[3].size(), cudaMemcpyDeviceToHost);
        }
        if (op) {
            Job* jo = new Job;
            jo->op = true;
            ensure(d_op, op_cap, OP_FLOATS * (size_t)std::max(h.particles, 1));
            cudaMemset(d_count + 2, 0, sizeof(int));
            operator_kernel<<<(p.count + B - 1) / B, B>>>(p, iv.pc, iv.pc_stride, f, d_op, d_count + 2, sp);
            int n_op = 0;
            cudaMemcpy(&n_op, d_count + 2, sizeof(int), cudaMemcpyDeviceToHost);
            OpHeader& oh = jo->oh;
            std::memcpy(oh.magic, "MPMO", 4);
            oh.version = 2; oh.traj = cfg.traj; oh.field = f; oh.step = step; oh.sample = sample; oh.count = n_op;
            oh.floats = OP_FLOATS; oh.scale = iv.scale; oh.dt = sp.dt; oh.dx = sp.dx;
            jo->blocks.resize(1);
            jo->blocks[0].resize((size_t)n_op * OP_FLOATS * 4);
            cudaMemcpy(jo->blocks[0].data(), d_op, jo->blocks[0].size(), cudaMemcpyDeviceToHost);
            enqueue(jo);
        }
        crop_dims.push_back(c.size[0]); crop_dims.push_back(c.size[1]); crop_dims.push_back(c.size[2]);
        active_nodes.push_back(h.active_in_crop);
        empty_frac.push_back(1.0 - (double)h.active_in_crop / V);
        long raw = 0; for (auto& v : j->blocks) raw += (long)v.size();
        total_raw += raw;
        enqueue(j);
    }
    if (do_hash) { ++checksum_checks; if (hash_state(p, g) != hash0) ++checksum_mismatch; }
    hook_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void dataset_end(double wall_seconds) {
    if (!on) return;
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop_writer = true;
    }
    cv_work.notify_all();
    writer.join();
    std::fclose(f_samples); std::fclose(f_index);
    if (f_op) std::fclose(f_op);

    auto stats3 = [&](int axis, double* mean, double* med, int* mx) {
        std::vector<int> v;
        for (size_t i = axis; i < crop_dims.size(); i += 3) v.push_back(crop_dims[i]);
        *mean = 0; *med = 0; *mx = 0;
        if (v.empty()) return;
        for (int x : v) { *mean += x; *mx = std::max(*mx, x); }
        *mean /= v.size();
        std::sort(v.begin(), v.end());
        *med = v[v.size() / 2];
    };
    FILE* f = std::fopen((cfg.dir + "/stats.json").c_str(), "w");
    std::fprintf(f, "{\n  \"traj\": %d,\n  \"steps\": %ld,\n  \"samples\": %d,\n  \"records\": %ld,\n", cfg.traj, steps, samples, records_written);
    const char* ax = "xyz";
    for (int a = 0; a < 3; ++a) {
        double mean, med; int mx;
        stats3(a, &mean, &med, &mx);
        std::fprintf(f, "  \"crop_%c\": {\"mean\": %.2f, \"median\": %.0f, \"max\": %d},\n", ax[a], mean, med, mx);
    }
    double an = 0, ef = 0;
    for (size_t i = 0; i < active_nodes.size(); ++i) { an += active_nodes[i]; ef += empty_frac[i]; }
    if (!active_nodes.empty()) { an /= active_nodes.size(); ef /= active_nodes.size(); }
    std::fprintf(f, "  \"active_nodes_mean\": %.1f,\n  \"empty_fraction_mean\": %.4f,\n", an, ef);
    std::fprintf(f, "  \"bytes_samples\": %llu,\n  \"bytes_operator\": %llu,\n  \"bytes_raw\": %ld,\n",
                 (unsigned long long)total_comp, (unsigned long long)op_comp, total_raw);
    std::fprintf(f, "  \"bytes_per_record\": %.0f,\n", records_written ? (double)total_comp / records_written : 0.0);
    std::fprintf(f, "  \"operator_records\": %ld,\n", op_records);
    std::fprintf(f, "  \"hook_seconds\": %.3f,\n  \"wall_seconds\": %.3f,\n  \"overhead_fraction\": %.4f,\n",
                 hook_seconds, wall_seconds, wall_seconds > 0 ? hook_seconds / wall_seconds : 0.0);
    std::fprintf(f, "  \"unconverged_steps\": %ld,\n  \"hit_max_steps\": %ld,\n  \"unconverged_records\": %ld,\n",
                 unconverged_steps, hitmax_steps, unconverged_records);
    std::fprintf(f, "  \"checksum_checks\": %ld,\n  \"checksum_mismatches\": %ld,\n", checksum_checks, checksum_mismatch);
    std::fprintf(f, "  \"phase_steps\": {");
    for (int k = 0; k < 5; ++k) std::fprintf(f, "%s\"%s\": %ld", k ? ", " : "", phase_name(k), phase_steps[k]);
    std::fprintf(f, "},\n  \"phase_samples\": {");
    for (int k = 0; k < 5; ++k) std::fprintf(f, "%s\"%s\": %ld", k ? ", " : "", phase_name(k), phase_samples[k]);
    std::fprintf(f, "},\n  \"iteration_histogram\": {");
    bool first = true;
    for (auto& kv : iter_hist) { std::fprintf(f, "%s\"%d\": %ld", first ? "" : ", ", kv.first, kv.second); first = false; }
    std::fprintf(f, "}\n}\n");
    std::fclose(f);
    std::printf("dataset: %d samples, %ld records, %.1f MB, collection %.1f s of %.1f s (%.1f%%), %ld unconverged steps, checksum mismatches %ld/%ld\n",
                samples, records_written, total_comp / 1e6, hook_seconds, wall_seconds,
                wall_seconds > 0 ? 100.0 * hook_seconds / wall_seconds : 0.0, unconverged_steps, checksum_mismatch, checksum_checks);
}
