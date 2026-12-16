#include "solver.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <string>
#include <sys/stat.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>

void dump_frame(const Particles& p, const Grid& g, int frame, const char* dir) {
    // Copy positions to the host and write <dir>/frame_XXXX.bin:
    // int32 particle count, then count * 3 float32 (x, y, z).
    // With dir == nullptr nothing is written, only the summary is printed.
    std::vector<float3> pos(p.count);
    cudaMemcpy(pos.data(), p.pos, p.count * sizeof(float3), cudaMemcpyDeviceToHost);

    if (dir) {
        mkdir(dir, 0755);
        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%04d.bin", dir, frame);
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(&p.count, sizeof(int), 1, f);
            std::fwrite(pos.data(), sizeof(float3), p.count, f);
            std::fclose(f);
        }
    }

    // Summary so the run can be checked without a viewer: bounding box of the
    // particles, and total mass on the grid (must equal total particle mass).
    float lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
    bool finite = true;
    for (const float3& q : pos) {
        const float c[3] = {q.x, q.y, q.z};
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(c[a])) finite = false;
            lo[a] = std::fmin(lo[a], c[a]); hi[a] = std::fmax(hi[a], c[a]);
        }
    }
    std::vector<float> gm((size_t)g.num_nodes * g.fields), pm(p.count);
    cudaMemcpy(gm.data(), g.mass, gm.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(pm.data(), p.mass, p.count * sizeof(float), cudaMemcpyDeviceToHost);
    double grid_mass = 0, part_mass = 0;
    for (float m : gm) grid_mass += m;
    for (float m : pm) part_mass += m;

    std::printf("frame %3d  x [%.3f, %.3f]  y [%.3f, %.3f]  z [%.3f, %.3f]  "
                "mass grid/particles %.5f/%.5f%s\n",
                frame, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2],
                grid_mass, part_mass, finite ? "" : "  NON-FINITE POSITIONS");
}

// ---- training data ---------------------------------------------------------
// One file per sampled timestep, holding the grid update's input and output
// for the nodes that carry mass (a few percent of the grid):
//
// In a box longer than 1 along x (box_x), version is 2, one more int32 (res_x,
// the node count along x) follows the header, and the node index is
// (k * grid_res + j) * res_x + i. In a box deeper than 1 along z (box_z),
// version is 3 and a second int32 (res_z) follows res_x.
//
//   header, 32 bytes:  char magic[4] = "MPMG"; int32 version (1), grid_res,
//                      count, step;  float32 dt, dx, gravity
//   int32   index[count]        node index = (k * res + j) * res + i, ascending
//   float32 mass[count]
//   float32 vel[count * 3]      after P2G, before the grid update
//   float32 force[count * 3]    internal force only (no gravity)
//   float32 vel_new[count * 3]  after the grid update, before wall collisions
//
// Every node not listed has mass 0 and all-zero vectors.
//
// With pair_solid=1 the version gets +10 (11, 12 or 13) and one more block
// follows vel_new:
//   float32 solid[count * 4]    signed distance to the nearest solid surface
//                               (box walls or obstacles; negative inside) and
//                               the unit direction pointing out of it
// so a network can see where the snow is touching something.
// With pair_solid=2 the version gets +20 (21, 22 or 23) and the block holds
// 7 floats per node: distance, direction, and the velocity of that solid
// (zero for the box walls and for obstacles that are not moving).
struct PairHeader {
    char  magic[4];
    int   version, grid_res, count, step;
    float dt, dx, gravity;
};

struct NodeHasMass {
    const float* mass;
    __device__ bool operator()(int n) const { return mass[n] > 0.0f; }
};

// out = [mass (count) | vel (3 count) | force (3 count) | vel_new (3 count)]
// Nearest solid at a node: the six box walls and the obstacles.
__device__ float solid_at(int n, const SimParams& sp, float* nx, float* ny, float* nz, float* vel) {
    const int idx[3] = {n % sp.res_x, (n / sp.res_x) % sp.grid_res, n / (sp.res_x * sp.grid_res)};
    const float x[3] = {idx[0] * sp.dx, idx[1] * sp.dx, idx[2] * sp.dx};
    const float hi[3] = {(sp.res_x - 1) * sp.dx - sp.wall, (sp.grid_res - 1) * sp.dx - sp.wall, (sp.res_z - 1) * sp.dx - sp.wall};
    float best = 1e30f, dir[3] = {0, 1, 0};
    for (int a = 0; a < 3; ++a) {
        const float dlo = x[a] - sp.wall, dhi = hi[a] - x[a];
        if (dlo < best) { best = dlo; dir[0] = dir[1] = dir[2] = 0; dir[a] = 1; }
        if (dhi < best) { best = dhi; dir[0] = dir[1] = dir[2] = 0; dir[a] = -1; }
    }
    *nx = dir[0]; *ny = dir[1]; *nz = dir[2];
    vel[0] = vel[1] = vel[2] = 0.0f;
    if (sp.num_obstacles > 0) {
        float ox, oy, oz;
        int   w;
        const float d = scene_sdf(sp.obstacles, sp.num_obstacles, x[0], x[1], x[2], &ox, &oy, &oz, &w);
        if (d < best) {
            best = d; *nx = ox; *ny = oy; *nz = oz;
            vel[0] = sp.obstacles[w].vx; vel[1] = sp.obstacles[w].vy; vel[2] = sp.obstacles[w].vz;
        }
    }
    return best;
}

__global__ void gather_solid_kernel(const int* index, int count, float* out, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float nx, ny, nz, vel[3];
    const int w = sp.pair_solid >= 2 ? 7 : 4;
    out[w * i]     = solid_at(index[i], sp, &nx, &ny, &nz, vel);
    out[w * i + 1] = nx; out[w * i + 2] = ny; out[w * i + 3] = nz;
    if (w == 7) { out[w * i + 4] = vel[0]; out[w * i + 5] = vel[1]; out[w * i + 6] = vel[2]; }
}

__global__ void gather_pair_kernel(Grid g, const int* index, int count, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int n = index[i];
    out[i] = g.mass[n];
    float* vel     = out + count;
    float* force   = vel + 3 * (size_t)count;
    float* vel_new = force + 3 * (size_t)count;
    vel[3 * i]     = g.vel[n].x;     vel[3 * i + 1]     = g.vel[n].y;     vel[3 * i + 2]     = g.vel[n].z;
    force[3 * i]   = g.force[n].x;   force[3 * i + 1]   = g.force[n].y;   force[3 * i + 2]   = g.force[n].z;
    vel_new[3 * i] = g.vel_new[n].x; vel_new[3 * i + 1] = g.vel_new[n].y; vel_new[3 * i + 2] = g.vel_new[n].z;
}

void dump_grid_pair(const Grid& g, const SimParams& sp, int step, const char* dir) {
    // Compact the indices of the nodes with mass, in ascending order.
    int* index = nullptr;
    cudaMalloc(&index, g.num_nodes * sizeof(int));
    thrust::device_ptr<int> index_begin(index);
    thrust::device_ptr<int> index_end = thrust::copy_if(
        thrust::device, thrust::counting_iterator<int>(0),
        thrust::counting_iterator<int>(g.num_nodes), index_begin, NodeHasMass{g.mass});
    const int count = (int)(index_end - index_begin);

    float* packed = nullptr;
    const size_t base_floats = 10 * (size_t)count;
    const size_t packed_floats = base_floats + (sp.pair_solid ? (sp.pair_solid >= 2 ? 7 : 4) * (size_t)count : 0);
    cudaMalloc(&packed, (packed_floats ? packed_floats : 1) * sizeof(float));
    const int B = 256;
    if (count > 0)
        gather_pair_kernel<<<(count + B - 1) / B, B>>>(g, index, count, packed);
    if (count > 0 && sp.pair_solid)
        gather_solid_kernel<<<(count + B - 1) / B, B>>>(index, count, packed + base_floats, sp);

    std::vector<int>   host_index(count);
    std::vector<float> host_packed(packed_floats);
    cudaMemcpy(host_index.data(), index, count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_packed.data(), packed, packed_floats * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(index);
    cudaFree(packed);

    const bool deep = sp.res_z != sp.grid_res;
    const bool cube = sp.res_x == sp.grid_res && !deep;
    PairHeader h = {{'M', 'P', 'M', 'G'}, (cube ? 1 : deep ? 3 : 2) + (sp.pair_solid >= 2 ? 20 : sp.pair_solid ? 10 : 0), sp.grid_res, count, step, sp.dt, sp.dx, sp.gravity};
    mkdir(dir, 0755);
    std::string path = std::string(dir) + "/pair_";
    char name[32];
    std::snprintf(name, sizeof(name), "%06d.bin", step);
    path += name;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::printf("cannot write %s\n", path.c_str()); std::exit(1); }
    std::fwrite(&h, sizeof(h), 1, f);
    if (!cube) std::fwrite(&sp.res_x, sizeof(int), 1, f);
    if (deep)  std::fwrite(&sp.res_z, sizeof(int), 1, f);
    std::fwrite(host_index.data(), sizeof(int), count, f);
    std::fwrite(host_packed.data(), sizeof(float), packed_floats, f);
    std::fclose(f);
}

// Highest particle and fastest particle speed, read back once per frame.
float particle_top(const Particles& p, float* vmax) {
    std::vector<float3> pos(p.count), vel(p.count);
    cudaMemcpy(pos.data(), p.pos, p.count * sizeof(float3), cudaMemcpyDeviceToHost);
    cudaMemcpy(vel.data(), p.vel, p.count * sizeof(float3), cudaMemcpyDeviceToHost);
    float top = 0.0f, v2 = 0.0f;
    for (int i = 0; i < p.count; ++i) {
        top = std::fmax(top, pos[i].y);
        v2  = std::fmax(v2, vel[i].x * vel[i].x + vel[i].y * vel[i].y + vel[i].z * vel[i].z);
    }
    *vmax = std::sqrt(v2);
    return top;
}
