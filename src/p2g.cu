#include "solver.h"
#include "stencil.h"

// Scatter particle mass and momentum to the grid. g.vel holds momentum
// until normalize_grid_kernel divides by mass.
__global__ void p2g_kernel(Particles p, Grid g, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    Stencil s = make_stencil(p.pos[i], sp);
    const int off = p.field[i] * g.num_nodes;     // this particle's grid field
    float   m = p.mass[i];
    float3  v = p.vel[i];
    const float* C = &p.C[9 * i];
    const float xp[3] = {p.pos[i].x, p.pos[i].y, p.pos[i].z};

    for (int c = 0; c < 3; ++c)
    for (int b = 0; b < 3; ++b)
    for (int a = 0; a < 3; ++a) {
        float w = s.w[0][a] * s.w[1][b] * s.w[2][c];
        int   n = off + node_index(s.base[0] + a, s.base[1] + b, s.base[2] + c, sp);
        atomicAdd(&g.mass[n], w * m);
        float vx = v.x, vy = v.y, vz = v.z;
        if (sp.apic) {                       // APIC: the particle's velocity varies linearly around it
            float d[3] = {(s.base[0] + a) * sp.dx - xp[0], (s.base[1] + b) * sp.dx - xp[1],
                          (s.base[2] + c) * sp.dx - xp[2]};
            vx += C[0] * d[0] + C[1] * d[1] + C[2] * d[2];
            vy += C[3] * d[0] + C[4] * d[1] + C[5] * d[2];
            vz += C[6] * d[0] + C[7] * d[1] + C[8] * d[2];
        }
        atomic_add3(&g.vel[n], w * m * vx, w * m * vy, w * m * vz);
        if (g.fields > 1) atomic_add3(&g.mpos[n], w * m * xp[0], w * m * xp[1], w * m * xp[2]);
    }
}

// Node kernels run once per field: blockIdx.y is the field.
__global__ void normalize_grid_kernel(Grid g, SimParams sp) {
    int n = active_node(blockIdx.x * blockDim.x + threadIdx.x, sp);
    if (n < 0) return;
    n += blockIdx.y * g.num_nodes;
    float m = g.mass[n];
    if (m > 0.0f) {
        g.vel[n].x /= m; g.vel[n].y /= m; g.vel[n].z /= m;
    }
}

__global__ void clear_grid_kernel(Grid g, SimParams sp) {
    int n = active_node(blockIdx.x * blockDim.x + threadIdx.x, sp);
    if (n < 0) return;
    n += blockIdx.y * g.num_nodes;
    g.mass[n] = 0.0f;
    g.vel[n] = g.vel_new[n] = g.force[n] = g.mpos[n] = make_float3(0.0f, 0.0f, 0.0f);
}

// Clears the layers in use (all of the grid when every layer is in use).
void clear_grid(Grid& g, const SimParams& sp) {
    if (sp.active_j >= sp.grid_res) {
        const size_t n = (size_t)g.num_nodes * g.fields;
        cudaMemset(g.mass, 0, n * sizeof(float));
        cudaMemset(g.vel, 0, n * sizeof(float3));
        cudaMemset(g.vel_new, 0, n * sizeof(float3));
        cudaMemset(g.force, 0, n * sizeof(float3));
        cudaMemset(g.mpos, 0, n * sizeof(float3));
        return;
    }
    const int B = 256, count = sp.res_x * sp.res_z * sp.active_j;
    clear_grid_kernel<<<dim3((count + B - 1) / B, g.fields), B>>>(g, sp);
}

void p2g(const Particles& p, Grid& g, const SimParams& sp) {
    const int B = 256;
    p2g_kernel<<<(p.count + B - 1) / B, B>>>(p, g, sp);
    normalize_grid_kernel<<<dim3((sp.res_x * sp.res_z * sp.active_j + B - 1) / B, g.fields), B>>>(g, sp);
}
