// Device helpers shared by the particle<->grid kernels.
#pragma once
#include "types.h"

// Quadratic B-spline stencil: the 3x3x3 block of nodes around a particle.
// Node (i, j, k) sits at position (i, j, k) * dx.
struct Stencil {
    int   base[3];    // lowest node index on each axis
    float w[3][3];    // w[axis][offset]
    float dw[3][3];   // d(w)/dx, already divided by dx
};

__device__ inline Stencil make_stencil(float3 x, const SimParams& sp) {
    Stencil s;
    const float xs[3] = {x.x, x.y, x.z};
    for (int a = 0; a < 3; ++a) {
        float gx = xs[a] / sp.dx;
        int   b  = (int)floorf(gx - 0.5f);
        b = max(0, min(b, (a == 0 ? sp.res_x : a == 2 ? sp.res_z : sp.grid_res) - 3));   // never index outside the grid
        float fx = gx - b;                        // in [0.5, 1.5)
        s.base[a]  = b;
        s.w[a][0]  = 0.5f * (1.5f - fx) * (1.5f - fx);
        s.w[a][1]  = 0.75f - (fx - 1.0f) * (fx - 1.0f);
        s.w[a][2]  = 0.5f * (fx - 0.5f) * (fx - 0.5f);
        s.dw[a][0] = (fx - 1.5f) / sp.dx;
        s.dw[a][1] = -2.0f * (fx - 1.0f) / sp.dx;
        s.dw[a][2] = (fx - 0.5f) / sp.dx;
    }
    return s;
}

__device__ inline int node_index(int i, int j, int k, const SimParams& sp) {
    return (k * sp.grid_res + j) * sp.res_x + i;
}

// The t-th node of the layers in use (y below active_j), or -1 past the end.
// Grid kernels run over these nodes only; the layers above hold no snow.
__device__ inline int active_node(int t, const SimParams& sp) {
    const int per_layer = sp.res_x * sp.res_z;
    const int j = t / per_layer;
    if (j >= sp.active_j) return -1;
    const int r = t - j * per_layer;
    return node_index(r % sp.res_x, j, r / sp.res_x, sp);
}

__device__ inline void atomic_add3(float3* dst, float x, float y, float z) {
    atomicAdd(&dst->x, x);
    atomicAdd(&dst->y, y);
    atomicAdd(&dst->z, z);
}
