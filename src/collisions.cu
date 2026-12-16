#include "solver.h"
#include "stencil.h"

// Domain walls: nodes within `border` cells (sp.wall) of a face cannot move into it.
// When a node is pushing into a wall, Coulomb friction slows its sliding
// velocity by friction * (the normal speed that was removed).
// TODO: scene colliders beyond the domain box.
__global__ void collisions_kernel(Grid g, SimParams sp) {
    int n = active_node(blockIdx.x * blockDim.x + threadIdx.x, sp);
    if (n < 0) return;

    const int border = (int)roundf(sp.wall / sp.dx);
    const int size[3] = {sp.res_x, sp.grid_res, sp.res_z};
    int   idx[3] = {n % sp.res_x, (n / sp.res_x) % sp.grid_res, n / (sp.res_x * sp.grid_res)};
    n += blockIdx.y * g.num_nodes;             // field: each body meets the walls on its own
    float v[3]   = {g.vel_new[n].x, g.vel_new[n].y, g.vel_new[n].z};

    // the two layers in front of the wall face are included: that is where the packed snow is
    if (sp.stick_wall > 0.0f && idx[0] >= size[0] - border - 2 &&
        g.mass[n] > sp.stick_wall * sp.density * sp.dx * sp.dx * sp.dx) {
        g.vel_new[n] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }
    for (int a = 0; a < 3; ++a) {
        if (sp.sticky > 0.5f && (idx[a] < border || idx[a] >= size[a] - border)) {
            v[0] = v[1] = v[2] = 0.0f;
            break;
        }
        bool into_wall = (idx[a] < border && v[a] < 0.0f) || (idx[a] >= size[a] - border && v[a] > 0.0f);
        if (!into_wall) continue;

        float vn = fabsf(v[a]);
        v[a] = 0.0f;
        int   b = (a + 1) % 3, c = (a + 2) % 3;
        float vt = sqrtf(v[b] * v[b] + v[c] * v[c]);
        float scale = (vt > 1e-12f) ? fmaxf(0.0f, 1.0f - sp.friction * vn / vt) : 0.0f;
        v[b] *= scale; v[c] *= scale;
    }
    // Obstacles: the same response along the surface direction of the nearest
    // one, relative to its velocity (zero unless it moves), so a moving obstacle
    // pushes the snow in front of it along at its own speed.
    if (sp.num_obstacles > 0) {
        float nx, ny, nz;
        int   w;
        const float d = scene_sdf(sp.obstacles, sp.num_obstacles, idx[0] * sp.dx, idx[1] * sp.dx, idx[2] * sp.dx, &nx, &ny, &nz, &w);
        if (d < 0.0f) {
            const Obstacle& o = sp.obstacles[w];
            float r[3] = {v[0] - o.vx, v[1] - o.vy, v[2] - o.vz};
            const float vn = r[0] * nx + r[1] * ny + r[2] * nz;
            if (sp.sticky > 0.5f) { r[0] = r[1] = r[2] = 0.0f; }
            else if (vn < 0.0f) {
                r[0] -= vn * nx; r[1] -= vn * ny; r[2] -= vn * nz;
                const float vt = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                const float scale = (vt > 1e-12f) ? fmaxf(0.0f, 1.0f + sp.friction * vn / vt) : 0.0f;
                r[0] *= scale; r[1] *= scale; r[2] *= scale;
            }
            v[0] = o.vx + r[0]; v[1] = o.vy + r[1]; v[2] = o.vz + r[2];
        }
    }
    g.vel_new[n] = make_float3(v[0], v[1], v[2]);
}

// Contact between bodies (sp.fields > 1), Bardenhagen et al. 2000 with the
// separation check of Nairn et al. 2018/2020. At a node shared by two or more
// fields, each field f is compared with all the others lumped together:
//   normal  n_f = normalize(sum of the others' mass gradients - f's own), one
//           shared direction for two fields, so momentum is conserved;
//   gap     (x_others - x_f) . n_f - 0.8 dx, x being the mass-weighted particle
//           positions at the node; contact only when the gap has closed, so it
//           does not start a cell before the snow actually touches.
// A field moving along n_f relative to the centre of mass (into the others)
// loses that motion, or has contact_rest of it reversed when it arrives faster
// than contact_vmin, and its sliding is slowed by Coulomb friction
// contact_friction; a field moving away is left alone, so bodies separate.
__global__ void contact_kernel(Grid g, SimParams sp) {
    int n = active_node(blockIdx.x * blockDim.x + threadIdx.x, sp);
    if (n < 0) return;
    const int F = g.fields, N = g.num_nodes;
    int present = 0;
    for (int f = 0; f < F; ++f) present += g.mass[f * N + n] > 0.0f;
    if (present < 2) return;

    const int i = n % sp.res_x, j = (n / sp.res_x) % sp.grid_res, k = n / (sp.res_x * sp.grid_res);
    if (i < 1 || j < 1 || k < 1 || i > sp.res_x - 2 || j > sp.grid_res - 2 || k > sp.res_z - 2) return;
    const int sx = 1, sy = sp.res_x, sz = sp.res_x * sp.grid_res;

    float  m[MAX_FIELDS], gr[MAX_FIELDS][3], M = 0.0f, P[3] = {0, 0, 0}, G[3] = {0, 0, 0}, X[3] = {0, 0, 0};
    float3 v[MAX_FIELDS], xm[MAX_FIELDS];
    for (int f = 0; f < F; ++f) {
        const float* mf = g.mass + (size_t)f * N;
        m[f] = mf[n];
        v[f] = g.vel_new[f * N + n];
        xm[f] = g.mpos[f * N + n];
        gr[f][0] = mf[n + sx] - mf[n - sx];
        gr[f][1] = mf[n + sy] - mf[n - sy];
        gr[f][2] = mf[n + sz] - mf[n - sz];
        M += m[f];
        P[0] += m[f] * v[f].x; P[1] += m[f] * v[f].y; P[2] += m[f] * v[f].z;
        X[0] += xm[f].x; X[1] += xm[f].y; X[2] += xm[f].z;
        for (int a = 0; a < 3; ++a) G[a] += gr[f][a];
    }
    const float vc[3] = {P[0] / M, P[1] / M, P[2] / M};
    for (int f = 0; f < F; ++f) {
        if (m[f] <= 0.0f || M - m[f] <= 0.0f) continue;
        float nn[3] = {G[0] - 2.0f * gr[f][0], G[1] - 2.0f * gr[f][1], G[2] - 2.0f * gr[f][2]};
        const float len = sqrtf(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
        if (len <= 1e-12f * M) continue;
        nn[0] /= len; nn[1] /= len; nn[2] /= len;
        // gap between this field's snow and the others' at this node
        const float mo = M - m[f];
        const float gap = ((X[0] - xm[f].x) / mo - xm[f].x / m[f]) * nn[0]
                        + ((X[1] - xm[f].y) / mo - xm[f].y / m[f]) * nn[1]
                        + ((X[2] - xm[f].z) / mo - xm[f].z / m[f]) * nn[2] - 0.8f * sp.dx;
        if (gap > 0.0f) continue;                    // not touching yet
        float d[3] = {v[f].x - vc[0], v[f].y - vc[1], v[f].z - vc[2]};
        const float vn = d[0] * nn[0] + d[1] * nn[1] + d[2] * nn[2];
        if (vn <= 0.0f) continue;                    // separating: free
        for (int a = 0; a < 3; ++a) d[a] -= vn * nn[a];
        const float vt = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const float scale = (vt > 1e-12f) ? fmaxf(0.0f, 1.0f - sp.contact_friction * vn / vt) : 0.0f;
        const float back = vn > sp.contact_vmin ? -sp.contact_rest * vn : 0.0f;   // optional rebound along the normal
        g.vel_new[f * N + n] = make_float3(vc[0] + scale * d[0] + back * nn[0], vc[1] + scale * d[1] + back * nn[1],
                                           vc[2] + scale * d[2] + back * nn[2]);
    }
}

void grid_contact(Grid& g, const SimParams& sp) {
    const int B = 256, blocks = (sp.res_x * sp.res_z * sp.active_j + B - 1) / B;
    if (g.fields > 1) contact_kernel<<<blocks, B>>>(g, sp);
}

void grid_collisions(Grid& g, const SimParams& sp) {
    const int B = 256, blocks = (sp.res_x * sp.res_z * sp.active_j + B - 1) / B;
    if (g.fields > 1) contact_kernel<<<blocks, B>>>(g, sp);
    collisions_kernel<<<dim3(blocks, g.fields), B>>>(g, sp);
}
