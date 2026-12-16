#include "solver.h"
#include "stencil.h"

// Gather grid velocities back to particles and update the deformation gradient.
__global__ void g2p_kernel(Particles p, Grid g, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    Stencil s = make_stencil(p.pos[i], sp);
    const int off = p.field[i] * g.num_nodes;     // this particle's grid field

    float v_pic[3]  = {0, 0, 0};   // interpolated new grid velocity
    float dv[3]     = {0, 0, 0};   // interpolated change (vel_new - vel), for FLIP
    float grad_v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float affine[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};    // APIC: sum of w * v_node (x_node - x_p)^T
    const float xp[3] = {p.pos[i].x, p.pos[i].y, p.pos[i].z};
    float mass_here = 0.0f;        // grid mass interpolated to the particle

    for (int c = 0; c < 3; ++c)
    for (int b = 0; b < 3; ++b)
    for (int a = 0; a < 3; ++a) {
        int   n  = off + node_index(s.base[0] + a, s.base[1] + b, s.base[2] + c, sp);
        float w  = s.w[0][a] * s.w[1][b] * s.w[2][c];
        float gw[3] = {s.dw[0][a] * s.w[1][b]  * s.w[2][c],
                       s.w[0][a]  * s.dw[1][b] * s.w[2][c],
                       s.w[0][a]  * s.w[1][b]  * s.dw[2][c]};
        mass_here += w * g.mass[n];
        float vn[3] = {g.vel_new[n].x, g.vel_new[n].y, g.vel_new[n].z};
        float vo[3] = {g.vel[n].x, g.vel[n].y, g.vel[n].z};
        float d[3]  = {(s.base[0] + a) * sp.dx - xp[0], (s.base[1] + b) * sp.dx - xp[1],
                       (s.base[2] + c) * sp.dx - xp[2]};

        for (int r = 0; r < 3; ++r) {
            v_pic[r] += w * vn[r];
            dv[r]    += w * (vn[r] - vo[r]);
            for (int q = 0; q < 3; ++q) {
                grad_v[3 * r + q] += vn[r] * gw[q];
                affine[3 * r + q] += w * vn[r] * d[q];
            }
        }
    }

    // APIC: keep the interpolated velocity and its local affine part. For
    // quadratic B-splines the affine matrix is the sum above times 4 / dx^2.
    if (sp.apic) {
        p.vel[i] = make_float3(v_pic[0], v_pic[1], v_pic[2]);
        for (int k = 0; k < 9; ++k) p.C[9 * i + k] = affine[k] * 4.0f / (sp.dx * sp.dx);
    } else {
    // FLIP/PIC blend
    float a = sp.flip_blend;
    p.vel[i].x = (1 - a) * v_pic[0] + a * (p.vel[i].x + dv[0]);
    p.vel[i].y = (1 - a) * v_pic[1] + a * (p.vel[i].y + dv[1]);
    p.vel[i].z = (1 - a) * v_pic[2] + a * (p.vel[i].z + dv[2]);
    }

    p.dens[i] = mass_here / (sp.dx * sp.dx * sp.dx * sp.density);

    // F_e <- (I + dt * grad_v) * F_e
    float* F = &p.F_e[9 * i];
    float  Fn[9];
    for (int r = 0; r < 3; ++r)
    for (int q = 0; q < 3; ++q) {
        float acc = F[3 * r + q];
        for (int k = 0; k < 3; ++k) acc += sp.dt * grad_v[3 * r + k] * F[3 * k + q];
        Fn[3 * r + q] = acc;
    }
    for (int k = 0; k < 9; ++k) F[k] = Fn[k];
}

void g2p(Particles& p, const Grid& g, const SimParams& sp) {
    const int B = 256;
    g2p_kernel<<<(p.count + B - 1) / B, B>>>(p, g, sp);
}
