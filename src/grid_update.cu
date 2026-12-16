#include <vector>
#include <cmath>
#include <cstdio>
#include <algorithm>
// Grid update: the stage the surrogate targets.
// Input:  grid mass, vel (after P2G), force.  Output: vel_new.
#include "solver.h"
#include "stencil.h"
#include "svd.h"
#include <cmath>

// Scatter internal forces to the grid using the snow model of
// Stomakhin et al. 2013: fixed corotated elasticity whose stiffness depends
// on how much the snow has been plastically compacted or pulled apart.
//   h      = exp(hardening * (1 - J_p))             harder when compacted, weak when torn
//   tau    = 2 mu h (F_e - R_e) F_e^T + lambda h (J_e - 1) J_e I
//   f_node = -sum_p  V0_p * tau_p * grad(w)
__global__ void grid_forces_kernel(Particles p, Grid g, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    const float* F  = &p.F_e[9 * i];
    float J_e = det3(F);
    float J_p = det3(&p.F_p[9 * i]);

    float h      = fminf(fmaxf(expf(sp.hardening * (1.0f - J_p) - (sp.model == 0 ? sp.damage * p.alpha[i] : 0.0f)), sp.min_hardening), sp.max_hardening);
    h *= p.stiff[i];
    float mu     = h * sp.youngs / (2.0f * (1.0f + sp.poisson));
    float lambda = h * sp.youngs * sp.poisson / ((1.0f + sp.poisson) * (1.0f - 2.0f * sp.poisson));

    // rotation part of F_e (polar decomposition): R = U V^T
    float U[9], S[3], V[9], R[9];
    svd3(F, U, S, V);
    for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
        R[3 * r + c] = U[3 * r] * V[3 * c] + U[3 * r + 1] * V[3 * c + 1] + U[3 * r + 2] * V[3 * c + 2];

    float tau[9];
    float vol_term = lambda * (J_e - 1.0f) * J_e;
    for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;                              // ((F - R) F^T)[r][c]
        for (int k = 0; k < 3; ++k) acc += (F[3 * r + k] - R[3 * r + k]) * F[3 * c + k];
        tau[3 * r + c] = 2.0f * mu * acc + (r == c) * vol_term;
    }

    if (sp.model == 1) {
        // Cam-Clay model: elasticity split into shape change and volume change,
        //   tau = mu0 J^(-2/3) dev(F F^T) + kappa/2 (J^2 - 1) I
        // with constant moduli; all the hardening lives in the yield surface.
        const float mu0   = sp.youngs / (2.0f * (1.0f + sp.poisson));
        const float kappa = sp.youngs / (3.0f * (1.0f - 2.0f * sp.poisson));
        float b[9], tr = 0.0f;
        for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k) acc += F[3 * r + k] * F[3 * c + k];
            b[3 * r + c] = acc;
        }
        tr = b[0] + b[4] + b[8];
        const float Jc = fmaxf(J_e, 1e-3f), s = mu0 * powf(Jc, -2.0f / 3.0f);
        for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            tau[3 * r + c] = s * (b[3 * r + c] - (r == c) * tr / 3.0f)
                           + (r == c) * 0.5f * kappa * (Jc * Jc - 1.0f);
    }

    if (sp.viscosity > 0.0f && sp.apic) {      // viscous stress from the particle's velocity gradient
        const float* C = &p.C[9 * i];
        for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            tau[3 * r + c] += sp.viscosity * (C[3 * r + c] + C[3 * c + r]);
    }

    Stencil s   = make_stencil(p.pos[i], sp);
    float   vol = p.volume[i];
    const int off = p.field[i] * g.num_nodes;     // this particle's grid field

    for (int c = 0; c < 3; ++c)
    for (int b = 0; b < 3; ++b)
    for (int a = 0; a < 3; ++a) {
        float gw[3] = {s.dw[0][a] * s.w[1][b]  * s.w[2][c],
                       s.w[0][a]  * s.dw[1][b] * s.w[2][c],
                       s.w[0][a]  * s.w[1][b]  * s.dw[2][c]};
        int n = off + node_index(s.base[0] + a, s.base[1] + b, s.base[2] + c, sp);
        atomic_add3(&g.force[n],
            -vol * (tau[0] * gw[0] + tau[1] * gw[1] + tau[2] * gw[2]),
            -vol * (tau[3] * gw[0] + tau[4] * gw[1] + tau[5] * gw[2]),
            -vol * (tau[6] * gw[0] + tau[7] * gw[1] + tau[8] * gw[2]));
    }
}

// vel_new = vel + dt * (force / mass + gravity)
__global__ void explicit_update_kernel(Grid g, SimParams sp) {
    int n = active_node(blockIdx.x * blockDim.x + threadIdx.x, sp);
    if (n < 0) return;
    n += blockIdx.y * g.num_nodes;             // field
    float m = g.mass[n];
    if (m <= 0.0f) return;                     // empty node; vel_new stays 0
    g.vel_new[n].x = g.vel[n].x + sp.dt * (g.force[n].x / m);
    g.vel_new[n].y = g.vel[n].y + sp.dt * (g.force[n].y / m + sp.gravity);
    g.vel_new[n].z = g.vel[n].z + sp.dt * (g.force[n].z / m);
}

// The explicit update, also appending every node that holds snow to list.
// The order of the list varies from run to run; the solve does not depend on it
// beyond rounding in its sums.
__global__ void explicit_update_list_kernel(Grid g, int* list, int* count, SimParams sp) {
    int n = active_node(blockIdx.x * blockDim.x + threadIdx.x, sp);
    if (n < 0) return;
    n += blockIdx.y * g.num_nodes;             // field; the list holds nodes of every field
    float m = g.mass[n];
    if (m <= 0.0f) return;
    g.vel_new[n].x = g.vel[n].x + sp.dt * (g.force[n].x / m);
    g.vel_new[n].y = g.vel[n].y + sp.dt * (g.force[n].y / m + sp.gravity);
    g.vel_new[n].z = g.vel[n].z + sp.dt * (g.force[n].z / m);
    list[atomicAdd(count, 1)] = n;
}

void compute_grid_forces(const Particles& p, Grid& g, const SimParams& sp) {
    const int B = 256;
    grid_forces_kernel<<<(p.count + B - 1) / B, B>>>(p, g, sp);
}

void grid_update_explicit(Grid& g, const SimParams& sp) {
    const int B = 256;
    explicit_update_kernel<<<dim3((sp.res_x * sp.res_z * sp.active_j + B - 1) / B, g.fields), B>>>(g, sp);
}

// ---------------------------------------------------------------------------
// Implicit grid update (Stomakhin et al. 2013, section 6): backward Euler on
// the elastic forces, linearised about the start of the step.
//
//   (I + beta dt^2 M^-1 H) v_new = v*
//
// v* is the explicit result and H is the stiffness matrix d(force)/d(position)
// with its sign flipped. H is never built: one product H u is a pass over the
// particles (hessian_kernel). The system is solved with conjugate residuals,
// using mass-weighted dot products, in which the operator is symmetric.
// Plasticity, hardening and the loose-grain state are frozen during the
// solve and applied after it, exactly as in the explicit step.
//
// Walls: a node that v* drives into a wall gets the same response as in
// grid_collisions (normal velocity removed, Coulomb friction) before the
// solve, and that velocity component is then held at zero during it, so the
// snow above feels the wall.
//
// Cost per iteration: one particle pass and two grid passes. Everything a
// particle needs for H u that does not depend on u (rotation, stretch,
// cofactors, moduli) is computed once per step by hessian_prep_kernel.
// ---------------------------------------------------------------------------
namespace {
const int PC = 48;   // floats cached per particle: R (9), solve matrix (6), cof (9), mu, lambda, J - 1,
                     // then for each of 3 axes: weight, u (3), v (3) of the yielding strain direction
struct ImplicitBuffers {
    int n = 0, particles = 0;
    float3 *r = nullptr, *p = nullptr, *Er = nullptr, *Ep = nullptr, *acc = nullptr, *b = nullptr;
    unsigned char* mask = nullptr;
    int*    list = nullptr;     // the nodes that hold snow this step; the solve touches only these
    int*    count = nullptr;
    float*  pc = nullptr;
    double* sums = nullptr;     // 4 running sums, written by the grid kernels
} ib;
double imp_iter_sum = 0.0;  long imp_solves = 0;  double imp_res_sum = 0.0;
ImplicitView last_view;           // what the last solve did, for the dataset writer (read-only)
float3* acc2 = nullptr;  size_t acc2_n = 0;   // scratch for residual checks, separate from the solver's
double* fsums = nullptr;
}

// Sum v over the block and add it to *dst. Call from every thread of the block.
__device__ inline void block_sum(float v, double* dst, float* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    if (t == 0 && sh[0] != 0.0f) atomicAdd(dst, (double)sh[0]);
}

// Wall response on x = v*, and which components the solve holds at zero
// (bit a = axis a). Also accumulates sums[0] = <x, x>.
__global__ void constraint_kernel(Grid g, const int* list, int count, unsigned char* mask, float3* bcopy, double* sums, SimParams sp) {
    __shared__ float sh[256];
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int n = t < count ? list[t] : -1;
    float bb = 0.0f;
    if (n >= 0) {
        {
            const int border = (int)roundf(sp.wall / sp.dx);
            const int size[3] = {sp.res_x, sp.grid_res, sp.res_z};
            const int nn = n % g.num_nodes;            // position within the node's field
            const int idx[3] = {nn % sp.res_x, (nn / sp.res_x) % sp.grid_res, nn / (sp.res_x * sp.grid_res)};
            float v[3] = {g.vel_new[n].x, g.vel_new[n].y, g.vel_new[n].z};
            unsigned char m = 0;
            for (int a = 0; a < 3; ++a) {
                const bool lo = idx[a] < border, hi = idx[a] >= size[a] - border;
                if (sp.sticky > 0.5f && (lo || hi)) { m = 7; break; }
                if ((lo && v[a] < 0.0f) || (hi && v[a] > 0.0f)) {
                    m |= (unsigned char)(1 << a);
                    const float vn = fabsf(v[a]);
                    v[a] = 0.0f;
                    const int b2 = (a + 1) % 3, c2 = (a + 2) % 3;
                    const float vt = sqrtf(v[b2] * v[b2] + v[c2] * v[c2]);
                    const float scale = (vt > 1e-12f) ? fmaxf(0.0f, 1.0f - sp.friction * vn / vt) : 0.0f;
                    v[b2] *= scale; v[c2] *= scale;
                }
            }
            if (m == 7) v[0] = v[1] = v[2] = 0.0f;
            // Obstacles: a node inside one and moving into it gets the wall
            // response (no motion into the surface, friction along it) and is
            // held at that velocity for the whole solve. The collision step
            // afterwards applies the exact response again.
            if (sp.num_obstacles > 0 && m != 7) {
                float nx, ny, nz;
                int   w;
                const float d = scene_sdf(sp.obstacles, sp.num_obstacles, idx[0] * sp.dx, idx[1] * sp.dx, idx[2] * sp.dx, &nx, &ny, &nz, &w);
                const Obstacle& o = sp.obstacles[w];
                float r[3] = {v[0] - o.vx, v[1] - o.vy, v[2] - o.vz};   // relative to the obstacle (moving or not)
                const float vn = r[0] * nx + r[1] * ny + r[2] * nz;
                if (d < 0.0f && (vn < 0.0f || sp.sticky > 0.5f)) {
                    if (sp.sticky > 0.5f) { r[0] = r[1] = r[2] = 0.0f; }
                    else {
                        r[0] -= vn * nx; r[1] -= vn * ny; r[2] -= vn * nz;
                        const float vt = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                        const float sc = (vt > 1e-12f) ? fmaxf(0.0f, 1.0f + sp.friction * vn / vt) : 0.0f;
                        r[0] *= sc; r[1] *= sc; r[2] *= sc;
                    }
                    v[0] = o.vx + r[0]; v[1] = o.vy + r[1]; v[2] = o.vz + r[2];
                    m = 7;
                }
            }
            mask[n] = m;
            g.vel_new[n] = make_float3(v[0], v[1], v[2]);
            bcopy[n] = g.vel_new[n];
            bb = g.mass[n] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
    }
    block_sum(bb, &sums[0], sh);
}

// Per-particle data for H u that does not change during the solve.
__global__ void hessian_prep_kernel(Particles p, const float3* vstar, float* pc, int classify, int N, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    float* c = &pc[PC * i];
    const float* F = &p.F_e[9 * i];
    const float J_p = det3(&p.F_p[9 * i]);
    if (classify) { if (c[24] == 0.0f && c[25] == 0.0f) return; }
    else {
    c[24] = 0.0f; c[25] = 0.0f; c[26] = 0.0f;
    // a loose grain has no elastic state (plasticity resets it every step), so no stiffness
    if (sp.loose > 0.0f && p.dens[i] < sp.loose && J_p > 1.02f) return;

    float h = fminf(fmaxf(expf(sp.hardening * (1.0f - J_p) - sp.damage * p.alpha[i]), sp.min_hardening), sp.max_hardening);
    h *= p.stiff[i];
    c[24] = h * sp.youngs / (2.0f * (1.0f + sp.poisson));
    c[25] = h * sp.youngs * sp.poisson / ((1.0f + sp.poisson) * (1.0f - 2.0f * sp.poisson));
    c[26] = det3(F) - 1.0f;

    // rotation R and symmetric stretch S of F_e = R S
    float U[9], Sg[3], V[9], S[9];
    svd3(F, U, Sg, V);
    for (int r = 0; r < 3; ++r)
    for (int q = 0; q < 3; ++q) {
        c[3 * r + q] = U[3 * r] * V[3 * q] + U[3 * r + 1] * V[3 * q + 1] + U[3 * r + 2] * V[3 * q + 2];
        S[3 * r + q] = V[3 * r] * Sg[0] * V[3 * q] + V[3 * r + 1] * Sg[1] * V[3 * q + 1] + V[3 * r + 2] * Sg[2] * V[3 * q + 2];
    }
    // inverse of (tr(S) I - S), symmetric: [00 01 02 11 12 22]
    const float tr = S[0] + S[4] + S[8];
    const float m00 = tr - S[0], m11 = tr - S[4], m22 = tr - S[8], m01 = -S[1], m02 = -S[2], m12 = -S[5];
    const float c00 = m11 * m22 - m12 * m12, c01 = m02 * m12 - m01 * m22, c02 = m01 * m12 - m02 * m11;
    const float c11 = m00 * m22 - m02 * m02, c12 = m01 * m02 - m00 * m12, c22 = m00 * m11 - m01 * m01;
    const float det = m00 * c00 + m01 * c01 + m02 * c02;
    const float inv = (fabsf(det) > 1e-9f) ? 1.0f / det : 0.0f;
    c[9] = c00 * inv; c[10] = c01 * inv; c[11] = c02 * inv; c[12] = c11 * inv; c[13] = c12 * inv; c[14] = c22 * inv;
    // cofactor matrix cof(F) = J F^-T
    for (int r = 0; r < 3; ++r)
    for (int q = 0; q < 3; ++q) {
        const int a = (r + 1) % 3, b = (r + 2) % 3, e = (q + 1) % 3, d = (q + 2) % 3;
        c[15 + 3 * r + q] = F[3 * a + e] * F[3 * b + d] - F[3 * a + d] * F[3 * b + e];
    }
    for (int k = 27; k < PC; ++k) c[k] = 0.0f;
    return;
    }

    // Predicted elastic strain at the end of the step: F_trial = (I + dt grad v) F_e,
    // v being the current solution
    Stencil s = make_stencil(p.pos[i], sp);
    float D[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int cz = 0; cz < 3; ++cz)
    for (int b = 0; b < 3; ++b)
    for (int a = 0; a < 3; ++a) {
        const float gw[3] = {s.dw[0][a] * s.w[1][b]  * s.w[2][cz],
                             s.w[0][a]  * s.dw[1][b] * s.w[2][cz],
                             s.w[0][a]  * s.w[1][b]  * s.dw[2][cz]};
        const float3 un = vstar[p.field[i] * N + node_index(s.base[0] + a, s.base[1] + b, s.base[2] + cz, sp)];
        D[0] += un.x * gw[0]; D[1] += un.x * gw[1]; D[2] += un.x * gw[2];
        D[3] += un.y * gw[0]; D[4] += un.y * gw[1]; D[5] += un.y * gw[2];
        D[6] += un.z * gw[0]; D[7] += un.z * gw[1]; D[8] += un.z * gw[2];
    }
    float DF[9], Ft[9], Ut[9], St[3], Vt[9];
    mul3(D, F, DF);
    for (int k = 0; k < 9; ++k) Ft[k] = F[k] + sp.dt * DF[k];
    svd3(Ft, Ut, St, Vt);
    float cs = sp.crit_stretch * p.strength[i];
    if (sp.brittle > 0.0f) cs *= fmaxf(expf(-sp.brittle * fmaxf(1.0f - J_p, 0.0f)), sp.brittle_min);
    if (p.field[i] >= sp.body_fields) cs = 0.0f;      // released snow: no tension
    const float hraw = expf(sp.hardening * (1.0f - J_p) - sp.damage * p.alpha[i]);
    const bool hardening_active = hraw > sp.min_hardening && hraw < sp.max_hardening;
    const float kc = hardening_active ? fminf(sp.crit_compress * sp.hardening, 1.0f) : 0.0f;
    for (int a = 0; a < 3; ++a) {
        float keep = 1.0f;                              // fraction of the stiffness kept along this axis
        if (St[a] > 1.0f + cs) keep = sp.imp_tension;
        else if (St[a] < 1.0f - sp.crit_compress) keep = kc;
        float* q = &c[27 + 7 * a];
        q[0] = 1.0f - sqrtf(keep);
        for (int r = 0; r < 3; ++r) { q[1 + r] = Ut[3 * r + a]; q[4 + r] = Vt[3 * r + a]; }
    }
}

// M -= w (u^T M v) u v^T for each yielding axis: removes (part of) the strain along it
__device__ inline void yield_project(float* M, const float* c) {
    for (int a = 0; a < 3; ++a) {
        const float* q = &c[27 + 7 * a];
        if (q[0] == 0.0f) continue;
        float s = 0.0f;
        for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) s += q[1 + r] * M[3 * r + k] * q[4 + k];
        s *= q[0];
        for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) M[3 * r + k] -= s * q[1 + r] * q[4 + k];
    }
}

// acc += H u, one particle at a time:
//   dF  = (sum_i u_i grad(w_i)^T) F_e
//   dP  = 2 mu (dF - dR) + lambda cof(F) (cof(F) : dF) + lambda (J - 1) d(cof F)
//   acc_i += V0 dP F_e^T grad(w_i)
__global__ void hessian_kernel(Particles p, const float* pc, const float3* u, float3* acc, int N, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    const float* c = &pc[PC * i];
    const float mu = c[24], lambda = c[25], Jm1 = c[26];
    if (mu == 0.0f && lambda == 0.0f) return;
    const float* F = &p.F_e[9 * i];
    const float* R = c;
    const float* cof = c + 15;

    Stencil s = make_stencil(p.pos[i], sp);
    float D[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int cz = 0; cz < 3; ++cz)
    for (int b = 0; b < 3; ++b)
    for (int a = 0; a < 3; ++a) {
        const float gw[3] = {s.dw[0][a] * s.w[1][b]  * s.w[2][cz],
                             s.w[0][a]  * s.dw[1][b] * s.w[2][cz],
                             s.w[0][a]  * s.w[1][b]  * s.dw[2][cz]};
        const float3 un = u[p.field[i] * N + node_index(s.base[0] + a, s.base[1] + b, s.base[2] + cz, sp)];
        D[0] += un.x * gw[0]; D[1] += un.x * gw[1]; D[2] += un.x * gw[2];
        D[3] += un.y * gw[0]; D[4] += un.y * gw[1]; D[5] += un.y * gw[2];
        D[6] += un.z * gw[0]; D[7] += un.z * gw[1]; D[8] += un.z * gw[2];
    }
    float dF[9];
    mul3(D, F, dF);
    yield_project(dF, c);

    // dR = R X, X skew with axial vector x:  (tr(S) I - S) x = axial(R^T dF - dF^T R)
    float A[9];
    for (int r = 0; r < 3; ++r)
    for (int q = 0; q < 3; ++q)
        A[3 * r + q] = R[r] * dF[q] + R[3 + r] * dF[3 + q] + R[6 + r] * dF[6 + q];
    const float w[3] = {A[7] - A[5], A[2] - A[6], A[3] - A[1]};
    const float x[3] = {c[9]  * w[0] + c[10] * w[1] + c[11] * w[2],
                        c[10] * w[0] + c[12] * w[1] + c[13] * w[2],
                        c[11] * w[0] + c[13] * w[1] + c[14] * w[2]};
    const float X[9] = {0.0f, -x[2], x[1],  x[2], 0.0f, -x[0],  -x[1], x[0], 0.0f};
    float dR[9];
    mul3(R, X, dR);

    float dP[9], G[9], dJ = 0.0f;
    for (int k = 0; k < 9; ++k) dJ += cof[k] * dF[k];
    for (int r = 0; r < 3; ++r)
    for (int q = 0; q < 3; ++q) {
        const int a = (r + 1) % 3, b = (r + 2) % 3, e = (q + 1) % 3, d = (q + 2) % 3;
        const float dcof = dF[3 * a + e] * F[3 * b + d] + F[3 * a + e] * dF[3 * b + d]
                         - dF[3 * a + d] * F[3 * b + e] - F[3 * a + d] * dF[3 * b + e];
        const int k = 3 * r + q;
        dP[k] = 2.0f * mu * (dF[k] - dR[k]) + lambda * (cof[k] * dJ + Jm1 * dcof);
    }
    yield_project(dP, c);
    for (int r = 0; r < 3; ++r)
    for (int q = 0; q < 3; ++q)
        G[3 * r + q] = dP[3 * r] * F[3 * q] + dP[3 * r + 1] * F[3 * q + 1] + dP[3 * r + 2] * F[3 * q + 2];

    const float vol = p.volume[i];
    for (int cz = 0; cz < 3; ++cz)
    for (int b = 0; b < 3; ++b)
    for (int a = 0; a < 3; ++a) {
        const float gw[3] = {s.dw[0][a] * s.w[1][b]  * s.w[2][cz],
                             s.w[0][a]  * s.dw[1][b] * s.w[2][cz],
                             s.w[0][a]  * s.w[1][b]  * s.dw[2][cz]};
        int n = p.field[i] * N + node_index(s.base[0] + a, s.base[1] + b, s.base[2] + cz, sp);
        atomic_add3(&acc[n],
            vol * (G[0] * gw[0] + G[1] * gw[1] + G[2] * gw[2]),
            vol * (G[3] * gw[0] + G[4] * gw[1] + G[5] * gw[2]),
            vol * (G[6] * gw[0] + G[7] * gw[1] + G[8] * gw[2]));
    }
}

// (H u)/m on the free components of node n, then clears acc for the next product.
__device__ inline float3 take_Hu(const Grid& g, float3* acc, const unsigned char* mask, int n, float scale) {
    float3 o = make_float3(0.0f, 0.0f, 0.0f);
    const float m = g.mass[n];
    if (m > 0.0f) {
        const unsigned char k = mask[n];
        if (!(k & 1)) o.x = scale * acc[n].x / m;
        if (!(k & 2)) o.y = scale * acc[n].y / m;
        if (!(k & 4)) o.z = scale * acc[n].z / m;
    }
    acc[n] = make_float3(0.0f, 0.0f, 0.0f);
    return o;
}

// After acc = H x:  r = b - E x = b - x - scale acc / m.   sums[1] = <r, r>
__global__ void first_residual_kernel(Grid g, const int* list, int count, float3* acc, float3* r, const float3* b, const float3* x,
                                      const unsigned char* mask, float scale, double* sums, SimParams sp) {
    __shared__ float sh[256];
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int n = t < count ? list[t] : -1;
    float rr = 0.0f;
    if (n >= 0) {
        const float3 hu = take_Hu(g, acc, mask, n, scale);
        const float3 rn = make_float3(b[n].x - x[n].x - hu.x, b[n].y - x[n].y - hu.y, b[n].z - x[n].z - hu.z);
        r[n] = rn;
        rr = g.mass[n] * (rn.x * rn.x + rn.y * rn.y + rn.z * rn.z);
    }
    block_sum(rr, &sums[1], sh);
}

// After acc = H r:  Er = r + scale acc / m.   sums[0..2] = <r, Er>, <Er, Er>, <Er, Ep>
__global__ void finish_kernel(Grid g, const int* list, int count, float3* acc, const float3* r, float3* Er, const float3* Ep,
                              const unsigned char* mask, float scale, double* sums, SimParams sp) {
    __shared__ float sh[256];
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int n = t < count ? list[t] : -1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (n >= 0) {
        const float3 hu = take_Hu(g, acc, mask, n, scale);
        const float3 e = make_float3(r[n].x + hu.x, r[n].y + hu.y, r[n].z + hu.z);
        Er[n] = e;
        const float m = g.mass[n];
        s0 = m * (r[n].x * e.x + r[n].y * e.y + r[n].z * e.z);
        s1 = m * (e.x * e.x + e.y * e.y + e.z * e.z);
        s2 = m * (e.x * Ep[n].x + e.y * Ep[n].y + e.z * Ep[n].z);
    }
    block_sum(s0, &sums[0], sh);
    block_sum(s1, &sums[1], sh);
    block_sum(s2, &sums[2], sh);
}

// p = r + beta p,  Ep = Er + beta Ep,  x += alpha p,  r -= alpha Ep.   sums[3] = <r, r>
__global__ void advance_kernel(Grid g, const int* list, int count, float3* x, float3* r, float3* p, const float3* Er, float3* Ep,
                               float beta, float alpha, double* sums, SimParams sp) {
    __shared__ float sh[256];
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int n = t < count ? list[t] : -1;
    float rr = 0.0f;
    if (n >= 0) {
        float3 pn, epn, rn = r[n];
        if (beta == 0.0f) { pn = rn; epn = Er[n]; }
        else {
            pn  = make_float3(rn.x + beta * p[n].x, rn.y + beta * p[n].y, rn.z + beta * p[n].z);
            epn = make_float3(Er[n].x + beta * Ep[n].x, Er[n].y + beta * Ep[n].y, Er[n].z + beta * Ep[n].z);
        }
        p[n] = pn; Ep[n] = epn;
        x[n].x += alpha * pn.x; x[n].y += alpha * pn.y; x[n].z += alpha * pn.z;
        rn.x -= alpha * epn.x;  rn.y -= alpha * epn.y;  rn.z -= alpha * epn.z;
        r[n] = rn;
        rr = g.mass[n] * (rn.x * rn.x + rn.y * rn.y + rn.z * rn.z);
    }
    block_sum(rr, &sums[3], sh);
}

void implicit_stats(double* avg_iters, double* avg_residual) {
    *avg_iters    = imp_solves ? imp_iter_sum / imp_solves : 0.0;
    *avg_residual = imp_solves ? imp_res_sum / imp_solves : 0.0;
}

void grid_update_implicit(const Particles& p, Grid& g, const SimParams& sp, int max_iters) {
    const int B = 256, pblocks = (p.count + B - 1) / B;
    if (ib.n != g.num_nodes * g.fields || ib.particles != p.count) {
        cudaFree(ib.r); cudaFree(ib.p); cudaFree(ib.Er); cudaFree(ib.Ep); cudaFree(ib.acc);
        cudaFree(ib.mask); cudaFree(ib.pc); cudaFree(ib.sums); cudaFree(ib.b); cudaFree(ib.list); cudaFree(ib.count);
        const size_t n = (size_t)g.num_nodes * g.fields;
        cudaMalloc(&ib.r, n * sizeof(float3));   cudaMalloc(&ib.p, n * sizeof(float3));
        cudaMalloc(&ib.Er, n * sizeof(float3));  cudaMalloc(&ib.Ep, n * sizeof(float3));
        cudaMalloc(&ib.acc, n * sizeof(float3)); cudaMalloc(&ib.mask, n); cudaMalloc(&ib.b, n * sizeof(float3)); cudaMalloc(&ib.list, n * sizeof(int)); cudaMalloc(&ib.count, sizeof(int));
        cudaMalloc(&ib.pc, (size_t)p.count * PC * sizeof(float));
        cudaMalloc(&ib.sums, 4 * sizeof(double));
        cudaMemset(ib.acc, 0, n * sizeof(float3));
        cudaMemset(ib.p, 0, n * sizeof(float3));  cudaMemset(ib.Ep, 0, n * sizeof(float3));
        ib.n = g.num_nodes * g.fields;  ib.particles = p.count;
    }
    const float scale = sp.imp_beta * sp.dt * sp.dt;
    double sums[4];
    auto reset = [&]() { cudaMemset(ib.sums, 0, 4 * sizeof(double)); };
    auto fetch = [&]() { cudaMemcpy(sums, ib.sums, 4 * sizeof(double), cudaMemcpyDeviceToHost); };

    // x = v*, also the right-hand side b. Empty nodes keep the zero velocity they have.
    cudaMemset(ib.count, 0, sizeof(int));
    {
        const int N = sp.res_x * sp.res_z * sp.active_j;
        explicit_update_list_kernel<<<dim3((N + B - 1) / B, g.fields), B>>>(g, ib.list, ib.count, sp);
    }
    int count = 0;
    cudaMemcpy(&count, ib.count, sizeof(int), cudaMemcpyDeviceToHost);
    float3* x = g.vel_new;
    last_view = ImplicitView{};
    last_view.count = count;
    if (count == 0) return;
    const int blocks = (count + B - 1) / B;
    const int* list = ib.list;
    grid_contact(g, sp);                       // bodies: contact response on v* before the solve, and again after it
    reset();
    constraint_kernel<<<blocks, B>>>(g, list, count, ib.mask, ib.b, ib.sums, sp);
    fetch();
    const double bb = sums[0], stop = (double)sp.imp_tol * sp.imp_tol * bb;
    double rr = 0.0;
    int k = 0;

    // Pass 0 is the elastic solve. Each further pass (imp_plastic of them) predicts
    // which strains will yield from the current solution and solves again with
    // the stiffness along those strains reduced.
    const int passes = 1 + (int)sp.imp_plastic;
    for (int pass = 0; pass < passes; ++pass) {
        hessian_prep_kernel<<<pblocks, B>>>(p, x, ib.pc, pass > 0, g.num_nodes, sp);
        reset();
        hessian_kernel<<<pblocks, B>>>(p, ib.pc, x, ib.acc, g.num_nodes, sp);
        first_residual_kernel<<<blocks, B>>>(g, list, count, ib.acc, ib.r, ib.b, x, ib.mask, scale, ib.sums, sp);
        fetch();
        rr = sums[1];
        double rEr = 0.0, EpEp = 0.0;
        const int k_pass = k;
        for (int j = 0; j < max_iters && rr > stop; ++j, ++k) {
            reset();
            hessian_kernel<<<pblocks, B>>>(p, ib.pc, ib.r, ib.acc, g.num_nodes, sp);
            finish_kernel<<<blocks, B>>>(g, list, count, ib.acc, ib.r, ib.Er, ib.Ep, ib.mask, scale, ib.sums, sp);
            fetch();
            const double rEr_new = sums[0];
            float beta = 0.0f;
            if (j == 0) EpEp = sums[1];
            else {
                const double bt = (rEr != 0.0) ? rEr_new / rEr : 0.0;
                EpEp = sums[1] + 2.0 * bt * sums[2] + bt * bt * EpEp;
                beta = (float)bt;
            }
            rEr = rEr_new;
            if (!(EpEp > 0.0)) break;
            const float alpha = (float)(rEr / EpEp);
            reset();
            advance_kernel<<<blocks, B>>>(g, list, count, x, ib.r, ib.p, ib.Er, ib.Ep, beta, alpha, ib.sums, sp);
            fetch();
            rr = sums[3];
        }
        if (pass < 4) last_view.iters[pass] = k - k_pass;
        last_view.hit_max = (k - k_pass) >= max_iters && rr > stop;
    }
    last_view.b = ib.b;  last_view.mask = ib.mask;  last_view.list = ib.list;
    last_view.pc = ib.pc;  last_view.pc_stride = PC;
    last_view.passes = passes;  last_view.iters_total = k;
    last_view.rr = rr;  last_view.bb = bb;  last_view.tol = sp.imp_tol;
    last_view.converged = rr <= stop;
    last_view.scale = scale;
    last_view.valid = true;
    imp_iter_sum += k;  ++imp_solves;
    imp_res_sum  += (bb > 0.0) ? std::sqrt(rr / bb) : 0.0;
}

const ImplicitView& implicit_last() { return last_view; }

// Exact residual of the last solve for each field, r = b - E x on the free
// components, with the operator of its final pass. Mass-weighted squared norms
// of r and of b go to rr_f[f] and bb_f[f]. Uses its own scratch buffers: the
// solver's state and the grid are only read.
__global__ void field_residual_kernel(Grid g, const int* list, int count, float3* acc, const float3* b, const float3* x,
                                      const unsigned char* mask, float scale, double* out, int F) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int n = list[t];
    const int f = n / g.num_nodes;
    const float3 hu = take_Hu(g, acc, mask, n, scale);      // clears acc[n] (the scratch copy)
    const float3 r = make_float3(b[n].x - x[n].x - hu.x, b[n].y - x[n].y - hu.y, b[n].z - x[n].z - hu.z);
    const float m = g.mass[n];
    atomicAdd(&out[f],     (double)(m * (r.x * r.x + r.y * r.y + r.z * r.z)));
    atomicAdd(&out[F + f], (double)(m * (b[n].x * b[n].x + b[n].y * b[n].y + b[n].z * b[n].z)));
}

void implicit_field_residuals(const Particles& p, const Grid& g, const SimParams& sp, double* rr_f, double* bb_f) {
    const int F = g.fields, B = 256;
    const size_t n = (size_t)g.num_nodes * F;
    for (int f = 0; f < F; ++f) rr_f[f] = bb_f[f] = 0.0;
    if (!last_view.valid || last_view.count == 0) return;
    if (acc2_n != n) { cudaFree(acc2); cudaMalloc(&acc2, n * sizeof(float3)); acc2_n = n; }
    if (!fsums) cudaMalloc(&fsums, 2 * MAX_FIELDS * sizeof(double));
    cudaMemset(acc2, 0, n * sizeof(float3));
    cudaMemset(fsums, 0, 2 * MAX_FIELDS * sizeof(double));
    hessian_kernel<<<(p.count + B - 1) / B, B>>>(p, ib.pc, g.vel_new, acc2, g.num_nodes, sp);
    field_residual_kernel<<<(last_view.count + B - 1) / B, B>>>(g, ib.list, last_view.count, acc2, ib.b, g.vel_new,
                                                                ib.mask, last_view.scale, fsums, F);
    double h[2 * MAX_FIELDS];
    cudaMemcpy(h, fsums, 2 * F * sizeof(double), cudaMemcpyDeviceToHost);
    for (int f = 0; f < F; ++f) { rr_f[f] = h[f]; bb_f[f] = h[F + f]; }
}

// Influence probe: how far a change in one node's velocity spreads in one
// implicit solve. Both solves are run to a tight tolerance so the difference is
// the solve's response, not convergence noise. The unperturbed solve runs last,
// so the step continues with the normal answer.
void probe_influence(const Particles& p, Grid& g, SimParams sp, int step) {
    const size_t N = (size_t)g.num_nodes;
    std::vector<float> mass(N);
    cudaMemcpy(mass.data(), g.mass, N * sizeof(float), cudaMemcpyDeviceToHost);
    size_t c = 0;
    for (size_t n = 1; n < N; ++n) if (mass[n] > mass[c]) c = n;
    if (mass[c] <= 0.0f) return;
    sp.imp_tol = 1e-6f;
    const int iters = 2000;
    float3 v0, nudged;
    cudaMemcpy(&v0, g.vel + c, sizeof(float3), cudaMemcpyDeviceToHost);
    nudged = make_float3(v0.x + sp.probe_dv, v0.y, v0.z);
    std::vector<float3> a(N), b(N);
    cudaMemcpy(g.vel + c, &nudged, sizeof(float3), cudaMemcpyHostToDevice);
    grid_update_implicit(p, g, sp, iters);
    cudaMemcpy(b.data(), g.vel_new, N * sizeof(float3), cudaMemcpyDeviceToHost);
    cudaMemcpy(g.vel + c, &v0, sizeof(float3), cudaMemcpyHostToDevice);
    grid_update_implicit(p, g, sp, iters);
    cudaMemcpy(a.data(), g.vel_new, N * sizeof(float3), cudaMemcpyDeviceToHost);

    const int ci = c % sp.res_x, cj = (c / sp.res_x) % sp.grid_res, ck = c / ((size_t)sp.res_x * sp.grid_res);
    const int R = 64;
    std::vector<double> shell_max(R + 1, 0.0), shell_sum(R + 1, 0.0);
    double total = 0.0;
    int snow_far = 0, nodes = 0;
    for (size_t n = 0; n < N; ++n) {
        if (mass[n] <= 0.0f) continue;
        const int i = n % sp.res_x, j = (n / sp.res_x) % sp.grid_res, k = n / ((size_t)sp.res_x * sp.grid_res);
        const double r = std::sqrt((double)(i - ci) * (i - ci) + (double)(j - cj) * (j - cj) + (double)(k - ck) * (k - ck));
        const int ri = std::min(R, (int)std::lround(r));
        snow_far = std::max(snow_far, ri); ++nodes;
        const double dx = b[n].x - a[n].x, dy = b[n].y - a[n].y, dz = b[n].z - a[n].z;
        const double d = std::sqrt(dx * dx + dy * dy + dz * dz) / sp.probe_dv;
        shell_max[ri] = std::max(shell_max[ri], d);
        shell_sum[ri] += d;
        total += d;
    }
    const double peak = shell_max[0];
    auto reach = [&](double frac) { int r = 0; for (int s = 0; s <= R; ++s) if (shell_max[s] >= frac * peak) r = s; return r; };
    auto within = [&](int rad) { double s = 0; for (int q = 0; q <= std::min(rad, R); ++q) s += shell_sum[q]; return total > 0 ? s / total : 0.0; };
    std::printf("probe step %d: node (%d,%d,%d), %d snow nodes reaching %d cells away; response at the node %.3f of the nudge\n",
                step, ci, cj, ck, nodes, snow_far, peak);
    std::printf("  furthest cell still at 10%% / 1%% / 0.1%% of that: %d / %d / %d cells\n", reach(0.1), reach(0.01), reach(0.001));
    std::printf("  share of the total change within 2 / 4 / 8 / 16 cells: %.2f / %.2f / %.2f / %.2f\n",
                within(2), within(4), within(8), within(16));
    std::printf("  largest change by distance:");
    for (int s = 0; s <= std::min(R, snow_far); s += (s < 8 ? 1 : 4)) std::printf(" %d:%.2g", s, shell_max[s]);
    std::printf("\n");
}

void grid_update_surrogate(Grid& g, const SimParams& sp) {
    // TODO: run the CNN on the GPU directly on g.mass / g.vel, write g.vel_new
}
