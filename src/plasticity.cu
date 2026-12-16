#include "solver.h"
#include "svd.h"

// Snow plasticity (Stomakhin et al. 2013). G2P has just advanced F_e as if the
// whole deformation were elastic. Any stretch or compression beyond the
// critical thresholds is moved out of F_e and into F_p, where it is permanent:
// that is what makes snow crumble and pack instead of springing back.
__global__ void plasticity_kernel(Particles p, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    float* Fe = &p.F_e[9 * i];
    float* Fp = &p.F_p[9 * i];

    // Loose grain: torn and sparse. No elastic state to keep, so no stress.
    if (sp.loose > 0.0f && p.dens[i] < sp.loose && det3(Fp) > 1.02f) {
        const float s = cbrtf(sp.loose_jp);
        for (int k = 0; k < 9; ++k) {
            float id = (k % 4 == 0) ? 1.0f : 0.0f;
            Fe[k] = id;
            Fp[k] = s * id;
        }
        return;
    }

    float F_total[9];
    mul3(Fe, Fp, F_total);                 // total deformation is unchanged by the split

    float U[9], S[3], V[9];
    svd3(Fe, U, S, V);
    float over = 0.0f;                     // plastic stretch this step, summed over axes
    // Strength variation applies to tension only: weak snow tears sooner, but
    // is no easier to crush (a crushable ball just flattens and absorbs the impact).
    float cs = sp.crit_stretch * p.strength[i];
    const float cc = sp.crit_compress;
    if (sp.brittle > 0.0f)
        cs *= fmaxf(expf(-sp.brittle * fmaxf(1.0f - det3(Fp), 0.0f)), sp.brittle_min);
    const bool released = p.field[i] >= sp.body_fields;
    if (released) cs = 0.0f;               // released snow carries no tension
    for (int a = 0; a < 3; ++a) {
        over += fmaxf(logf(S[a] / (1.0f + cs)), 0.0f);
        S[a] = fminf(fmaxf(S[a], 1.0f - cc), 1.0f + cs);
    }
    p.alpha[i] = fminf(p.alpha[i] + over, 10.0f);

    // F_e = U S V^T,   F_p = V S^-1 U^T F_total
    float VSinvUt[9];
    for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
        float fe = 0.0f, m = 0.0f;
        for (int k = 0; k < 3; ++k) {
            fe += U[3 * r + k] * S[k] * V[3 * c + k];
            m  += V[3 * r + k] / S[k] * U[3 * c + k];
        }
        Fe[3 * r + c]      = fe;
        VSinvUt[3 * r + c] = m;
    }
    float Fp_new[9];
    mul3(VSinvUt, F_total, Fp_new);
    for (int k = 0; k < 9; ++k) Fp[k] = Fp_new[k];
    // Release: torn snow leaves its body's field for that body's debris field, for good.
    if (sp.release > 0.0f && !released && det3(Fp_new) > 1.0f + sp.release) p.field[i] += sp.body_fields;
}

// Non-Associated Cam-Clay plasticity, following Algorithm 2 of the CD-MPM
// supplement (Wolper et al. 2019). The yield surface is an ellipse in
// (pressure p, shear q):
//   y = (1 + 2 beta) q^2 + M^2 (p + beta p0)(p - p0) <= 0
// p0 is the compressive strength; it grows as the snow is compacted and falls
// to almost nothing as it is pulled apart (alpha tracks that history).
//   Case 1: squeezed past p0        -> plastic compaction, snow hardens
//   Case 2: pulled past -beta p0    -> tensile failure, snow softens
//   Case 3: too much shear          -> slides at constant volume; hardens on the
//                                      compressive side, softens on the tensile side
__global__ void camclay_kernel(Particles p, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    float* Fe = &p.F_e[9 * i];
    float U[9], S[3], V[9];
    svd3(Fe, U, S, V);

    const float d     = 3.0f;
    const float mu    = sp.youngs / (2.0f * (1.0f + sp.poisson));
    const float kappa = sp.youngs / (3.0f * (1.0f - 2.0f * sp.poisson));
    const float beta  = sp.cc_beta, M2 = sp.cc_M * sp.cc_M;
    float alpha = p.alpha[i];

    // The small constant keeps the yield surface from shrinking to a point.
    // The cap keeps the Case 1 square root real (p0 must stay below kappa / 2).
    const float p0 = kappa * fminf(1e-5f + sinhf(sp.cc_xi * fmaxf(-alpha, 0.0f)), 0.45f);

    const float J_tr = S[0] * S[1] * S[2];
    const float S2[3] = {S[0] * S[0], S[1] * S[1], S[2] * S[2]};
    const float trS2 = S2[0] + S2[1] + S2[2];
    const float sc = mu * powf(J_tr, -2.0f / d);
    const float s_tr[3] = {sc * (S2[0] - trS2 / d), sc * (S2[1] - trS2 / d), sc * (S2[2] - trS2 / d)};
    const float s_norm = sqrtf(s_tr[0] * s_tr[0] + s_tr[1] * s_tr[1] + s_tr[2] * s_tr[2]);
    const float p_tr = -0.5f * kappa * (J_tr - 1.0f / J_tr) * J_tr;

    float Sn[3] = {S[0], S[1], S[2]};
    bool changed = false;

    if (p_tr > p0) {                                   // Case 1
        float J_new = sqrtf(fmaxf(-2.0f * p0 / kappa + 1.0f, 0.05f));
        Sn[0] = Sn[1] = Sn[2] = cbrtf(J_new);
        alpha += logf(J_tr / J_new);
        changed = true;
    } else if (p_tr < -beta * p0) {                    // Case 2
        float J_new = sqrtf(2.0f * beta * p0 / kappa + 1.0f);
        Sn[0] = Sn[1] = Sn[2] = cbrtf(J_new);
        alpha += logf(J_tr / J_new);
        changed = true;
    } else {
        const float ys = (1.0f + 2.0f * beta) * (6.0f - d) / 2.0f;
        const float yp = M2 * (p_tr + beta * p0) * (p_tr - p0);          // <= 0 here
        const float y  = ys * s_norm * s_norm + yp;
        if (y >= 1e-4f && s_norm > 1e-12f) {           // Case 3
            if (p0 > 1e-4f && p_tr < p0 - 1e-4f && p_tr > -beta * p0 + 1e-4f) {
                // hardening: where the line from the trial state to the ellipse
                // centre crosses the ellipse decides how much alpha moves
                const float pc = (1.0f - beta) * p0 / 2.0f;
                const float q_tr = sqrtf((6.0f - d) / 2.0f) * s_norm;
                float dir0 = pc - p_tr, dir1 = -q_tr;
                const float dn = sqrtf(dir0 * dir0 + dir1 * dir1);
                dir0 /= dn; dir1 /= dn;
                const float Cq = M2 * (pc + beta * p0) * (pc - p0);
                const float Bq = M2 * dir0 * (2.0f * pc - p0 + beta * p0);
                const float Aq = M2 * dir0 * dir0 + (1.0f + 2.0f * beta) * dir1 * dir1;
                const float disc = sqrtf(fmaxf(Bq * Bq - 4.0f * Aq * Cq, 0.0f));
                const float p1 = pc + (-Bq + disc) / (2.0f * Aq) * dir0;
                const float p2 = pc + (-Bq - disc) / (2.0f * Aq) * dir0;
                const float px = ((p_tr - pc) * (p1 - pc) > 0.0f) ? p1 : p2;
                const float Jx = sqrtf(fabsf(-2.0f * px / kappa + 1.0f));
                if (Jx > 1e-4f) alpha += logf(J_tr / Jx);
            }
            // put the shear stress back on the yield surface, pressure unchanged
            const float k = sqrtf(fmaxf(-yp / ys, 0.0f)) * powf(J_tr, 2.0f / d) / mu / s_norm;
            for (int a = 0; a < 3; ++a) Sn[a] = sqrtf(fmaxf(k * s_tr[a] + trS2 / d, 1e-6f));
            changed = true;
        }
    }

    p.alpha[i] = fminf(fmaxf(alpha, -2.0f), sp.cc_alpha_max);
    if (!changed) return;
    for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
        Fe[3 * r + c] = U[3 * r] * Sn[0] * V[3 * c] + U[3 * r + 1] * Sn[1] * V[3 * c + 1]
                      + U[3 * r + 2] * Sn[2] * V[3 * c + 2];
}

void update_plasticity(Particles& p, const SimParams& sp) {
    const int B = 256;
    if (sp.model == 1) camclay_kernel<<<(p.count + B - 1) / B, B>>>(p, sp);
    else               plasticity_kernel<<<(p.count + B - 1) / B, B>>>(p, sp);
}
