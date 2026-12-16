// 3x3 singular value decomposition for the snow model, usable in kernels.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

// F = U * diag(S) * V^T, all matrices row-major float[9].
// Method: Jacobi eigen-decomposition of F^T F gives V and S^2; U = F V S^-1.
// This is accurate when F is well-conditioned, which holds for snow: the
// plasticity clamp keeps the elastic singular values within a few percent of 1.
// It is not a general-purpose SVD (it degrades for near-singular F).
__host__ __device__ inline void svd3(const float* F, float* U, float* S, float* V) {
    float C[9];
    for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
        C[3 * r + c] = F[r] * F[c] + F[3 + r] * F[3 + c] + F[6 + r] * F[6 + c];

    for (int k = 0; k < 9; ++k) V[k] = (k % 4 == 0) ? 1.0f : 0.0f;

    const int P[3] = {0, 0, 1}, Q[3] = {1, 2, 2};
    for (int sweep = 0; sweep < 6; ++sweep)
    for (int pair = 0; pair < 3; ++pair) {
        int p = P[pair], q = Q[pair];
        float apq = C[3 * p + q];
        if (fabsf(apq) < 1e-20f) continue;
        float theta = (C[3 * q + q] - C[3 * p + p]) / (2.0f * apq);
        float t = copysignf(1.0f, theta) / (fabsf(theta) + sqrtf(theta * theta + 1.0f));
        float c = 1.0f / sqrtf(t * t + 1.0f), s = t * c;

        for (int k = 0; k < 3; ++k) {            // columns p, q of C and V
            float a = C[3 * k + p], b = C[3 * k + q];
            C[3 * k + p] = c * a - s * b;  C[3 * k + q] = s * a + c * b;
            a = V[3 * k + p]; b = V[3 * k + q];
            V[3 * k + p] = c * a - s * b;  V[3 * k + q] = s * a + c * b;
        }
        for (int k = 0; k < 3; ++k) {            // rows p, q of C
            float a = C[3 * p + k], b = C[3 * q + k];
            C[3 * p + k] = c * a - s * b;  C[3 * q + k] = s * a + c * b;
        }
    }

    for (int a = 0; a < 3; ++a) {
        S[a] = sqrtf(fmaxf(C[4 * a], 1e-12f));
        for (int r = 0; r < 3; ++r)
            U[3 * r + a] = (F[3 * r] * V[a] + F[3 * r + 1] * V[3 + a] + F[3 * r + 2] * V[6 + a]) / S[a];
    }
}

__host__ __device__ inline float det3(const float* M) {
    return M[0] * (M[4] * M[8] - M[5] * M[7])
         - M[1] * (M[3] * M[8] - M[5] * M[6])
         + M[2] * (M[3] * M[7] - M[4] * M[6]);
}

// out = A * B
__host__ __device__ inline void mul3(const float* A, const float* B, float* out) {
    for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
        out[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
}
