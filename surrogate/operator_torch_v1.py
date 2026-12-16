"""The implicit solve's operator on a record's crop, in PyTorch (GPU), and the
solver's conjugate-residual method, to measure warm starts offline.

Mirrors hessian_kernel / take_Hu / the CR loop in src/grid_update.cu and
tools/mpmds.operator_apply (which the dataset validator checks against the
solver's own residual). The operator is the one of the solve's final pass
(its yield projection is fixed), so iteration counts are those of that pass.
"""
import numpy as np
import torch


class CropOperator:
    def __init__(self, rec, op, scale, dev="cuda", dtype=torch.float64):
        h = rec["header"]
        dx = h["dx"]
        ox, oy, oz = h["origin"]
        self.sx, self.sy, self.sz = h["size"]
        res = np.array(h["grid"])
        o = op[(op[:, 13] != 0) | (op[:, 14] != 0)].astype(np.float64)
        pos = o[:, 0:3]
        gx = pos / dx
        base = np.clip(np.floor(gx - 0.5).astype(np.int64), 0, res - 3)
        fx = gx - base
        w = np.stack([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2], axis=2)
        dw = np.stack([(fx - 1.5) / dx, -2.0 * (fx - 1.0) / dx, (fx - 0.5) / dx], axis=2)
        offs = np.array([(a, b, c) for c in range(3) for b in range(3) for a in range(3)])
        wx = w[:, 0, offs[:, 0]]; wy = w[:, 1, offs[:, 1]]; wz = w[:, 2, offs[:, 2]]
        dwx = dw[:, 0, offs[:, 0]]; dwy = dw[:, 1, offs[:, 1]]; dwz = dw[:, 2, offs[:, 2]]
        gw = np.stack([dwx * wy * wz, wx * dwy * wz, wx * wy * dwz], axis=2)
        li = base[:, None, 0] + offs[None, :, 0] - ox
        lj = base[:, None, 1] + offs[None, :, 1] - oy
        lk = base[:, None, 2] + offs[None, :, 2] - oz
        flat = (lk * self.sy + lj) * self.sx + li
        F = o[:, 4:13].reshape(-1, 3, 3)
        Us, Sg, Vt = np.linalg.svd(F)
        R = Us @ Vt
        neg = np.linalg.det(R) < 0
        if neg.any():
            Us[neg, :, 2] *= -1; Sg[neg, 2] *= -1; R = Us @ Vt
        S = np.transpose(Vt, (0, 2, 1)) @ (Sg[:, :, None] * Vt)
        Minv = np.linalg.inv(np.trace(S, axis1=1, axis2=2)[:, None, None] * np.eye(3) - S)
        cof = np.zeros_like(F)
        for r in range(3):
            for q in range(3):
                a, b_, e, d = (r + 1) % 3, (r + 2) % 3, (q + 1) % 3, (q + 2) % 3
                cof[:, r, q] = F[:, a, e] * F[:, b_, d] - F[:, a, d] * F[:, b_, e]
        T = lambda a: torch.as_tensor(a, device=dev, dtype=dtype)
        self.flat = torch.as_tensor(flat.reshape(-1), device=dev)
        self.gw, self.F, self.R, self.Minv, self.cof = T(gw), T(F), T(R), T(Minv), T(cof)
        self.mu, self.lam, self.jm1, self.vol = T(o[:, 13]), T(o[:, 14]), T(o[:, 15]), T(o[:, 3])
        self.yq = T(o[:, 16:37].reshape(-1, 3, 7))
        self.scale = scale
        m = rec["recon"][3].reshape(-1).astype(np.float64)
        self.m = T(m)
        held = rec["input"][7:10].reshape(3, -1).T > 0.5
        self.free = T((~held) & (m[:, None] > 0))
        self.nz = self.m > 0
        self.V = self.sx * self.sy * self.sz
        self.dev, self.dtype = dev, dtype

    def _yproj(self, M):
        for a in range(3):
            q0 = self.yq[:, a, 0]
            uu = self.yq[:, a, 1:4]; vv = self.yq[:, a, 4:7]
            s = q0 * torch.einsum("pr,prk,pk->p", uu, M, vv)
            M = M - s[:, None, None] * uu[:, :, None] * vv[:, None, :]
        return M

    def apply_A(self, u):
        """scale * (H u) / m on the free components; u is (V, 3)."""
        un = u[self.flat].view(-1, 27, 3)
        D = torch.einsum("pnr,pnc->prc", un, self.gw)
        dF = self._yproj(D @ self.F)
        A = self.R.transpose(1, 2) @ dF
        wv = torch.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], 1)
        x = torch.einsum("pij,pj->pi", self.Minv, wv)
        X = torch.zeros_like(A)
        X[:, 0, 1] = -x[:, 2]; X[:, 0, 2] = x[:, 1]; X[:, 1, 0] = x[:, 2]
        X[:, 1, 2] = -x[:, 0]; X[:, 2, 0] = -x[:, 1]; X[:, 2, 1] = x[:, 0]
        dR = self.R @ X
        F = self.F
        dcof = torch.zeros_like(F)
        for r in range(3):
            for q in range(3):
                a, b_, e, d = (r + 1) % 3, (r + 2) % 3, (q + 1) % 3, (q + 2) % 3
                dcof[:, r, q] = (dF[:, a, e] * F[:, b_, d] + F[:, a, e] * dF[:, b_, d]
                                 - dF[:, a, d] * F[:, b_, e] - F[:, a, d] * dF[:, b_, e])
        dJ = (self.cof * dF).sum((1, 2))
        dP = 2.0 * self.mu[:, None, None] * (dF - dR) + self.lam[:, None, None] * (
            self.cof * dJ[:, None, None] + self.jm1[:, None, None] * dcof)
        dP = self._yproj(dP)
        G = dP @ F.transpose(1, 2)
        contrib = self.vol[:, None, None] * torch.einsum("prc,pnc->pnr", G, self.gw)
        acc = torch.zeros(self.V, 3, device=self.dev, dtype=self.dtype)
        acc.index_add_(0, self.flat, contrib.reshape(-1, 3))
        out = torch.zeros_like(acc)
        out[self.nz] = self.scale * acc[self.nz] / self.m[self.nz, None]
        return out * self.free

    def dot(self, a, b):
        return (self.m[:, None] * a * b).sum()

    def residual(self, b, x):
        """r = b - x - A x on the free components (held components of x stay at b)."""
        return (b - x - self.apply_A(x)) * self.free

    def cr(self, b, x0, tol=1e-3, max_iter=1000):
        """The solver's conjugate residuals from x0 (held components set to b, as the
        solver holds them). Returns (iterations, relative residual history)."""
        held = 1.0 - self.free
        x = x0 * self.free + b * held
        bf = b * self.free
        bb = self.dot(b, b)
        stop = tol * tol * bb
        r = self.residual(b, x)
        rr = self.dot(r, r)
        hist = [float(torch.sqrt(rr / bb))]
        if rr <= stop:
            return 0, hist
        E = lambda u: u + self.apply_A(u)          # u is zero on held components
        p = r.clone(); Er = E(r); Ep = Er.clone()
        rEr = self.dot(r, Er)
        for k in range(1, max_iter + 1):
            alpha = rEr / self.dot(Ep, Ep)
            x = x + alpha * p
            r = r - alpha * Ep
            rr = self.dot(r, r)
            hist.append(float(torch.sqrt(rr / bb)))
            if rr <= stop:
                return k, hist
            Er = E(r)
            rEr_new = self.dot(r, Er)
            beta = rEr_new / rEr
            rEr = rEr_new
            p = r + beta * p
            Ep = Er + beta * Ep
        return max_iter, hist

    def cr_iterates(self, b, k):
        """The first k iterates of conjugate residuals from b (held components stay at b)."""
        x = b.clone()
        r = self.residual(b, x)
        E = lambda u: u + self.apply_A(u)
        p = r.clone(); Er = E(r); Ep = Er.clone(); rEr = self.dot(r, Er)
        xs = []
        for _ in range(k):
            al = rEr / self.dot(Ep, Ep)
            x = x + al * p
            r = r - al * Ep
            xs.append(x.clone())
            Er = E(r); n = self.dot(r, Er); be = n / rEr; rEr = n
            p = r + be * p; Ep = Er + be * Ep
        return xs

