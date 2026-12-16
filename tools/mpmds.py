"""Reader for the warm-start dataset written by the simulator (src/dataset.cu).

Each trajectory directory holds samples.bin, index.jsonl, optional operator.bin
and stats.json. See tools/dataset_format.md for the layout.

    import mpmds
    recs = mpmds.read_index(traj_dir)
    r = mpmds.read_record(traj_dir, recs[0])
    r["input"]   # float16 (36, Z, Y, X)
    r["target"]  # float32 or float16 (3, Z, Y, X): v_implicit - b
    r["recon"]   # float32 (4, Z, Y, X): b (3), mass
"""
import json
import struct
import zlib

import numpy as np

CHANNELS = [
    "mass", "b_x", "b_y", "b_z", "dtf_x", "dtf_y", "dtf_z", "held_x", "held_y", "held_z",
    "stiffness", "log_Jp", "Je_minus_1", "V_xx", "V_yy", "V_zz", "V_xy", "V_xz", "V_yz",
    "tension_headroom", "compression_headroom", "strength", "loose", "hardening_active",
    "sdf", "normal_x", "normal_y", "normal_z", "solid_vx", "solid_vy", "solid_vz",
    "other_mass", "other_vx", "other_vy", "other_vz", "occupied",
]
PHASES = ["flight", "impact", "deformation", "contact", "settling"]

_HDR = struct.Struct("<4s i iiiii ffff 3i 3i 3i i i ii i 4i iiiii dddd f ii ffffff i i 4Q 4Q")
_HDR_FIELDS = ["magic", "version", "traj", "field", "fields", "step", "sample", "time", "dt", "dx", "density",
               "grid", "origin", "size", "channels", "target_dtype", "active_in_crop", "active_in_field",
               "particles", "iters", "passes", "iters_total", "hit_max", "converged_global", "converged_field",
               "rr_global", "bb_global", "rr_field", "bb_field", "tol", "phase", "phase_flags",
               "speed", "corr", "solid_frac", "contact_frac", "yield_frac", "loose_frac", "op_written", "nblocks",
               "comp", "raw"]
_OPH = struct.Struct("<4s i iiiiii fff QQ")
_GROUPS = {"grid": 3, "origin": 3, "size": 3, "iters": 4, "comp": 4, "raw": 4}


def _unpack_header(buf):
    vals = list(_HDR.unpack(buf))
    out, k = {}, 0
    for name in _HDR_FIELDS:
        n = _GROUPS.get(name, 1)
        out[name] = vals[k] if n == 1 else list(vals[k:k + n])
        k += n
    assert out["magic"] == b"MPMS", out["magic"]
    return out


def read_index(traj_dir):
    with open(f"{traj_dir}/index.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_record(traj_dir, entry, f=None):
    own = f is None
    if own:
        f = open(f"{traj_dir}/samples.bin", "rb")
    f.seek(entry["offset"])
    h = _unpack_header(f.read(_HDR.size))
    sx, sy, sz = h["size"]
    V = sx * sy * sz
    blocks = [zlib.decompress(f.read(h["comp"][b])) for b in range(h["nblocks"])]
    if own:
        f.close()
    r = {"header": h}
    r["input"] = np.frombuffer(blocks[0], np.float16).reshape(h["channels"], sz, sy, sx)
    tdt = np.float16 if h["target_dtype"] == 1 else np.float32
    r["target"] = np.frombuffer(blocks[1], tdt).reshape(3, sz, sy, sx)
    r["recon"] = np.frombuffer(blocks[2], np.float32).reshape(4, sz, sy, sx)
    if h["nblocks"] > 3:
        v = np.frombuffer(blocks[3], np.float32).reshape(-1, 8)
        r["verify_node"] = v[:, 0].copy().view(np.int32)
        r["verify"] = v[:, 1:]          # b (3), x (3), mass
    assert V * h["channels"] * 2 == len(blocks[0])
    return r


def iter_records(traj_dir):
    idx = read_index(traj_dir)
    with open(f"{traj_dir}/samples.bin", "rb") as f:
        for e in idx:
            yield e, read_record(traj_dir, e, f)


def read_operators(traj_dir):
    """Yields (header dict, array (count, 37)) for every operator record."""
    with open(f"{traj_dir}/operator.bin", "rb") as f:
        while True:
            buf = f.read(_OPH.size)
            if len(buf) < _OPH.size:
                return
            v = _OPH.unpack(buf)
            h = dict(zip(["magic", "version", "traj", "field", "step", "sample", "count", "floats",
                          "scale", "dt", "dx", "comp", "raw"], v))
            assert h["magic"] == b"MPMO"
            a = np.frombuffer(zlib.decompress(f.read(h["comp"])), np.float32).reshape(h["count"], h["floats"])
            yield h, a


def operator_apply(rec, op, u, scale):
    """Applies the implicit operator's stiffness part to a crop velocity field.

    rec: a record (from read_record); op: (count, 37) operator particles of the
    same step and field; u: (3, Z, Y, X) velocities on the crop; scale: beta dt^2
    from the operator header. Returns
    scale * (H u) / m on the free components (zero on held ones and empty nodes),
    in float64. Mirrors hessian_kernel / take_Hu in src/grid_update.cu.
    """
    h = rec["header"]
    dx = h["dx"]
    ox, oy, oz = h["origin"]
    sx, sy, sz = h["size"]
    res = h["grid"]
    pos = op[:, 0:3].astype(np.float64)
    vol = op[:, 3].astype(np.float64)
    F = op[:, 4:13].astype(np.float64).reshape(-1, 3, 3)
    mu, lam, jm1 = op[:, 13].astype(np.float64), op[:, 14].astype(np.float64), op[:, 15].astype(np.float64)
    yq = op[:, 16:37].astype(np.float64).reshape(-1, 3, 7)
    live = (mu != 0) | (lam != 0)
    pos, vol, F, mu, lam, jm1, yq = pos[live], vol[live], F[live], mu[live], lam[live], jm1[live], yq[live]
    P = len(pos)

    # stencil (quadratic B-splines), as make_stencil
    gx = pos / dx
    base = np.floor(gx - 0.5).astype(np.int64)
    base = np.clip(base, 0, np.array(res) - 3)
    fx = gx - base
    w = np.stack([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2], axis=2)   # (P, axis, 3)
    dw = np.stack([(fx - 1.5) / dx, -2.0 * (fx - 1.0) / dx, (fx - 0.5) / dx], axis=2)
    offs = np.array([(a, b, c) for c in range(3) for b in range(3) for a in range(3)])           # (27, 3)
    wx = w[:, 0, offs[:, 0]]; wy = w[:, 1, offs[:, 1]]; wz = w[:, 2, offs[:, 2]]
    dwx = dw[:, 0, offs[:, 0]]; dwy = dw[:, 1, offs[:, 1]]; dwz = dw[:, 2, offs[:, 2]]
    gw = np.stack([dwx * wy * wz, wx * dwy * wz, wx * wy * dwz], axis=2)                        # (P, 27, 3)
    li = base[:, None, 0] + offs[None, :, 0] - ox
    lj = base[:, None, 1] + offs[None, :, 1] - oy
    lk = base[:, None, 2] + offs[None, :, 2] - oz
    assert li.min() >= 0 and lj.min() >= 0 and lk.min() >= 0
    assert li.max() < sx and lj.max() < sy and lk.max() < sz
    flat = (lk * sy + lj) * sx + li                                                             # (P, 27)
    U = u.reshape(3, -1).T.astype(np.float64)                                                    # (V, 3)
    un = U[flat]                                                                                 # (P, 27, 3)
    D = np.einsum("pnr,pnc->prc", un, gw)
    dF = D @ F

    def yproj(M):
        for a in range(3):
            q0 = yq[:, a, 0]
            uu = yq[:, a, 1:4]; vv = yq[:, a, 4:7]
            s = q0 * np.einsum("pr,prk,pk->p", uu, M, vv)
            M = M - s[:, None, None] * uu[:, :, None] * vv[:, None, :]
        return M

    dF = yproj(dF)
    Us, Sg, Vt = np.linalg.svd(F)
    Rm = Us @ Vt
    neg = np.linalg.det(Rm) < 0
    if neg.any():                                  # keep R a rotation, as svd3 does
        Us[neg, :, 2] *= -1
        Sg[neg, 2] *= -1
        Rm = Us @ Vt
    Vm = np.transpose(Vt, (0, 2, 1))
    S = Vm @ (Sg[:, :, None] * Vt)
    Minv = np.linalg.inv(np.trace(S, axis1=1, axis2=2)[:, None, None] * np.eye(3) - S)
    A = np.transpose(Rm, (0, 2, 1)) @ dF
    wv = np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], axis=1)
    x = np.einsum("pij,pj->pi", Minv, wv)
    X = np.zeros((P, 3, 3))
    X[:, 0, 1] = -x[:, 2]; X[:, 0, 2] = x[:, 1]; X[:, 1, 0] = x[:, 2]
    X[:, 1, 2] = -x[:, 0]; X[:, 2, 0] = -x[:, 1]; X[:, 2, 1] = x[:, 0]
    dR = Rm @ X
    cof = np.zeros((P, 3, 3)); dcof = np.zeros((P, 3, 3))
    for r in range(3):
        for q in range(3):
            a, b, e, d = (r + 1) % 3, (r + 2) % 3, (q + 1) % 3, (q + 2) % 3
            cof[:, r, q] = F[:, a, e] * F[:, b, d] - F[:, a, d] * F[:, b, e]
            dcof[:, r, q] = (dF[:, a, e] * F[:, b, d] + F[:, a, e] * dF[:, b, d]
                             - dF[:, a, d] * F[:, b, e] - F[:, a, d] * dF[:, b, e])
    dJ = np.einsum("pij,pij->p", cof, dF)
    dP = 2.0 * mu[:, None, None] * (dF - dR) + lam[:, None, None] * (cof * dJ[:, None, None] + jm1[:, None, None] * dcof)
    dP = yproj(dP)
    G = dP @ np.transpose(F, (0, 2, 1))
    contrib = vol[:, None, None] * np.einsum("prc,pnc->pnr", G, gw)                              # (P, 27, 3)
    acc = np.zeros((sx * sy * sz, 3))
    np.add.at(acc, flat.ravel(), contrib.reshape(-1, 3))
    m = rec["recon"][3].reshape(-1).astype(np.float64)
    held = rec["input"][7:10].reshape(3, -1).T > 0.5
    out = np.zeros_like(acc)
    nz = m > 0
    out[nz] = scale * acc[nz] / m[nz, None]
    out[held] = 0.0
    return out.T.reshape(3, sz, sy, sx)
