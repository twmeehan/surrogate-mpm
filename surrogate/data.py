"""Dataset of implicit-solve records for training the warm-start U-Net.

Records come from the simulator's dataset writer (tools/dataset_format.md).
Each sample is one body's crop at one step:
  x       (36, Z, Y, X) float32 inputs, normalised (stats.json)
  y       (3, Z, Y, X)  float32 target dv = x_implicit - b, divided by stats target_scale
  m       (1, Z, Y, X)  float32 nodal mass (loss weight)
  free    (3, Z, Y, X)  bool, the solve's unknowns: node has mass and the component is not held
  b       (3, Z, Y, X)  float32 right-hand side (for metrics)

Augmentation: mirror x, mirror z, swap x and z (8 combinations), with vector
and tensor channels transformed to match. Never y (gravity).
"""
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import mpmds  # noqa: E402

# channel groups (see tools/dataset_format.md)
VEC = {"b": [1, 2, 3], "dtf": [4, 5, 6], "held": [7, 8, 9], "normal": [25, 26, 27], "solid_v": [28, 29, 30],
       "other_v": [32, 33, 34]}
SCALAR = [0, 10, 11, 12, 19, 20, 21, 22, 23, 31]
V_SYM = [13, 14, 15, 16, 17, 18]           # xx yy zz xy xz yz
BINARY = [7, 8, 9, 35]
NC = 36            # channels stored in a record
NG = 9             # velocity-gradient channels added by the loader: dt * d b_i / d x_j
NIN = NC + NG      # network input channels
DT, DX = 4e-4, 1.0 / 128     # the dataset's fixed step and cell size


def load_split(root, split):
    man = json.load(open(f"{root}/manifest.json"))
    out = []
    for t in man["trajectories"]:
        if t["split"] != split:
            continue
        d = f"{root}/traj_{t['id']:04d}"
        if not os.path.exists(f"{d}/stats.json"):
            continue
        for e in mpmds.read_index(d):
            e["dir"] = d
            e["category"] = t["category"]
            out.append(e)
    return out


def raw(entry):
    """Reads one record: inputs (fp32), target, mass, b."""
    with open(f"{entry['dir']}/samples.bin", "rb") as f:
        r = mpmds.read_record(entry["dir"], entry, f)
    inp = r["input"].astype(np.float32)
    tgt = r["target"].astype(np.float32)
    b = r["recon"][0:3].copy()
    m = r["recon"][3:4].copy()
    return inp, tgt, m, b


def features(inp, m, b):
    """Network inputs (NIN channels, fp32, before normalisation) from a record.

    The solve does not depend on a uniform velocity (a rigid translation makes no
    strain), so velocities are taken relative to the body's mass-weighted mean,
    from the exact fp32 b. The correction depends on differences of b between
    neighbouring nodes, which fp16 storage and bf16 compute would lose, so the
    velocity gradient is added explicitly: dt * d b_i / d x_j by central
    differences over nodes with mass (one-sided at the snow's edge, 0 where
    neither neighbour has mass).
    """
    occ = m[0] > 0
    mt = float(m[0][occ].sum())
    vbar = (b[:, occ] * m[0][occ]).sum(1) / mt if mt > 0 else np.zeros(3, np.float32)
    x = np.empty((NIN,) + inp.shape[1:], np.float32)
    x[:NC] = inp
    br = (b - vbar[:, None, None, None]) * occ
    x[1:4] = br
    for cs in (VEC["solid_v"], VEC["other_v"]):
        x[cs] = inp[cs] - vbar[:, None, None, None]
    x[cs] *= (inp[31] > 0)                         # other bodies' velocity only where they are
    o = occ.astype(np.float32)
    for j, ax in enumerate((3, 2, 1)):             # x, y, z are array axes 3, 2, 1 of (C, Z, Y, X)
        a = ax - 1                                 # axis within (Z, Y, X)
        bp = np.roll(br, -1, axis=ax); bm = np.roll(br, 1, axis=ax)
        op = np.roll(o, -1, axis=a); om = np.roll(o, 1, axis=a)
        # no wrap-around at the crop faces
        sl = [slice(None)] * 3; sl[a] = -1; op[tuple(sl)] = 0
        sl[a] = 0; om[tuple(sl)] = 0
        both = op * om; only_p = op * (1 - om); only_m = om * (1 - op)
        d = (both * (bp - bm) * 0.5 + only_p * (bp - br) + only_m * (br - bm)) * o
        x[NC + j::3][:3] = d * (DT / DX)           # channels NC + 3 i + j: dt * d b_i / d x_j
    return x


def compute_stats(entries, n=300, seed=0):
    """Per-channel normalisation from training records, over nodes with mass."""
    rng = random.Random(seed)
    pick = rng.sample(entries, min(n, len(entries)))
    sums = np.zeros(NIN); sq = np.zeros(NIN); cnt = 0
    tsq = 0.0; tm = 0.0
    for e in pick:
        inp, tgt, m, b = raw(e)
        inp = features(inp, m, b)
        occ = inp[35] > 0.5
        v = inp[:, occ].astype(np.float64)
        v = np.clip(v, -1e3, 1e3)            # ignore the near-empty edge nodes' huge values in the statistics
        sums += v.sum(1); sq += (v * v).sum(1); cnt += v.shape[1]
        mm = m[0][occ].astype(np.float64)
        tsq += float((mm * (tgt[:, occ].astype(np.float64) ** 2).sum(0)).sum()); tm += float(mm.sum())
    mean = sums / cnt
    std = np.sqrt(np.maximum(sq / cnt - mean ** 2, 1e-12))
    scale = np.ones(NIN); shift = np.zeros(NIN)
    for c in SCALAR:
        shift[c] = mean[c]; scale[c] = std[c]
    for name, cs in VEC.items():
        if name in ("held", "normal"):
            continue
        rms = np.sqrt(np.mean([sq[c] / cnt for c in cs]))     # one scale per vector, zero mean: keeps mirror symmetry
        for c in cs:
            scale[c] = rms
    rms = np.sqrt(np.mean([sq[c] / cnt for c in V_SYM]))
    for c in V_SYM:
        scale[c] = rms
    rms = np.sqrt(np.mean([sq[c] / cnt for c in range(NC, NIN)]))   # one scale for the whole gradient
    for c in range(NC, NIN):
        scale[c] = rms
    scale[24] = 16.0                                            # sdf in cells, clamped to +-16
    # channels that never vary in the training data (e.g. other bodies when every
    # scene has one body) keep physical scales: velocities like b, masses as fill fractions
    vel = scale[1]
    for c in VEC["solid_v"] + VEC["other_v"]:
        if scale[c] < 1e-6:
            scale[c] = vel
    if scale[31] < 1e-3:
        shift[31], scale[31] = 0.0, 1.0
    return {"shift": shift.tolist(), "scale": scale.tolist(),
            "target_scale": float(np.sqrt(tsq / tm)), "records": len(pick)}


def augment(inp, tgt, m, b, k):
    """k in 0..7: bit 0 mirror x, bit 1 mirror z, bit 2 swap x and z. Arrays are (C, Z, Y, X)."""
    def neg(a, chans):
        a[chans] *= -1

    if k & 4:                                   # swap x and z: transpose axes, swap components
        inp = inp.transpose(0, 3, 2, 1).copy(); tgt = tgt.transpose(0, 3, 2, 1).copy()
        m = m.transpose(0, 3, 2, 1).copy(); b = b.transpose(0, 3, 2, 1).copy()
        for cs in VEC.values():
            inp[[cs[0], cs[2]]] = inp[[cs[2], cs[0]]]
        inp[[13, 15]] = inp[[15, 13]]           # xx <-> zz
        inp[[16, 18]] = inp[[18, 16]]           # xy <-> zy (= yz); xz stays
        tgt[[0, 2]] = tgt[[2, 0]]; b[[0, 2]] = b[[2, 0]]
    if k & 1:                                   # mirror x
        inp = inp[:, :, :, ::-1].copy(); tgt = tgt[:, :, :, ::-1].copy()
        m = m[:, :, :, ::-1].copy(); b = b[:, :, :, ::-1].copy()
        neg(inp, [cs[0] for n, cs in VEC.items() if n != "held"] + [16, 17])
        tgt[0] *= -1; b[0] *= -1
    if k & 2:                                   # mirror z
        inp = inp[:, ::-1].copy(); tgt = tgt[:, ::-1].copy(); m = m[:, ::-1].copy(); b = b[:, ::-1].copy()
        neg(inp, [cs[2] for n, cs in VEC.items() if n != "held"] + [17, 18])
        tgt[2] *= -1; b[2] *= -1
    return inp, tgt, m, b


class Records(torch.utils.data.Dataset):
    def __init__(self, entries, stats, augment=False):
        self.e = entries
        self.shift = np.array(stats["shift"], np.float32)[:, None, None, None]
        self.scale = np.array(stats["scale"], np.float32)[:, None, None, None]
        self.ts = float(stats["target_scale"])
        self.aug = augment

    def __len__(self):
        return len(self.e)

    def __getitem__(self, key):
        i, k = key if isinstance(key, tuple) else (key, 0)
        e = self.e[i]
        inp, tgt, m, b = raw(e)
        if self.aug and k:
            inp, tgt, m, b = augment(inp, tgt, m, b, k)
        held = inp[7:10] > 0.5
        occ = inp[35:36] > 0.5
        free = occ & ~held
        f = features(inp, m, b)
        x = np.clip((f - self.shift) / self.scale, -20.0, 20.0)
        x[BINARY] = f[BINARY]
        return {"x": torch.from_numpy(x), "y": torch.from_numpy(tgt / self.ts), "m": torch.from_numpy(m),
                "free": torch.from_numpy(free), "b": torch.from_numpy(b), "idx": i}


class SizeBatches(torch.utils.data.Sampler):
    """Batches of records with the same crop size, shuffled each epoch. Yields
    (index, augmentation) pairs; with augment, the x/z swap is shared by the
    whole batch so the shapes still match."""

    def __init__(self, entries, batch, shuffle=True, seed=0, augment=False):
        self.groups = {}
        for i, e in enumerate(entries):
            self.groups.setdefault(tuple(e["size"]), []).append(i)
        self.batch, self.shuffle, self.epoch, self.seed, self.aug = batch, shuffle, 0, seed, augment

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        out = []
        for idx in self.groups.values():
            idx = list(idx)
            if self.shuffle:
                rng.shuffle(idx)
            for k in range(0, len(idx), self.batch):
                chunk = idx[k:k + self.batch]
                if self.aug:
                    swap = rng.randrange(2) * 4
                    out.append([(i, swap | rng.randrange(4)) for i in chunk])
                else:
                    out.append([(i, 0) for i in chunk])
        if self.shuffle:
            rng.shuffle(out)
        return iter(out)

    def __len__(self):
        return sum((len(v) + self.batch - 1) // self.batch for v in self.groups.values())


def collate(items):
    return {k: (torch.stack([it[k] for it in items]) if k != "idx" else [it[k] for it in items]) for k in items[0]}
