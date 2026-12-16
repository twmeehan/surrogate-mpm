"""Train the warm-start U-Net with operator-product inputs (cache from build_cache.py).

    .venv/bin/python surrogate/train_op.py --cache runs/cache_op --out runs/op_unet --epochs 150

Input: 51 channels (data.features with velocities relative to the body's mean,
the velocity gradient, A b and A A b with A the elastic operator), every
velocity-like channel and the target divided by the record's scale s.
Augmentation (on the GPU): mirror x, mirror z, swap x and z, with vectors, the
velocity-gradient tensor and the stretch tensor transformed to match.
Metrics and loss as in train.py, in physical units. Writes OUT/log.jsonl,
OUT/best.pt, OUT/last.pt, OUT/norm.json.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from model import UNet3D, count_params  # noqa: E402

TOL = 1e-3
PHASES = ["flight", "impact", "deformation", "contact", "settling"]
NOP = D.NIN + 6
VECS = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [25, 26, 27], [28, 29, 30], [32, 33, 34],
        [D.NIN, D.NIN + 1, D.NIN + 2], [D.NIN + 3, D.NIN + 4, D.NIN + 5]]
HELD = [7, 8, 9]
NORMAL = [25, 26, 27]
GRAD = lambda i, j: D.NC + 3 * i + j          # dt * d b_i / d x_j
VSYM = {(0, 0): 13, (1, 1): 14, (2, 2): 15, (0, 1): 16, (0, 2): 17, (1, 2): 18}
SCALARS = [0, 10, 11, 12, 19, 20, 21, 22, 23, 31]
BINARY = [7, 8, 9, 35]


def channel_maps():
    """For each of the 8 transforms: channel permutation and signs."""
    maps = []
    for k in range(8):
        perm = list(range(NOP)); sign = [1.0] * NOP
        sw = [2, 1, 0] if k & 4 else [0, 1, 2]                 # component map under the x/z swap
        sg = [(-1.0 if (k & 1) else 1.0), 1.0, (-1.0 if (k & 2) else 1.0)]
        for cs in VECS:
            for i in range(3):
                perm[cs[i]] = cs[sw[i]]
                sign[cs[i]] = 1.0 if cs == HELD else sg[i]
        for i in range(3):
            for j in range(3):
                perm[GRAD(i, j)] = GRAD(sw[i], sw[j]); sign[GRAD(i, j)] = sg[i] * sg[j]
        for (i, j), c in VSYM.items():
            a, b = sorted((sw[i], sw[j]))
            perm[c] = VSYM[(a, b)]; sign[c] = sg[i] * sg[j]
        maps.append((perm, sign))
    return maps


MAPS = channel_maps()


def transform(t, k, kind):
    """t: (B, C, Z, Y, X). kind: 'x' (inputs), 'vec' (3 components), 'mask3' (held-like), 'scalar'."""
    if k & 4:
        t = t.transpose(2, 4)
    if k & 1:
        t = t.flip(4)
    if k & 2:
        t = t.flip(2)
    if kind == "x":
        perm, sign = MAPS[k]
        t = t[:, perm] * torch.tensor(sign, device=t.device, dtype=t.dtype)[None, :, None, None, None]
    elif kind in ("vec", "mask3"):
        sw = [2, 1, 0] if k & 4 else [0, 1, 2]
        t = t[:, sw]
        if kind == "vec":
            sg = torch.tensor([-1.0 if k & 1 else 1.0, 1.0, -1.0 if k & 2 else 1.0], device=t.device, dtype=t.dtype)
            t = t * sg[None, :, None, None, None]
    return t


class LazyRecs:
    """A split's cached records, read from disk when used (not held in memory).
    sizes come from the split's meta.json, so batching needs no reads."""

    def __init__(self, cache, split, no_op=False):
        self.dir = f"{cache}/{split}"
        self.meta = json.load(open(f"{self.dir}/meta.json"))
        self.sizes = [tuple(q["size"]) for q in self.meta]
        self.no_op = no_op

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        r = torch.load(f"{self.dir}/{self.meta[i]['file']}", weights_only=False)
        if self.no_op:
            r["x"][D.NIN:] = 0
        return r

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def load_split(cache, split, no_op=False):
    return LazyRecs(cache, split, no_op)


class Prefetch:
    """Reads the records of upcoming batches in background threads."""

    def __init__(self, recs, batch_list, ahead=3):
        from concurrent.futures import ThreadPoolExecutor
        self.recs, self.bl = recs, batch_list
        self.pool = ThreadPoolExecutor(4)
        self.fut = {}
        self.ahead = ahead

    def _load(self, k):
        return [self.recs[i] for i in self.bl[k]]

    def __iter__(self):
        for k in range(min(self.ahead, len(self.bl))):
            self.fut[k] = self.pool.submit(self._load, k)
        for k in range(len(self.bl)):
            nxt = k + self.ahead
            if nxt < len(self.bl):
                self.fut[nxt] = self.pool.submit(self._load, nxt)
            yield self.bl[k], self.fut.pop(k).result()
        self.pool.shutdown()


def norm_stats(recs):
    sums = torch.zeros(NOP, dtype=torch.float64); sq = torch.zeros(NOP, dtype=torch.float64); n = 0
    for i in random.Random(0).sample(range(len(recs)), min(400, len(recs))):
        r = recs[i]
        occ = r["m"][0] > 0
        v = torch.nan_to_num(r["x"][:, occ].double(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        sums += v.sum(1); sq += (v * v).sum(1); n += v.shape[1]
    mean = (sums / n).numpy(); ms = (sq / n).numpy()
    std = np.sqrt(np.maximum(ms - mean ** 2, 1e-12))
    shift = np.zeros(NOP); scale = np.ones(NOP)
    for c in SCALARS:
        shift[c] = mean[c]; scale[c] = std[c]
    for cs in VECS:
        if cs in (HELD, NORMAL):
            continue
        r = math.sqrt(max(np.mean([ms[c] for c in cs]), 1e-12))
        for c in cs:
            scale[c] = r
    r = math.sqrt(np.mean([ms[c] for c in range(D.NC, D.NIN)]))
    for c in range(D.NC, D.NIN):
        scale[c] = r
    r = math.sqrt(np.mean([ms[c] for c in VSYM.values()]))
    for c in VSYM.values():
        scale[c] = r
    scale[24] = 16.0
    if scale[31] < 1e-3:
        shift[31], scale[31] = 0.0, 1.0
    return {"shift": shift.tolist(), "scale": scale.tolist()}


def batches(recs, bs, shuffle, rng):
    groups = {}
    for i, sz in enumerate(recs.sizes):
        groups.setdefault(sz, []).append(i)
    out = []
    for idx in groups.values():
        idx = list(idx)
        if shuffle:
            rng.shuffle(idx)
        out += [idx[k:k + bs] for k in range(0, len(idx), bs)]
    if shuffle:
        rng.shuffle(out)
    return out


def to_gpu(rs, norm, aug_k=0):
    """rs: the loaded records of one batch."""
    sh = torch.tensor(norm["shift"], device="cuda", dtype=torch.float32)[None, :, None, None, None]
    sc = torch.tensor(norm["scale"], device="cuda", dtype=torch.float32)[None, :, None, None, None]
    x = torch.stack([r["x"] for r in rs]).cuda(non_blocking=True).float()
    x = torch.nan_to_num(x, nan=0.0, posinf=6e4, neginf=-6e4)   # a few near-empty edge nodes overflow fp16
    xb = x[:, BINARY].clone()
    x = ((x - sh) / sc).clamp(-30, 30)
    x[:, BINARY] = xb
    y = torch.stack([r["y"] for r in rs]).cuda()
    m = torch.stack([r["m"] for r in rs]).cuda()
    fr = torch.stack([r["free"] for r in rs]).cuda().float()
    b = torch.stack([r["b"] for r in rs]).cuda()
    s = torch.tensor([r["s"] for r in rs], device="cuda")
    if aug_k:
        x = transform(x, aug_k, "x"); y = transform(y, aug_k, "vec"); m = transform(m, aug_k, "scalar")
        fr = transform(fr, aug_k, "mask3"); b = transform(b, aug_k, "vec")
    return x.contiguous(), y.contiguous(), m.contiguous(), fr.contiguous(), b.contiguous(), s


def terms(pred, y, b, m, fr, s):
    w = m * fr
    s2 = (s * s)[:, None]
    e2 = ((w * (pred - y) ** 2).flatten(1) * s2).sum(1)
    d2 = ((w * y ** 2).flatten(1) * s2).sum(1)
    b2 = (m * b ** 2).flatten(1).sum(1)
    mt = m.flatten(1).sum(1)
    return e2, d2, b2, mt


def loss_fn(pred, y, b, m, fr, s):
    e2, d2, b2, mt = terms(pred, y, b, m, fr, s)
    return (e2 / (d2 + TOL * TOL * b2 + mt * 1e-8)).mean()


@torch.no_grad()
def evaluate(model, recs, norm):
    model.eval()
    rows = []
    for idx, rs in Prefetch(recs, batches(recs, 4, False, None)):
        x, y, m, fr, b, s = to_gpu(rs, norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x, fr).float()
        e2, d2, b2, _ = terms(p, y, b, m, fr, s)
        for j, i in enumerate(idx):
            e = rs[j]["entry"]
            rows.append({"rel_err": math.sqrt(e2[j] / d2[j]) if d2[j] > 0 else 0.0,
                         "err_tol": math.sqrt(e2[j] / b2[j]) / TOL, "base_tol": math.sqrt(d2[j] / b2[j]) / TOL,
                         "phase": PHASES[e["phase"]] if e["phase"] >= 0 else "none", "category": e["category"],
                         "trivial": bool(d2[j] <= TOL * TOL * b2[j])})
    model.train()

    def agg(rs):
        nt = [r for r in rs if not r["trivial"]]
        return {"n": len(rs), "rel_err_median": float(np.median([r["rel_err"] for r in nt])) if nt else None,
                "rel_err_mean": float(np.mean([r["rel_err"] for r in nt])) if nt else None,
                "err_tol_median": float(np.median([r["err_tol"] for r in rs])),
                "base_tol_median": float(np.median([r["base_tol"] for r in rs])),
                "below_tol_frac": float(np.mean([r["err_tol"] < 1 for r in rs])),
                "base_below_tol_frac": float(np.mean([r["base_tol"] < 1 for r in rs]))}
    out = {"all": agg(rows)}
    for p in PHASES:
        s_ = [r for r in rows if r["phase"] == p]
        if s_:
            out["phase_" + p] = agg(s_)
    for c in sorted({r["category"] for r in rows}):
        out["cat_" + c] = agg([r for r in rows if r["category"] == c])
    return out


def build_model(cfg):
    skip = list(range(D.NIN, NOP)) if cfg.get("skip") else None
    return UNet3D(cin=NOP, base=cfg["base"], levels=cfg["levels"], norm=cfg.get("norm", "group"), skip=skip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/cache_op")
    ap.add_argument("--out", default="runs/op_unet")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-op", action="store_true", help="ablation: zero the operator-product channels")
    ap.add_argument("--norm", default="group", choices=["group", "none"])
    ap.add_argument("--skip", action="store_true", help="linear path from the elastic iterates to the output")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tr = load_split(a.cache, "train", a.no_op); va = load_split(a.cache, "val", a.no_op)
    norm = norm_stats(tr)
    json.dump(norm, open(f"{a.out}/norm.json", "w"))
    model = build_model(vars(a)).cuda()
    cfg = vars(a) | {"params": count_params(model), "train": len(tr), "val": len(va), "inputs": NOP}
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    print(f"loaded {len(tr)} train, {len(va)} val records in {time.time() - t0:.0f} s; model {cfg['params'] / 1e6:.2f} M", flush=True)
    nb = len(batches(tr, a.batch, False, None))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * nb, pct_start=0.05)
    log = open(f"{a.out}/log.jsonl", "w")
    best = float("inf"); t_start = time.time()
    for ep in range(a.epochs):
        te = time.time(); tot = 0.0; n = 0
        for idx, rs in Prefetch(tr, batches(tr, a.batch, True, rng)):
            x, y, m, fr, b, s = to_gpu(rs, norm, rng.randrange(8))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x, fr)
            loss = loss_fn(p.float(), y, b, m, fr, s)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(idx); n += len(idx)
        row = {"epoch": ep, "train_loss": tot / n, "seconds": time.time() - te, "elapsed": time.time() - t_start}
        if ep % 5 == 4 or ep == a.epochs - 1:
            v = evaluate(model, va, norm)
            row["val"] = v
            al = v["all"]
            print(f"epoch {ep}: train {row['train_loss']:.4f} | val rel_err median {al['rel_err_median']:.3f} "
                  f"mean {al['rel_err_mean']:.3f} | err/tol median {al['err_tol_median']:.2f} (from b {al['base_tol_median']:.2f}) "
                  f"| below tol {al['below_tol_frac']:.2f} (from b {al['base_below_tol_frac']:.2f}) | {row['elapsed'] / 60:.1f} min", flush=True)
            ck = {"model": model.state_dict(), "config": cfg, "norm": norm, "epoch": ep, "val": v}
            torch.save(ck, f"{a.out}/last.pt")
            if al["rel_err_mean"] < best:
                best = al["rel_err_mean"]; torch.save(ck, f"{a.out}/best.pt")
        log.write(json.dumps(row) + "\n"); log.flush()
    print(f"done in {(time.time() - t_start) / 60:.1f} min; best val rel_err mean {best:.4f}")


if __name__ == "__main__":
    main()
