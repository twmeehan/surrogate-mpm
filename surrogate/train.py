"""Train the warm-start U-Net on the simulator's dataset.

    .venv/bin/python surrogate/train.py --data data/v1 --out runs/unet_b16 [--epochs 30]

Metrics (per record, on the solve's unknowns, weighted by nodal mass like the
solver's own norm):
  rel_err   |dv_pred - dv| / |dv|: the part of the solve's correction still
            missing. 1.0 is the solver's current starting guess (dv = 0).
  err_tol   |dv_pred - dv| / (tol |b|): the starting error in units of the
            solver's stopping tolerance (tol = 1e-3). The solver must bring
            this below 1.
Writes OUT/config.json, OUT/stats.json, OUT/log.jsonl (one line per epoch),
OUT/best.pt and OUT/last.pt.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from model import UNet3D, count_params  # noqa: E402

TOL = 1e-3
PHASES = ["flight", "impact", "deformation", "contact", "settling"]


def record_terms(pred, y, b, m, free, ts):
    """Per-record sums: |e|^2, |dv|^2, |b|^2, total mass (mass-weighted, free components, physical units)."""
    w = m * free
    e2 = (w * (pred - y) ** 2).flatten(1).sum(1) * ts * ts
    d2 = (w * y ** 2).flatten(1).sum(1) * ts * ts
    b2 = (m * (b ** 2)).flatten(1).sum(1)
    mt = m.flatten(1).sum(1)
    return e2, d2, b2, mt


def loss_fn(pred, y, b, m, free, ts):
    """Error relative to the record's own correction, floored at the solver's tolerance
    and at 1% of a typical correction (snow at rest has dv and b near 0)."""
    e2, d2, b2, mt = record_terms(pred, y, b, m, free, ts)
    floor = mt * (0.01 * ts) ** 2
    return (e2 / (d2 + TOL * TOL * b2 + floor)).mean()


@torch.no_grad()
def evaluate(model, loader, entries, ts, dev, max_batches=None):
    model.eval()
    rows = []
    for k, bt in enumerate(loader):
        if max_batches and k >= max_batches:
            break
        x, y, m, free, b = (bt[n].to(dev, non_blocking=True) for n in ("x", "y", "m", "free", "b"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x, free.float())
        pred = pred.float()
        e2, d2, b2, _ = record_terms(pred, y, b, m, free.float(), ts)
        for j, i in enumerate(bt["idx"]):
            e = entries[i]
            rows.append({"rel_err": math.sqrt(e2[j] / max(d2[j], 1e-30)) if d2[j] > 0 else 0.0,
                         "err_tol": math.sqrt(e2[j] / max(b2[j], 1e-30)) / TOL,
                         "base_tol": math.sqrt(d2[j] / max(b2[j], 1e-30)) / TOL,
                         "phase": PHASES[e["phase"]] if e["phase"] >= 0 else "none",
                         "category": e["category"], "trivial": bool(d2[j] <= (TOL * TOL) * b2[j])})
    model.train()
    return summarise(rows), rows


def summarise(rows):
    def agg(rs):
        nt = [r for r in rs if not r["trivial"]]
        if not rs:
            return {}
        return {"n": len(rs),
                "rel_err_median": float(np.median([r["rel_err"] for r in nt])) if nt else None,
                "rel_err_mean": float(np.mean([r["rel_err"] for r in nt])) if nt else None,
                "err_tol_median": float(np.median([r["err_tol"] for r in rs])),
                "base_tol_median": float(np.median([r["base_tol"] for r in rs])),
                "below_tol_frac": float(np.mean([r["err_tol"] < 1 for r in rs])),
                "base_below_tol_frac": float(np.mean([r["base_tol"] < 1 for r in rs])),
                # solver iterations to tolerance scale roughly with log(start error / tol);
                # ratio of logs (start from prediction vs from b), where b is above tol
                "log_err_ratio_median": float(np.median([math.log(max(r["err_tol"], 1.0)) / math.log(r["base_tol"])
                                                         for r in rs if r["base_tol"] > 1.0])) if any(r["base_tol"] > 1.0 for r in rs) else None}
    out = {"all": agg(rows)}
    for p in PHASES:
        s = [r for r in rows if r["phase"] == p]
        if s:
            out["phase_" + p] = agg(s)
    for c in sorted({r["category"] for r in rows}):
        out["cat_" + c] = agg([r for r in rows if r["category"] == c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--out", default="runs/unet_b16")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-train", type=int, default=0, help="limit training records (smoke test)")
    ap.add_argument("--max-epoch-batches", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"

    tr = D.load_split(a.data, "train")
    va = D.load_split(a.data, "val")
    if a.max_train:
        tr = tr[:a.max_train]
    sp = f"{a.out}/stats.json"
    if os.path.exists(sp):
        stats = json.load(open(sp))
    else:
        t0 = time.time()
        stats = D.compute_stats(tr)
        json.dump(stats, open(sp, "w"), indent=1)
        print(f"normalisation from {stats['records']} records in {time.time() - t0:.0f} s; target scale {stats['target_scale']:.4g} m/s", flush=True)
    ts = stats["target_scale"]

    model = UNet3D(cin=D.NIN, base=a.base, levels=a.levels).to(dev).to(memory_format=torch.channels_last_3d)
    cfg = vars(a) | {"params": count_params(model), "train_records": len(tr), "val_records": len(va),
                     "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    print(f"model {cfg['params'] / 1e6:.2f} M parameters; {len(tr)} train, {len(va)} validation records", flush=True)

    trs = D.Records(tr, stats, augment=True)
    vas = D.Records(va, stats)
    tl = torch.utils.data.DataLoader(trs, batch_sampler=D.SizeBatches(tr, a.batch, augment=True, seed=a.seed),
                                     num_workers=a.workers, collate_fn=D.collate, pin_memory=True,
                                     persistent_workers=True, prefetch_factor=4)
    vl = torch.utils.data.DataLoader(vas, batch_sampler=D.SizeBatches(va, a.batch, shuffle=False),
                                     num_workers=a.workers, collate_fn=D.collate, pin_memory=True,
                                     persistent_workers=True)
    nb = len(tl.batch_sampler) if not a.max_epoch_batches else min(a.max_epoch_batches, len(tl.batch_sampler))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * nb, pct_start=0.05)

    # metrics of the solver's own start (dv = 0) on the validation set, for reference
    best = float("inf")
    log = open(f"{a.out}/log.jsonl", "a")
    t_start = time.time()
    for ep in range(a.epochs):
        t0 = time.time(); tot = 0.0; n = 0; vox = 0
        for k, bt in enumerate(tl):
            if k >= nb:
                break
            x, y, m, free, b = (bt[nm].to(dev, non_blocking=True) for nm in ("x", "y", "m", "free", "b"))
            x = x.contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, free.float())
            loss = loss_fn(pred.float(), y, b, m, free.float(), ts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * x.shape[0]; n += x.shape[0]; vox += x[0, 0].numel() * x.shape[0]
            if k % 200 == 0:
                print(f"  epoch {ep} batch {k}/{nb} loss {loss.item():.4f} grad {gn.item():.3f} "
                      f"{n / (time.time() - t0):.1f} records/s", flush=True)
        t_train = time.time() - t0
        summ, _ = evaluate(model, vl, va, ts, dev)
        row = {"epoch": ep, "train_loss": tot / max(n, 1), "lr": sched.get_last_lr()[0], "train_seconds": t_train,
               "records_per_s": n / t_train, "voxels_per_s": vox / t_train, "elapsed": time.time() - t_start,
               "val": summ}
        log.write(json.dumps(row) + "\n"); log.flush()
        a_ = summ["all"]
        print(f"epoch {ep}: train loss {row['train_loss']:.4f} | val rel_err median {a_['rel_err_median']:.3f} "
              f"mean {a_['rel_err_mean']:.3f} | err/tol median {a_['err_tol_median']:.2f} (from b {a_['base_tol_median']:.2f}) "
              f"| below tol {a_['below_tol_frac']:.2f} (from b {a_['base_below_tol_frac']:.2f}) | {t_train:.0f} s", flush=True)
        ck = {"model": model.state_dict(), "config": cfg, "stats": stats, "epoch": ep, "val": summ}
        torch.save(ck, f"{a.out}/last.pt")
        if a_["rel_err_mean"] < best:
            best = a_["rel_err_mean"]
            torch.save(ck, f"{a.out}/best.pt")
    print(f"done in {(time.time() - t_start) / 60:.1f} min; best validation rel_err mean {best:.4f}")


if __name__ == "__main__":
    main()
