"""Solver-in-the-loop training of the warm-start U-Net (Um et al. 2020, CG case).

    .venv/bin/python surrogate/train_sil.py --out runs/sil_k4 --init runs/op_none_skip/best.pt

Per record: the network predicts the correction dv; from x0 = b + dv, k
iterations of the solver's conjugate residuals run with the record's own
operator (final pass's yield projection; surrogate/operator_torch.py, fp32,
differentiable); the loss is the remaining residual relative to k iterations
from b:  log(|r_k(b + dv)| / |r_k(b)|)  (mass-weighted norms), plus a small
supervised term (train_op.loss_fn) weighted by --sup. Gradients flow through
all k iterations into the network.

Augmentation: the network sees a mirrored/swapped input; its prediction is
mapped back to the record's frame before entering the solver (the operator is
not transformed).

Validation (every --eval-every epochs): residual ratio after k iterations, and
iterations to the solver's tolerance (final-pass operator) from b and from the
prediction. Writes OUT/log.jsonl, OUT/best.pt, OUT/last.pt.
"""
import argparse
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
import train_op as T  # noqa: E402
from model import count_params  # noqa: E402
from operator_torch import CropOperator  # noqa: E402

TOL = 1e-3


def untransform_vec(t, k):
    """Inverse of train_op.transform(., k, 'vec')."""
    sw = [2, 1, 0] if k & 4 else [0, 1, 2]
    sg = torch.tensor([-1.0 if k & 1 else 1.0, 1.0, -1.0 if k & 2 else 1.0], device=t.device, dtype=t.dtype)
    t = (t * sg[None, :, None, None, None])[:, sw]
    if k & 2:
        t = t.flip(2)
    if k & 1:
        t = t.flip(4)
    if k & 4:
        t = t.transpose(2, 4)
    return t


def operator_for(op_dir, meta_file, rec, dtype=torch.float32):
    o = torch.load(f"{op_dir}/{meta_file}", weights_only=False)
    e = rec["entry"]
    held = rec["x"][7:10] > 0.5
    return CropOperator.from_tensors(o["op"].cuda(), e["origin"], e["size"], rec["m"][0].cuda(),
                                     held.cuda(), o["scale"], dtype=dtype)


def cr_k(C, b, x0, k):
    """k conjugate-residual iterations from x0 (differentiable). Returns the residual."""
    held = 1.0 - C.free
    x = x0 * C.free + b * held
    r = C.residual(b, x)
    E = lambda u: u + C.apply_A(u)
    p = r; Er = E(r); Ep = Er; rEr = C.dot(r, Er)
    for j in range(k):
        al = rEr / C.dot(Ep, Ep).clamp_min(1e-30)
        r = r - al * Ep
        if j == k - 1:
            break
        Er = E(r); n = C.dot(r, Er); be = n / rEr; rEr = n
        p = r + be * p; Ep = Er + be * Ep
    return r


def flat3(t):
    """(3, Z, Y, X) -> (V, 3)."""
    return t.reshape(3, -1).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/cache_cr")
    ap.add_argument("--opcache", default="runs/cache_cr_op")
    ap.add_argument("--out", default="runs/sil_k4")
    ap.add_argument("--init", default=None, help="checkpoint to start from (train_op.py)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--sup", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tr = T.load_split(a.cache, "train"); va = T.load_split(a.cache, "val")
    if a.init:
        ck = torch.load(a.init, map_location="cuda", weights_only=False)
        cfg0 = ck["config"]; norm = ck["norm"]
        model = T.build_model(cfg0).cuda(); model.load_state_dict(ck["model"])
    else:
        cfg0 = {"base": a.base, "levels": a.levels, "norm": "none", "skip": True}
        norm = T.norm_stats(tr)
        model = T.build_model(cfg0).cuda()
    cfg = vars(a) | {"model": cfg0, "params": count_params(model)}
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    json.dump(norm, open(f"{a.out}/norm.json", "w"))
    idx_tr = list(range(len(tr)))[: a.max_train or None]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(idx_tr) / a.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=max(0.05, 3.0 / steps))
    base_cache = {}
    log = open(f"{a.out}/log.jsonl", "w")
    best = float("inf"); t0 = time.time()
    print(f"{len(idx_tr)} train, {len(va)} val records; k={a.k}; model {cfg['params'] / 1e6:.2f} M"
          f"{' from ' + a.init if a.init else ''}", flush=True)

    def predict(rec, k_aug):
        x, y, m, fr, b, s = T.to_gpu([rec], norm, k_aug)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x, fr).float()
        sup = T.loss_fn(p, y, b, m, fr, s)
        if k_aug:
            p = untransform_vec(p, k_aug)
        return p[0] * s[0], sup

    def evaluate():
        model.eval()
        ratios, it_b, it_p, rows = [], [], [], []
        for i in range(len(va)):
            rec = va[i]
            C = operator_for(f"{a.opcache}/val", va.meta[i]["file"], rec)
            b = flat3(rec["b"].cuda())
            with torch.no_grad():
                p, _ = predict(rec, 0)
                dv = flat3(p)
                bb = C.dot(b, b)
                if bb <= 0:
                    continue
                rb = cr_k(C, b, b, a.k); rp = cr_k(C, b, b + dv, a.k)
                nb = C.dot(rb, rb); npd = C.dot(rp, rp)
                ratios.append(float(torch.sqrt(npd / nb.clamp_min(1e-30))))
                kb, _, _ = C.cr_solve(b, b, bb, TOL, 300)
                kp, _, _ = C.cr_solve(b, b + dv, bb, TOL, 300)
            it_b.append(kb); it_p.append(kp)
            e = rec["entry"]
            rows.append({"phase": T.PHASES[e["phase"]] if e["phase"] >= 0 else "none", "category": e["category"],
                         "ratio_k": ratios[-1], "iters_b": kb, "iters_pred": kp})
        model.train()
        out = {"n": len(rows), "resid_ratio_k_median": float(np.median(ratios)), "resid_ratio_k_mean": float(np.mean(ratios)),
               "iters_from_b_mean": float(np.mean(it_b)), "iters_from_pred_mean": float(np.mean(it_p)),
               "iters_from_b_median": float(np.median(it_b)), "iters_from_pred_median": float(np.median(it_p)),
               "pred_worse_frac": float(np.mean([q["iters_pred"] > q["iters_b"] for q in rows]))}
        for key, vals in (("phase", T.PHASES), ("category", sorted({q["category"] for q in rows}))):
            for v in vals:
                s_ = [q for q in rows if q[key] == v]
                if s_:
                    out[f"{key}_{v}"] = {"n": len(s_), "iters_b": float(np.mean([q["iters_b"] for q in s_])),
                                         "iters_pred": float(np.mean([q["iters_pred"] for q in s_]))}
        return out

    v = evaluate()
    print(f"start: val residual ratio after {a.k} its median {v['resid_ratio_k_median']:.3f} | iterations to tol "
          f"from b {v['iters_from_b_mean']:.1f}, from prediction {v['iters_from_pred_mean']:.1f}", flush=True)
    log.write(json.dumps({"epoch": -1, "val": v}) + "\n"); log.flush()
    for ep in range(a.epochs):
        te = time.time(); rng.shuffle(idx_tr); tot = 0.0; tsup = 0.0; n = 0
        opt.zero_grad(set_to_none=True)
        for j, i in enumerate(idx_tr):
            rec = tr[i]
            C = operator_for(f"{a.opcache}/train", tr.meta[i]["file"], rec)
            b = flat3(rec["b"].cuda())
            if i not in base_cache:
                with torch.no_grad():
                    rb = cr_k(C, b, b, a.k)
                    base_cache[i] = float(C.dot(rb, rb))
            p, sup = predict(rec, rng.randrange(8))
            r = cr_k(C, b, b + flat3(p), a.k)
            nr = C.dot(r, r)
            l_sil = 0.5 * torch.log((nr + 1e-30) / (base_cache[i] + 1e-30))
            loss = (l_sil + a.sup * sup) / a.accum
            loss.backward()
            tot += float(l_sil); tsup += float(sup); n += 1
            if (j + 1) % a.accum == 0 or j == len(idx_tr) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        row = {"epoch": ep, "train_log_resid_ratio": tot / n, "train_sup": tsup / n,
               "seconds": time.time() - te, "elapsed": time.time() - t0}
        msg = f"epoch {ep}: train log residual ratio {tot / n:.3f} (ratio {math.exp(tot / n):.3f}), sup {tsup / n:.3f} | {row['seconds']:.0f} s"
        if ep % a.eval_every == a.eval_every - 1 or ep == a.epochs - 1:
            v = evaluate(); row["val"] = v
            msg += (f" | val ratio median {v['resid_ratio_k_median']:.3f} | iterations to tol from b {v['iters_from_b_mean']:.1f}, "
                    f"from prediction {v['iters_from_pred_mean']:.1f} (worse on {v['pred_worse_frac']:.0%})")
            ck = {"model": model.state_dict(), "config": cfg0 | {"sil": vars(a)}, "norm": norm, "epoch": ep, "val": v}
            torch.save(ck, f"{a.out}/last.pt")
            if v["iters_from_pred_mean"] < best:
                best = v["iters_from_pred_mean"]; torch.save(ck, f"{a.out}/best.pt")
        print(msg, flush=True)
        log.write(json.dumps(row) + "\n"); log.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min; best val iterations from prediction {best:.1f}")


if __name__ == "__main__":
    main()
