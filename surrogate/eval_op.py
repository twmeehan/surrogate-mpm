"""Evaluate an operator-input warm-start model (train_op.py) on held-out records.

    .venv/bin/python surrogate/eval_op.py --ckpt runs/op_unet/best.pt --split test

For every record of the split (all have operator state), runs the solver's
conjugate residuals (final pass's operator, surrogate/operator_torch.py) to the
solver's tolerance from three starting points:
  b                      the solver's start today
  x2 (elastic)           two elastic iterations, the network's operator input
  b + prediction         the network's warm start
and reports iterations, plus prediction error and inference time.
Cost of the warm start = 2 elastic iterations + one network evaluation.
Writes OUT/evalop_SPLIT.json and OUT/evalop_SPLIT_records.jsonl.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import data as D  # noqa: E402
import mpmds  # noqa: E402
import train_op as T  # noqa: E402
from model import UNet3D  # noqa: E402
from operator_torch import CropOperator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", default="runs/cache_cr")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    out = os.path.dirname(a.ckpt)
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    cfg, norm = ck["config"], ck["norm"]
    model = T.build_model(cfg).cuda().eval()
    model.load_state_dict(ck["model"])
    recs = T.load_split(a.cache, a.split, bool(cfg.get("no_op")))
    pred_summary = T.evaluate(model, recs, norm)

    rows = []
    ops = {}
    for i, r in enumerate(recs):
        e = r["entry"]
        d = e["dir"]
        if d not in ops:
            ops = {d: {(h["step"], h["field"]): (h, arr) for h, arr in mpmds.read_operators(d)}}
        h, arr = ops[d][(e["step"], e["field"])]
        rec = mpmds.read_record(d, {"offset": e["offset"]})
        x, y, m, fr, b, s = T.to_gpu([r], norm)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x, fr).float()[0] * s[0]
        C = CropOperator(rec, arr, h["scale"])
        bt = torch.as_tensor(rec["recon"][0:3].reshape(3, -1).T, device="cuda", dtype=torch.float64)
        dvp = p.reshape(3, -1).T.double()
        x2 = (r["x"][D.NIN + 3:D.NIN + 6].double().cuda() * r["s"]).reshape(3, -1).T
        x2 = torch.nan_to_num(x2)
        it_b, hb = C.cr(bt, bt)
        it_x2, hx = C.cr(bt, bt + x2)
        it_p, hp = C.cr(bt, bt + dvp)
        rows.append({"traj": e["traj"], "step": e["step"], "phase": T.PHASES[e["phase"]] if e["phase"] >= 0 else "none",
                     "category": e["category"], "size": e["size"], "solver_iters_passes": e["iters"],
                     "iters_from_b": it_b, "iters_from_x2": it_x2, "iters_from_pred": it_p,
                     "res0_b": hb[0], "res0_x2": hx[0], "res0_pred": hp[0]})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(recs)}: mean iterations from b {np.mean([q['iters_from_b'] for q in rows]):.1f}, "
                  f"from x2 {np.mean([q['iters_from_x2'] for q in rows]):.1f}, "
                  f"from prediction {np.mean([q['iters_from_pred'] for q in rows]):.1f}", flush=True)

    timing = {}
    for size in [(64, 32, 64), (64, 48, 64), (96, 48, 96), (128, 64, 128)]:
        X, Y, Z = size
        xx = torch.randn(1, T.NOP, Z, Y, X, device="cuda"); ff = torch.ones(1, 3, Z, Y, X, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                model(xx, ff)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10):
                model(xx, ff)
            torch.cuda.synchronize()
        timing["x".join(map(str, size))] = (time.time() - t0) / 10 * 1000

    def agg(rs):
        if not rs:
            return None
        g = lambda k: [q[k] for q in rs]
        return {"n": len(rs),
                "mean_from_b": float(np.mean(g("iters_from_b"))), "mean_from_x2": float(np.mean(g("iters_from_x2"))),
                "mean_from_pred": float(np.mean(g("iters_from_pred"))),
                "median_from_b": float(np.median(g("iters_from_b"))), "median_from_x2": float(np.median(g("iters_from_x2"))),
                "median_from_pred": float(np.median(g("iters_from_pred"))),
                "pred_worse_than_b_frac": float(np.mean([q["iters_from_pred"] > q["iters_from_b"] for q in rs])),
                "res0_median_b": float(np.median(g("res0_b"))), "res0_median_pred": float(np.median(g("res0_pred")))}
    it = {"all": agg(rows)}
    for p in T.PHASES:
        v = agg([q for q in rows if q["phase"] == p])
        if v:
            it["phase_" + p] = v
    for c in sorted({q["category"] for q in rows}):
        it["cat_" + c] = agg([q for q in rows if q["category"] == c])
    res = {"checkpoint": a.ckpt, "epoch": ck["epoch"], "split": a.split, "no_op": bool(cfg.get("no_op")),
           "prediction": pred_summary, "solver_iterations_final_pass": it, "inference_ms_bf16_batch1": timing,
           "note": "warm-start cost = 2 elastic iterations + network; iterations are the final pass's"}
    json.dump(res, open(f"{out}/evalop_{a.split}.json", "w"), indent=1)
    with open(f"{out}/evalop_{a.split}_records.jsonl", "w") as f:
        for q in rows:
            f.write(json.dumps(q) + "\n")
    print(json.dumps({"iterations": it["all"], "prediction": pred_summary["all"], "inference_ms": timing}, indent=1))


if __name__ == "__main__":
    main()
