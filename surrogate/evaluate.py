"""Evaluate a trained warm-start model on held-out trajectories.

    .venv/bin/python surrogate/evaluate.py --ckpt runs/unet_l5_b16/best.pt --split test

1. Prediction error on every record of the split (as in training): rel_err
   (part of the correction still missing; 1.0 = the solver's current start)
   and err_tol (starting error in units of the solver's tolerance).
2. Solver iterations, on records that have operator state: the solver's
   conjugate-residual method (surrogate/operator_torch.py, the final pass's
   operator) run to the solver's tolerance, starting from b (today) and from
   b + predicted correction (warm start).
3. Time per prediction for each crop size.
Writes OUT/eval_SPLIT.json (summary) and OUT/eval_SPLIT_records.jsonl.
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import data as D  # noqa: E402
import mpmds  # noqa: E402
import train as T  # noqa: E402
from model import UNet3D  # noqa: E402
from operator_torch import CropOperator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-op", type=int, default=200, help="records to run the solver on")
    a = ap.parse_args()
    out = os.path.dirname(a.ckpt)
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    cfg, stats = ck["config"], ck["stats"]
    model = UNet3D(cin=D.NIN, base=cfg["base"], levels=cfg["levels"]).cuda().eval()
    model.load_state_dict(ck["model"])
    ts = stats["target_scale"]
    ents = D.load_split(a.data, a.split)
    ds = D.Records(ents, stats)

    # 1. prediction error on every record
    dl = torch.utils.data.DataLoader(ds, batch_sampler=D.SizeBatches(ents, 4, shuffle=False), num_workers=10,
                                     collate_fn=D.collate)
    summ, rows = T.evaluate(model, dl, ents, ts, "cuda")
    print(f"{a.split}: {len(rows)} records, rel_err median {summ['all']['rel_err_median']:.3f}", flush=True)

    # 2. solver iterations from b and from the prediction, on records with operator state
    ops_by_dir = {}
    recs = []
    n_op = 0
    for i, e in enumerate(ents):
        if not e.get("op") or n_op >= a.max_op:
            continue
        d = e["dir"]
        if d not in ops_by_dir:
            ops_by_dir[d] = {(h["step"], h["field"]): (h, arr) for h, arr in mpmds.read_operators(d)}
        key = (e["step"], e["field"])
        if key not in ops_by_dir[d]:
            continue
        h, arr = ops_by_dir[d][key]
        r = mpmds.read_record(d, e)
        it = ds[i]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(it["x"][None].cuda(), it["free"][None].cuda().float()).float()[0] * ts
        C = CropOperator(r, arr, h["scale"])
        b = torch.as_tensor(r["recon"][0:3].reshape(3, -1).T, device="cuda", dtype=torch.float64)
        dv = torch.as_tensor(r["target"].reshape(3, -1).T.astype(np.float64), device="cuda")
        dvp = pred.reshape(3, -1).T.double()
        it_b, hb = C.cr(b, b)
        it_p, hp = C.cr(b, b + dvp)
        it_true, _ = C.cr(b, b + dv)
        row = {"traj": e["traj"], "step": e["step"], "field": e["field"], "category": e["category"],
               "phase": T.PHASES[e["phase"]] if e["phase"] >= 0 else "none", "size": e["size"],
               "solver_iters_passes": e["iters"], "solver_iters_total": e["iters_total"],
               "iters_from_b": it_b, "iters_from_pred": it_p, "iters_from_truth": it_true,
               "res0_from_b": hb[0], "res0_from_pred": hp[0]}
        recs.append(row)
        n_op += 1
        if n_op % 20 == 0:
            print(f"  {n_op} solver runs; mean iterations from b {np.mean([q['iters_from_b'] for q in recs]):.1f}, "
                  f"from prediction {np.mean([q['iters_from_pred'] for q in recs]):.1f}", flush=True)

    # 3. inference time per crop size (batch 1, bf16)
    timing = {}
    for size in [(64, 32, 64), (64, 48, 64), (96, 48, 96), (128, 64, 128)]:
        X, Y, Z = size
        x = torch.randn(1, D.NIN, Z, Y, X, device="cuda")
        f = torch.ones(1, 3, Z, Y, X, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                model(x, f)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10):
                model(x, f)
            torch.cuda.synchronize()
        timing["x".join(map(str, size))] = (time.time() - t0) / 10 * 1000

    def m(key, rs):
        return float(np.mean([q[key] for q in rs])) if rs else None

    iters = {"records": len(recs),
             "mean_from_b": m("iters_from_b", recs), "mean_from_pred": m("iters_from_pred", recs),
             "median_from_b": float(np.median([q["iters_from_b"] for q in recs])) if recs else None,
             "median_from_pred": float(np.median([q["iters_from_pred"] for q in recs])) if recs else None,
             "mean_solver_total": m("solver_iters_total", recs),
             "by_phase": {p: {"n": len(s), "from_b": m("iters_from_b", s), "from_pred": m("iters_from_pred", s)}
                          for p in T.PHASES for s in [[q for q in recs if q["phase"] == p]] if s},
             "by_category": {c: {"n": len(s), "from_b": m("iters_from_b", s), "from_pred": m("iters_from_pred", s)}
                             for c in sorted({q["category"] for q in recs}) for s in [[q for q in recs if q["category"] == c]]}}
    res = {"checkpoint": a.ckpt, "epoch": ck["epoch"], "split": a.split, "prediction": summ, "solver_iterations": iters,
           "inference_ms_bf16_batch1": timing}
    json.dump(res, open(f"{out}/eval_{a.split}.json", "w"), indent=1)
    with open(f"{out}/eval_{a.split}_records.jsonl", "w") as f:
        for q in recs:
            f.write(json.dumps(q) + "\n")
    print(json.dumps({"prediction_all": summ["all"], "solver_iterations": {k: v for k, v in iters.items()
                                                                            if k not in ("by_phase", "by_category")},
                      "inference_ms": timing}, indent=1))


if __name__ == "__main__":
    main()
