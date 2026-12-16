"""Whole-solve iteration counts with and without a learned warm start.

    .venv/bin/python surrogate/eval_passes.py --data data/v1_eval --ckpt runs/op_none_skip/best.pt

Needs records with version-2 particle state at every sample (data/v1_eval).
For each record, replays the solver's full implicit solve (elastic pass, then
two yield-aware passes, 30 iterations at most per pass, tolerance 1e-3) on the
GPU (surrogate/operator_torch.py) from:
  b         the solver today (checked against the solver's own logged counts)
  x2        the two elastic iterations the network gets as input (cost: 2)
  net       b + the network's correction, with the elastic pass
  net_skip  b + the network's correction, classified from it directly: two
            yield-aware passes, no elastic pass
  truth     b + the true correction (the best any warm start could do)
The x2 and network starts are charged the 2 elastic iterations that make the
network's input; network time is reported separately.
Writes OUT/passes_<split>.json and OUT/passes_<split>_records.jsonl, next to the checkpoint.
"""
import argparse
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
from build_cache import VEL  # noqa: E402
from operator_torch import CropOperator  # noqa: E402

DEFAULTS = {"dt": 4e-4, "imp_tension": 0.0}


def sim_params(traj_dir):
    p = dict(DEFAULTS)
    path = f"{traj_dir}/params.txt"
    if not os.path.exists(path):      # reruns (data/v1_eval) keep the original run's settings
        path = os.path.join("data/v1", os.path.basename(os.path.normpath(traj_dir)), "params.txt")
    for kv in open(path).read().split():
        k, _, v = kv.partition("=")
        if k in ("crit_compress", "hardening", "min_hardening", "max_hardening", "imp_tension", "dt"):
            p[k] = float(v)
    return p


def net_input(inp, m, b, C_el):
    """The cached network input (build_cache.py), computed on the fly."""
    f = D.features(inp, m, b)
    bt = torch.as_tensor(b.reshape(3, -1).T, device="cuda", dtype=torch.float64)
    x1, x2 = C_el.cr_iterates(bt, 2)
    occ = m[0] > 0
    br = f[1:4][:, occ]
    s = max(float(np.sqrt((m[0][occ] * (br ** 2).sum(0)).sum() / m[0][occ].sum())), 1e-4)
    x = f.copy()
    x[VEL] /= s
    ext = np.concatenate([(x1 - bt).T.reshape(3, *m.shape[1:]).cpu().numpy(),
                          (x2 - bt).T.reshape(3, *m.shape[1:]).cpu().numpy()]) / s
    x = np.concatenate([x, ext.astype(np.float32)])
    return torch.from_numpy(x).half(), s, x2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1_eval")
    ap.add_argument("--ckpt", default=None, help="omit to check the replay against the solver only")
    ap.add_argument("--max", type=int, default=100000)
    ap.add_argument("--every", type=int, default=1, help="use every n-th record")
    a = ap.parse_args()
    model = norm = None
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
        model = T.build_model(ck["config"]).cuda().eval()
        model.load_state_dict(ck["model"])
        norm = ck["norm"]
    out = os.path.dirname(a.ckpt) if a.ckpt else a.data
    split = os.path.basename(os.path.normpath(a.data))
    rows = []
    t_net = []
    dirs = sorted(d for d in (os.path.join(a.data, x) for x in os.listdir(a.data)) if os.path.isdir(d))
    for d in dirs:
        sp = sim_params(d)
        ops = {(h["step"], h["field"]): (h, arr) for h, arr in mpmds.read_operators(d)}
        manifest_cat = None
        for ie, e in enumerate(mpmds.read_index(d)):
            if ie % a.every or len(rows) >= a.max:
                continue
            key = (e["step"], e["field"])
            if key not in ops:
                continue
            h, arr = ops[key]
            r = mpmds.read_record(d, e)
            inp, m, b = r["input"], r["recon"][3:4], r["recon"][0:3]
            bt = torch.as_tensor(b.reshape(3, -1).T, device="cuda", dtype=torch.float64)
            dv = torch.as_tensor(r["target"].reshape(3, -1).T.astype(np.float64), device="cuda")
            C = CropOperator(r, arr, h["scale"])
            row = {"traj": e["traj"], "step": e["step"], "phase": e.get("phase_name", e.get("phase")),
                   "size": e["size"], "solver_passes": e["iters"], "solver_total": e["iters_total"]}
            its, _, ok = C.solve_passes(bt, bt, sp)
            row["b"] = its; row["b_ok"] = ok
            its, _, ok = C.solve_passes(bt, bt + dv, sp)
            row["truth"] = its
            if model is not None:
                el = arr.copy()
                for ax in range(3):
                    el[:, 16 + 7 * ax] = 0.0
                C_el = CropOperator(r, el, h["scale"])
                x, s, x2 = net_input(inp, m, b, C_el)
                held = inp[7:10] > 0.5
                free = torch.from_numpy((m > 0) & ~held)
                rec = {"x": x, "y": torch.zeros(3, *m.shape[1:]), "m": torch.from_numpy(m), "free": free,
                       "b": torch.from_numpy(b), "s": s}
                xx, _, _, fr, _, _ = T.to_gpu([rec], norm)
                torch.cuda.synchronize(); t0 = time.time()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(xx, fr).float()[0] * s
                torch.cuda.synchronize(); t_net.append((time.time() - t0) * 1000)
                dvp = p.reshape(3, -1).T.double()
                row["x2"], _, _ = C.solve_passes(bt, x2, sp)
                row["net"], _, ok = C.solve_passes(bt, bt + dvp, sp); row["net_ok"] = ok
                row["net_skip"], _, ok = C.solve_passes(bt, bt + dvp, sp, passes=2, skip_elastic=True)
                row["net_skip_ok"] = ok
                row["truth_skip"], _, _ = C.solve_passes(bt, bt + dv, sp, passes=2, skip_elastic=True)
            rows.append(row)
            if len(rows) % 25 == 0:
                msg = f"  {len(rows)} records: solver {np.mean([q['solver_total'] for q in rows]):.1f}, replay from b {np.mean([sum(q['b']) for q in rows]):.1f}"
                if model is not None:
                    msg += (f", from x2 {np.mean([sum(q['x2']) for q in rows]) + 2:.1f}, net {np.mean([sum(q['net']) for q in rows]) + 2:.1f}, "
                            f"net skip {np.mean([sum(q['net_skip']) for q in rows]) + 2:.1f}, truth skip {np.mean([sum(q['truth_skip']) for q in rows]):.1f}")
                print(msg, flush=True)

    def tot(k, extra=0):
        return float(np.mean([sum(q[k]) for q in rows])) + extra if rows and k in rows[0] else None
    match = [q["solver_passes"][:3] == q["b"] for q in rows]
    res = {"records": len(rows), "data": a.data, "checkpoint": a.ckpt,
           "replay_exact_pass_match_frac": float(np.mean(match)),
           "replay_total_abs_diff_mean": float(np.mean([abs(sum(q["b"]) - q["solver_total"]) for q in rows])),
           "mean_total_iterations": {"solver_logged": float(np.mean([q["solver_total"] for q in rows])),
                                     "from_b": tot("b"), "from_true_correction": tot("truth"),
                                     "from_true_correction_skip_elastic": tot("truth_skip"),
                                     "from_x2 (+2)": tot("x2", 2), "from_net (+2)": tot("net", 2),
                                     "from_net_skip_elastic (+2)": tot("net_skip", 2)},
           "net_ms_mean": float(np.mean(t_net)) if t_net else None}
    by = {}
    for q in rows:
        by.setdefault(q["phase"], []).append(q)
    res["by_phase"] = {str(k): {"n": len(v), "from_b": float(np.mean([sum(q["b"]) for q in v])),
                                **({"from_net_skip (+2)": float(np.mean([sum(q["net_skip"]) for q in v])) + 2,
                                    "from_truth_skip": float(np.mean([sum(q["truth_skip"]) for q in v]))} if model else {})}
                       for k, v in by.items()}
    tag = "replay" if model is None else "passes"
    json.dump(res, open(f"{out}/{tag}_{split}.json", "w"), indent=1)
    with open(f"{out}/{tag}_{split}_records.jsonl", "w") as f:
        for q in rows:
            f.write(json.dumps(q) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
