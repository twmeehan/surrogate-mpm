"""Summary of a dataset made by tools/gen_dataset.py, with cost estimates.

    .venv/bin/python tools/dataset_stats.py OUT

Writes OUT/dataset_stats.json and prints the same numbers.
"""
import json
import os
import sys

import numpy as np

PHASES = ["flight", "impact", "deformation", "contact", "settling"]


def main(out):
    man = json.load(open(f"{out}/manifest.json"))
    recs, stats, runs, trajs = [], [], [], []
    for t in man["trajectories"]:
        d = f"{out}/traj_{t['id']:04d}"
        if not os.path.exists(f"{d}/stats.json"):
            continue
        st = json.load(open(f"{d}/stats.json"))
        rn = json.load(open(f"{d}/run.json")) if os.path.exists(f"{d}/run.json") else {}
        idx = [json.loads(x) for x in open(f"{d}/index.jsonl") if x.strip()]
        for e in idx:
            e["category"] = t["category"]
        recs += idx; stats.append(st); runs.append(rn); trajs.append(t)
    if not stats:
        print("no finished trajectories"); return
    size = np.array([r["size"] for r in recs], float)
    vol = size.prod(axis=1)
    act = np.array([r["active_in_crop"] for r in recs], float)
    rel_field = np.array([r["rel_res_field"] for r in recs])
    tol = 1e-3
    conv = np.array([r["converged_field"] for r in recs], bool)
    bytes_traj = np.array([s["bytes_samples"] + s["bytes_operator"] for s in stats], float)
    bytes_samples = np.array([s["bytes_samples"] for s in stats], float)
    wall = np.array([s["wall_seconds"] for s in stats])
    hook = np.array([s["hook_seconds"] for s in stats])
    hist = {}
    for s in stats:
        for k, v in s["iteration_histogram"].items():
            hist[int(k)] = hist.get(int(k), 0) + v
    its = np.repeat(np.array(list(hist.keys())), np.array(list(hist.values())))
    span = (max(r.get("end", 0) for r in runs) - min(r.get("start", 1e18) for r in runs)) if runs and "start" in runs[0] else float("nan")
    jobs = runs[0].get("jobs", 1) if runs else 1
    res = {
        "trajectories": len(stats),
        "by_category": {c: sum(1 for t in trajs if t["category"] == c) for c in sorted({t["category"] for t in trajs})},
        "by_split": {s: sum(1 for t in trajs if t["split"] == s) for s in ("train", "val", "test")},
        "samples": int(sum(s["samples"] for s in stats)),
        "records": len(recs),
        "simulated_seconds": float(sum(t["duration"] for t in trajs)),
        "crop": {ax: {"mean": float(size[:, i].mean()), "median": float(np.median(size[:, i])), "max": int(size[:, i].max())}
                 for i, ax in enumerate("xyz")},
        "crop_voxels": {"mean": float(vol.mean()), "median": float(np.median(vol)), "max": int(vol.max())},
        "active_nodes": {"mean": float(act.mean()), "median": float(np.median(act)), "max": int(act.max())},
        "empty_fraction": {"mean": float((1 - act / vol).mean()), "min": float((1 - act / vol).min())},
        "bytes_per_record": float(bytes_samples.sum() / len(recs)),
        "bytes_per_trajectory": {"mean": float(bytes_traj.mean()), "max": float(bytes_traj.max()),
                                 "samples_only_mean": float(bytes_samples.mean())},
        "bytes_total": float(bytes_traj.sum()),
        "collection_overhead": {"mean": float((hook / wall).mean()), "max": float((hook / wall).max())},
        "sim_wall_seconds": {"mean": float(wall.mean()), "max": float(wall.max()), "sum": float(wall.sum())},
        "generation_span_seconds": float(span), "jobs": jobs,
        "solver_iterations": {"mean": float(its.mean()), "p10": float(np.percentile(its, 10)),
                              "median": float(np.median(its)), "p90": float(np.percentile(its, 90)),
                              "p99": float(np.percentile(its, 99)), "max": int(its.max()),
                              "zero_iteration_fraction": float((its == 0).mean())},
        "unconverged_steps": int(sum(s["unconverged_steps"] for s in stats)),
        "hit_max_steps": int(sum(s["hit_max_steps"] for s in stats)),
        "steps": int(sum(s["steps"] for s in stats)),
        "unconverged_records": int((~conv).sum()),
        "unconverged_record_residual_over_tol": {
            "median": float(np.median(rel_field[~conv]) / tol) if (~conv).any() else 0.0,
            "max": float(rel_field[~conv].max() / tol) if (~conv).any() else 0.0},
        "phase_samples": {p: int(sum(1 for r in recs if r["phase"] == i)) for i, p in enumerate(PHASES)},
        "phase_steps": {p: int(sum(s["phase_steps"][p] for s in stats)) for p in PHASES},
        "records_touching_solid": int(sum(1 for r in recs if r["solid_frac"] > 0)),
        "records_with_body_contact": int(sum(1 for r in recs if r["contact_frac"] > 0)),
        "records_with_loose_snow": int(sum(1 for r in recs if r["loose_frac"] > 0)),
        "records_trivial_target": int(sum(1 for r in recs if r["corr"] == 0)),
    }
    per = len(stats)
    res["estimates"] = {str(n): {"storage_GB": float(bytes_traj.mean() * n / 1e9),
                                 "samples_only_GB": float(bytes_samples.mean() * n / 1e9),
                                 "records": int(len(recs) / per * n),
                                 "hours_at_same_jobs": float(span / per * n / 3600) if span == span else None}
                        for n in (100, 200, 300)}
    json.dump(res, open(f"{out}/dataset_stats.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
