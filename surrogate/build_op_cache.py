"""Caches each record's particle state (operator.bin) next to the input cache,
so solver-in-the-loop training doesn't decompress operator files every step.

    .venv/bin/python surrogate/build_op_cache.py --cache runs/cache_cr --out runs/cache_cr_op
Writes OUT/SPLIT/NNNNN.pt = {"op": (P, floats) float32, "scale": beta dt^2}, same numbering as the cache.
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import mpmds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="runs/cache_cr")
ap.add_argument("--out", default="runs/cache_cr_op")
a = ap.parse_args()
for split in ("train", "val", "test"):
    meta = json.load(open(f"{a.cache}/{split}/meta.json"))
    os.makedirs(f"{a.out}/{split}", exist_ok=True)
    want = {}
    for q in meta:
        e = torch.load(f"{a.cache}/{split}/{q['file']}", weights_only=False)["entry"]
        want.setdefault(e["dir"], {})[(e["step"], e["field"])] = q["file"]
    n = 0
    for d, keys in want.items():
        for h, arr in mpmds.read_operators(d):
            f = keys.get((h["step"], h["field"]))
            if f:
                torch.save({"op": torch.from_numpy(arr.copy()), "scale": h["scale"]}, f"{a.out}/{split}/{f}")
                n += 1
    print(f"{split}: {n}/{len(meta)} operators cached", flush=True)
