"""Precomputed training inputs with operator products, for records that have
operator state (every 10th sample of the dataset).

    .venv/bin/python surrogate/build_cache.py --data data/v1 --out runs/cache_op

Per record, the network input gets, besides the 45 channels of data.features:
  x1 - b and x2 - b, the first two conjugate-residual iterates of the solve
  with the ELASTIC operator (the saved particle stiffness and deformation, no
  yield projection): something the solver can compute before knowing which
  particles yield, at the cost of one iteration each. (The raw products A b,
  A A b are too heavy-tailed at the 8x step: up to 6e4 times b.)
The correction is linear in b for a fixed operator, so every velocity-like
channel and the target are divided by the record's own scale s (mass-weighted
rms of b relative to its mean). Files: OUT/SPLIT/NNNNN.pt
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import data as D  # noqa: E402
import mpmds  # noqa: E402
from operator_torch import CropOperator  # noqa: E402

VEL = [1, 2, 3, 28, 29, 30, 32, 33, 34] + list(range(D.NC, D.NIN))
NOP = D.NIN + 6   # 51 channels: 45 features, x1 - b, x2 - b


def load(e):
    inp, tgt, m, b = D.raw(e)
    return e, inp, tgt, m, b, D.features(inp, m, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--out", default="runs/cache_op")
    a = ap.parse_args()
    for split in ("train", "val", "test"):
        ents = [e for e in D.load_split(a.data, split) if e.get("op")]
        os.makedirs(f"{a.out}/{split}", exist_ok=True)
        ops = {}
        meta = []
        with ProcessPoolExecutor(10) as pool:
            for k, (e, inp, tgt, m, b, f) in enumerate(pool.map(load, ents, chunksize=2)):
                d = e["dir"]
                if d not in ops:
                    ops = {d: {(h["step"], h["field"]): (h, arr) for h, arr in mpmds.read_operators(d)}}
                h, arr = ops[d][(e["step"], e["field"])]
                el = arr.copy()
                for ax in range(3):
                    el[:, 16 + 7 * ax] = 0.0            # no yield projection: the elastic operator
                rec = {"header": {"dx": D.DX, "origin": e["origin"], "size": e["size"],
                                  "grid": [128, 128, 128]}, "recon": np.concatenate([b, m]), "input": inp}
                C = CropOperator(rec, el, h["scale"])
                bt = torch.as_tensor(b.reshape(3, -1).T, device="cuda", dtype=torch.float64)
                x1, x2 = C.cr_iterates(bt, 2)
                Ab, AAb = x1 - bt, x2 - bt
                occ = m[0] > 0
                br = f[1:4][:, occ]
                s = float(np.sqrt((m[0][occ] * (br ** 2).sum(0)).sum() / m[0][occ].sum()))
                s = max(s, 1e-4)
                x = f.copy()
                x[VEL] /= s
                ext = np.concatenate([Ab.T.reshape(3, *m.shape[1:]).cpu().numpy(),
                                      AAb.T.reshape(3, *m.shape[1:]).cpu().numpy()]) / s
                x = np.concatenate([x, ext.astype(np.float32)])
                held = inp[7:10] > 0.5
                free = (m > 0) & ~held
                torch.save({"x": torch.from_numpy(x).half(), "y": torch.from_numpy(tgt / s).float(),
                            "m": torch.from_numpy(m), "free": torch.from_numpy(free), "b": torch.from_numpy(b),
                            "s": s, "entry": {kk: e[kk] for kk in ("traj", "step", "field", "phase", "category",
                                                                    "size", "origin", "iters", "iters_total", "dir",
                                                                    "offset")}},
                           f"{a.out}/{split}/{k:05d}.pt")
                meta.append({"file": f"{k:05d}.pt", "size": e["size"], "s": s})
                if k % 100 == 0:
                    print(f"{split}: {k}/{len(ents)}", flush=True)
        json.dump(meta, open(f"{a.out}/{split}/meta.json", "w"))
        print(f"{split}: {len(meta)} records cached", flush=True)


if __name__ == "__main__":
    main()
