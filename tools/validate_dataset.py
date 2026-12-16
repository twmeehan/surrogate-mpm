"""Validates trajectories written by the simulator's dataset writer.

    .venv/bin/python tools/validate_dataset.py TRAJ_DIR [TRAJ_DIR ...]

Per record it checks:
  crop     sizes are multiples of 16 and the crop lies inside the grid
  active   every node with mass of the field is inside the crop
  mapping  (records with the verification block, ds_verify=1) every node with
           mass, read straight from the full grid by its global index, lands
           on the crop voxel the crop origin says, with the same mass, b and
           solution; and the crop holds no other nodes with mass
  align    input, target and reconstruction data have mass on the same voxels
           and the target is zero where there is no mass
  recon    b + target reproduces the solver's solution (verification block)
  fp16     error of the fp16 inputs and of an fp16 target, against the
           solver's own tolerance
  operator (records with operator state) the operator rebuilt from the saved
           particles gives the same residual as the solver reported
  fields   with several bodies: the other-field channels match the other
           records of the same step
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpmds  # noqa: E402


def check_traj(d, max_operator=6):
    idx = mpmds.read_index(d)
    fails = []
    worst = {"b_fp16_rel": 0.0, "target_fp16_rel_tol": 0.0, "recon_abs": 0.0, "mass_fp16_rel": 0.0,
             "op_resid_ratio_max": 0.0, "op_resid_ratio_min": np.inf}
    by_step = {}
    ops = {}
    if os.path.exists(f"{d}/operator.bin"):
        for h, a in mpmds.read_operators(d):
            ops[(h["step"], h["field"])] = (h, a)
    n_op = 0
    n_ver = 0
    with open(f"{d}/samples.bin", "rb") as f:
        for e in idx:
            r = mpmds.read_record(d, e, f)
            h = r["header"]
            tag = f"{d}: step {h['step']} field {h['field']}"
            sx, sy, sz = h["size"]
            ox, oy, oz = h["origin"]
            gx, gy, gz = h["grid"]
            if sx % 16 or sy % 16 or sz % 16:
                fails.append(f"{tag}: crop {h['size']} not multiples of 16")
            for o, s, g in ((ox, sx, gx), (oy, sy, gy), (oz, sz, gz)):
                if s <= g and (o < 0 or o + s > g):
                    fails.append(f"{tag}: crop leaves the grid ({o}+{s} > {g})")
            if h["active_in_crop"] != h["active_in_field"]:
                fails.append(f"{tag}: {h['active_in_field'] - h['active_in_crop']} nodes with mass outside the crop")
            m = r["recon"][3]
            b = r["recon"][0:3]
            inp = r["input"].astype(np.float32)
            tgt = r["target"].astype(np.float32)
            has = m > 0
            if not np.isfinite(inp).all():
                fails.append(f"{tag}: {int((~np.isfinite(inp)).sum())} non-finite input values")
            if not np.array_equal(has, inp[35] > 0.5):
                fails.append(f"{tag}: occupancy and reconstruction mass disagree on {np.sum(has != (inp[35] > 0.5))} voxels")
            if np.any(tgt[:, ~has] != 0):
                fails.append(f"{tag}: target nonzero where there is no mass")
            if int(has.sum()) != h["active_in_crop"]:
                fails.append(f"{tag}: {int(has.sum())} voxels with mass, header says {h['active_in_crop']}")
            # fp16 error of the inputs (mass, b) and of a hypothetical fp16 target
            if has.any():
                cell = h["density"] * h["dx"] ** 3
                # fp16 mass: relative error where a node holds at least 1% of a cell, and overall (mass-weighted)
                big = has & (m > 0.01 * cell)
                mrel = np.abs(inp[0][big] - m[big] / cell) / (m[big] / cell)
                worst["mass_fp16_rel"] = max(worst["mass_fp16_rel"], float(mrel.max()) if mrel.size else 0.0)
                tot = np.abs(inp[0][has] * cell - m[has]).sum() / m[has].sum()
                worst["mass_fp16_total_rel"] = max(worst.get("mass_fp16_total_rel", 0.0), float(tot))
                bn = np.sqrt(np.sum(m[has] * np.sum(b[:, has] ** 2, axis=0)))
                if bn > 0:
                    be = np.sqrt(np.sum(m[has] * np.sum((inp[1:4][:, has] - b[:, has]) ** 2, axis=0)))
                    worst["b_fp16_rel"] = max(worst["b_fp16_rel"], float(be / bn))
                    t16 = tgt.astype(np.float16).astype(np.float32)
                    te = np.sqrt(np.sum(m[has] * np.sum((t16[:, has] - tgt[:, has]) ** 2, axis=0)))
                    worst["target_fp16_rel_tol"] = max(worst["target_fp16_rel_tol"], float(te / (h["tol"] * bn)))
            # mapping and reconstruction against the full-grid values
            if "verify" in r:
                n_ver += 1
                node = r["verify_node"]
                v = r["verify"]
                i = node % gx
                j = (node // gx) % gy
                k = node // (gx * gy)
                li, lj, lk = i - ox, j - oy, k - oz
                inside = (li >= 0) & (lj >= 0) & (lk >= 0) & (li < sx) & (lj < sy) & (lk < sz)
                if not inside.all():
                    fails.append(f"{tag}: {int((~inside).sum())} grid nodes with mass map outside the crop")
                li, lj, lk, v = li[inside], lj[inside], lk[inside], v[inside]
                if len(v) != h["active_in_field"]:
                    fails.append(f"{tag}: verification has {len(v)} nodes, header says {h['active_in_field']}")
                if not np.array_equal(m[lk, lj, li], v[:, 6]):
                    fails.append(f"{tag}: mass differs from the full grid")
                if not np.array_equal(b[:, lk, lj, li].T, v[:, 0:3]):
                    fails.append(f"{tag}: b differs from the full grid")
                cnt = np.zeros_like(m, dtype=np.int32)
                np.add.at(cnt, (lk, lj, li), 1)
                if cnt.max() > 1 or int(has.sum()) != len(v):
                    fails.append(f"{tag}: crop voxels with mass do not match the grid nodes one to one")
                rec = b[:, lk, lj, li].T + tgt[:, lk, lj, li].T
                err = float(np.abs(rec - v[:, 3:6]).max()) if len(v) else 0.0
                scale_v = float(np.abs(v[:, 3:6]).max()) if len(v) else 1.0
                worst["recon_abs"] = max(worst["recon_abs"], err)
                if err > 1e-6 * max(scale_v, 1.0):
                    fails.append(f"{tag}: b + target misses the solution by {err:.3g}")
            # operator rebuilt from particles: residual of the stored solution
            key = (h["step"], h["field"])
            if key in ops and n_op < max_operator and h["active_in_crop"] > 0:
                oh, a = ops[key]
                x = b + tgt
                Hx = mpmds.operator_apply(r, a, x, oh["scale"])
                held = inp[7:10] > 0.5
                res = np.where(held, 0.0, b - x - Hx)
                rr = float(np.sum(m * np.sum(res ** 2, axis=0)))
                bb = float(np.sum(m * np.sum(b ** 2, axis=0)))
                mine = np.sqrt(rr / bb) if bb > 0 else 0.0
                theirs = np.sqrt(h["rr_field"] / h["bb_field"]) if h["bb_field"] > 0 else 0.0
                # the solver's residual is computed in fp32 from the same data; agree to within rounding
                ratio = (mine + 1e-7) / (theirs + 1e-7)
                worst["op_resid_ratio_max"] = max(worst["op_resid_ratio_max"], ratio)
                worst["op_resid_ratio_min"] = min(worst["op_resid_ratio_min"], ratio)
                # also check that the operator is not trivially zero on this record
                Hb = mpmds.operator_apply(r, a, b, oh["scale"])
                hb = float(np.sqrt(np.sum(m * np.sum(Hb ** 2, axis=0)) / bb)) if bb > 0 else 0.0
                print(f"  operator {tag}: residual rebuilt {mine:.3e}, solver {theirs:.3e}, |E b - b|/|b| {hb:.3e}")
                if not (0.5 < ratio < 2.0) and max(mine, theirs) > 2e-5:
                    fails.append(f"{tag}: rebuilt residual {mine:.3e} vs solver {theirs:.3e}")
                n_op += 1
            by_step.setdefault(h["step"], []).append(r)
    # several fields: other-field channels against the other records
    multi = 0
    for step, recs in by_step.items():
        if len(recs) < 2:
            continue
        multi += 1
        for r in recs:
            h = r["header"]
            ox, oy, oz = h["origin"]
            sx, sy, sz = h["size"]
            om = np.zeros((sz, sy, sx), np.float64)
            for q in recs:
                if q is r:
                    continue
                qh = q["header"]
                qo, qs = qh["origin"], qh["size"]
                lo = [max(ox, qo[0]), max(oy, qo[1]), max(oz, qo[2])]
                hi = [min(ox + sx, qo[0] + qs[0]), min(oy + sy, qo[1] + qs[1]), min(oz + sz, qo[2] + qs[2])]
                if any(hi[a] <= lo[a] for a in range(3)):
                    continue
                om[lo[2] - oz:hi[2] - oz, lo[1] - oy:hi[1] - oy, lo[0] - ox:hi[0] - ox] += \
                    q["recon"][3][lo[2] - qo[2]:hi[2] - qo[2], lo[1] - qo[1]:hi[1] - qo[1], lo[0] - qo[0]:hi[0] - qo[0]]
            cell = h["density"] * h["dx"] ** 3
            got = r["input"][31].astype(np.float64) * cell
            # other fields' mass is only defined inside the grid; compare where either is nonzero
            bad = np.abs(got - om) > 2e-3 * np.maximum(om, 1e-12) + 1e-3 * cell
            if bad.any():
                fails.append(f"{d}: step {step} field {h['field']}: other-field mass wrong on {int(bad.sum())} voxels")
    return idx, fails, worst, n_ver, n_op, multi


def main():
    all_fail = []
    for d in sys.argv[1:]:
        idx, fails, worst, n_ver, n_op, multi = check_traj(d)
        print(f"{d}: {len(idx)} records, {n_ver} with full-grid verification, {n_op} operator checks, "
              f"{multi} steps with several fields")
        print("  worst: " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))
        for x in fails[:20]:
            print("  FAIL " + x)
        if len(fails) > 20:
            print(f"  ... {len(fails) - 20} more")
        all_fail += fails
    print("ALL PASSED" if not all_fail else f"{len(all_fail)} FAILURES")
    sys.exit(1 if all_fail else 0)


if __name__ == "__main__":
    main()
