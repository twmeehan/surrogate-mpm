"""Randomized scenes and data collection for the implicit-solve warm-start dataset.

    .venv/bin/python tools/gen_dataset.py plan OUT --n 20 --seed 1 [--multi 0.0]
    .venv/bin/python tools/gen_dataset.py run  OUT [--jobs 3] [--only 0,3,7]
    .venv/bin/python tools/dataset_stats.py OUT

plan   draws every trajectory's scene from the master seed and writes
       OUT/manifest.json and OUT/scenes/traj_NNNN.scene. The same seed always
       gives the same scenes, seeds and splits.
run    runs the simulator for each planned trajectory that has not finished
       (OUT/traj_NNNN/stats.json missing), a few at a time on the GPU.

Fixed for every trajectory: the snow material below, the 1 m box at 128
cells per metre, the 8x implicit time step (the simulator's default) and
8 particles per cell. Drawn per trajectory: the scene (category, sizes,
positions, orientations, velocities, obstacles and their motion), the
duration (1-3 s) and the chunk-noise seed.

Categories (shares of the plan): ball, block, static obstacle, moving
obstacle, 25% each; --multi moves that fraction to two-body collisions.
Splits are made per category: 80% train, 10% validation, 10% test.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPM = os.path.join(ROOT, "build", "mpm")
MATERIAL = ("min_hardening=1 crit_compress=1.4e-2 hardening=30 max_hardening=35 sticky=0 friction=0.6 "
            "crit_stretch=5e-3 noise=0.66 noise_scale=0.05 noise_seam=0.3 loose=0.3").split()
FIXED = ["ppc=20", "grid_res=128", "box_x=1", "box_z=1", "write_frames=0"]
LO, HI = 0.06, 0.94          # snow and obstacles stay inside this part of the 1 m box
VMAX = 9.5                   # m/s; about 0.5 cells per 8x step at 128 cells per metre
FRAME = 41 * 4e-4            # seconds per simulator frame at the 8x step


def unit(rng, down_bias):
    """Random direction, tilted downward by down_bias in [0, 1]."""
    v = rng.normal(size=3)
    v[1] = -abs(v[1]) * (1 + 3 * down_bias) + rng.uniform(-0.3, 0.3) * (1 - down_bias)
    return v / np.linalg.norm(v)


def ball_line(c, r, v):
    return f"ball   {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}  {r:.4f}  {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}"


def block_line(c, size, tilt, v, yaw):
    return (f"block  {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}  {size[0]:.4f} {size[1]:.4f} {size[2]:.4f}  {tilt:.2f}  "
            f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}  {yaw:.2f}")


BALL_R = (0.07, 0.10)          # about 60k-175k particles at 20 per cell (0.083 m is about 100k)
BLOCK_V = (0.004, 0.0072)      # m^3: about 170k-300k particles at 20 per cell


def block_size(rng, vmin=BLOCK_V[0], vmax=BLOCK_V[1], hmax=0.25):
    while True:
        s = rng.uniform([0.10, 0.06, 0.10], [0.32, hmax, 0.32])
        if vmin <= np.prod(s) <= vmax:
            return s


def snow_ball(rng, speed_max=VMAX, down_bias=0.6, ymin=0.25):
    r = rng.uniform(*BALL_R)
    c = np.array([rng.uniform(LO + r + 0.05, HI - r - 0.05), rng.uniform(ymin + r, 0.85 - r),
                  rng.uniform(LO + r + 0.05, HI - r - 0.05)])
    v = unit(rng, down_bias) * rng.uniform(0.0, speed_max)
    return r, c, v


def scene_ball(rng):
    r, c, v = snow_ball(rng)
    return [ball_line(c, r, v)], {"radius": r, "speed": float(np.linalg.norm(v))}


def scene_block(rng):
    s = block_size(rng)
    half = 0.5 * np.linalg.norm(s)                    # bounding radius covers any tilt and yaw
    c = np.array([rng.uniform(LO + half, HI - half), rng.uniform(half + 0.08, min(0.85 - half, half + 0.5)),
                  rng.uniform(LO + half, HI - half)])
    tilt, yaw = rng.uniform(-35, 35), rng.uniform(0, 90)
    v = np.array([rng.uniform(-2, 2), rng.uniform(-4, 0.5), rng.uniform(-2, 2)])
    return [block_line(c, s, tilt, v, yaw)], {"size": s.tolist(), "tilt": tilt, "yaw": yaw,
                                               "speed": float(np.linalg.norm(v))}


def obstacle(rng, kind):
    """A static obstacle near the middle of the floor: (scene line, aim point, top height)."""
    x, z = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
    if kind == "sphere":
        r = rng.uniform(0.06, 0.15)
        y = r if rng.random() < 0.6 else rng.uniform(r + 0.02, 0.35)
        return f"sphere {x:.4f} {y:.4f} {z:.4f}  {r:.4f}", np.array([x, y + 0.5 * r, z]), y + r
    if kind == "ramp":
        w, d = rng.uniform(0.3, 0.6), rng.uniform(0.3, 0.6)
        tilt = rng.choice([-1, 1]) * rng.uniform(15, 45)
        y = 0.5 * w * math.sin(math.radians(abs(tilt))) + 0.04
        return (f"box    {x:.4f} {y:.4f} {z:.4f}  {w:.4f} 0.0400 {d:.4f}  {tilt:.2f}",
                np.array([x, y + 0.03, z]), y + 0.5 * w * math.sin(math.radians(abs(tilt))) + 0.03)
    if kind == "box":
        s = rng.uniform([0.08, 0.06, 0.08], [0.25, 0.25, 0.25])
        return (f"box    {x:.4f} {0.5 * s[1]:.4f} {z:.4f}  {s[0]:.4f} {s[1]:.4f} {s[2]:.4f}  0",
                np.array([x, s[1], z]), s[1])
    r, h = rng.uniform(0.02, 0.05), rng.uniform(0.15, 0.4)
    return f"post   {x:.4f} {z:.4f}  {r:.4f} {h:.4f}", np.array([x, h, z]), h


def scene_static(rng):
    kinds = ["sphere", "ramp", "box", "post"]
    n_obs = int(rng.choice([1, 1, 2, 3]))
    lines, aims, tops = [], [], []
    for k in rng.choice(kinds, size=n_obs):
        ln, aim, top = obstacle(rng, str(k))
        lines.append(ln); aims.append(aim); tops.append(top)
    aim = aims[0] + rng.normal(scale=0.03, size=3)
    top = max(tops)
    if rng.random() < 0.7:                            # a ball thrown or dropped at the first obstacle
        r = rng.uniform(*BALL_R)
        for _ in range(100):
            c = np.array([rng.uniform(LO + r, HI - r), rng.uniform(top + r + 0.08, 0.88 - r), rng.uniform(LO + r, HI - r)])
            if np.linalg.norm(c - aims[0]) > r + 0.2:
                break
        d = aim - c
        speed = rng.uniform(1.0, VMAX)
        v = speed * d / np.linalg.norm(d)
        lines.append(ball_line(c, r, v))
        info = {"obstacles": n_obs, "snow": "ball", "speed": speed}
    else:                                             # a block dropped onto it
        s = block_size(rng)
        half = 0.5 * np.linalg.norm(s)
        c = np.array([aim[0], min(top + half + rng.uniform(0.05, 0.25), HI - half), aim[2]])
        c[0] = min(max(c[0], LO + half), HI - half); c[2] = min(max(c[2], LO + half), HI - half)
        v = np.array([rng.uniform(-1, 1), rng.uniform(-3, 0), rng.uniform(-1, 1)])
        lines.append(block_line(c, s, rng.uniform(-30, 30), v, rng.uniform(0, 90)))
        info = {"obstacles": n_obs, "snow": "block", "speed": float(np.linalg.norm(v))}
    return lines, info


def scene_moving(rng):
    """Snow on or above the floor and a solid that moves through it."""
    lines = []
    if rng.random() < 0.6:                            # a block resting on the floor
        s = block_size(rng, hmax=0.18)
        c = np.array([rng.uniform(0.35, 0.65), 0.5 * s[1] + 0.005, rng.uniform(0.35, 0.65)])
        lines.append(block_line(c, s, 0.0, [0, 0, 0], rng.uniform(0, 90)))
        target, snow = c, "resting block"
    else:                                             # a ball falling or thrown into its path
        r, c, v = snow_ball(rng, speed_max=4.0, down_bias=0.8, ymin=0.3)
        lines.append(ball_line(c, r, v))
        target, snow = np.array([c[0], 0.15, c[2]]), "ball"
    kind = str(rng.choice(["plate", "sphere", "post"]))
    ang = rng.uniform(0, 2 * math.pi)
    dirv = np.array([math.cos(ang), 0.0, math.sin(ang)])
    speed = rng.uniform(0.5, 3.0)
    dist = rng.uniform(0.35, 0.6)
    start = target - dirv * 0.5 * dist
    start[0] = min(max(start[0], 0.15), 0.85); start[2] = min(max(start[2], 0.15), 0.85)
    t0 = rng.uniform(0.05, 0.4)
    t1 = t0 + dist / speed
    vel = dirv * speed
    if kind == "plate":
        h, d = rng.uniform(0.12, 0.3), rng.uniform(0.15, 0.35)
        yaw_ok = abs(dirv[0]) >= abs(dirv[2])         # plate faces its direction of travel
        w3 = (0.04, h, d) if yaw_ok else (d, h, 0.04)
        start -= dirv * (0.5 * max(w3[0], w3[2]) + 0.03)
        lines.append(f"box    {start[0]:.4f} {0.5 * h + 0.01:.4f} {start[2]:.4f}  {w3[0]:.4f} {w3[1]:.4f} {w3[2]:.4f}  0")
    elif kind == "sphere":
        r = rng.uniform(0.05, 0.1)
        start -= dirv * (r + 0.03)
        lines.append(f"sphere {start[0]:.4f} {r + 0.01:.4f} {start[2]:.4f}  {r:.4f}")
    else:
        r, h = rng.uniform(0.02, 0.04), rng.uniform(0.2, 0.4)
        start -= dirv * (r + 0.03)
        lines.append(f"post   {start[0]:.4f} {start[2]:.4f}  {r:.4f} {h:.4f}")
    lines.append(f"move   {t0:.3f} {t1:.3f}  {vel[0]:.3f} 0 {vel[2]:.3f}")
    # keep the path inside the box: clamp the distance by shortening t1
    end = start + vel * (t1 - t0)
    for a in (0, 2):
        if end[a] < 0.08 or end[a] > 0.92:
            lim = (0.08 if end[a] < 0.08 else 0.92) - start[a]
            t1 = t0 + max(lim / vel[a], 0.05)
            lines[-1] = f"move   {t0:.3f} {t1:.3f}  {vel[0]:.3f} 0 {vel[2]:.3f}"
    if rng.random() < 0.3:                            # come back the other way
        t2 = t1 + rng.uniform(0.1, 0.3)
        lines.append(f"move   {t2:.3f} {t2 + 0.7 * (t1 - t0):.3f}  {-vel[0]:.3f} 0 {-vel[2]:.3f}")
    return lines, {"snow": snow, "solid": kind, "speed": speed}


def scene_multi(rng):
    lines = []
    r1, r2 = rng.uniform(*BALL_R), rng.uniform(*BALL_R)
    y = rng.uniform(0.3, 0.6)
    gap = rng.uniform(0.35, 0.6)
    off = rng.uniform(-0.6, 0.6) * min(r1, r2)
    ang = rng.uniform(0, 2 * math.pi)
    d = np.array([math.cos(ang), 0.0, math.sin(ang)])
    side = np.array([-d[2], 0.0, d[0]])
    mid = np.array([0.5, y, 0.5])
    c1 = mid - d * 0.5 * gap + side * off
    c2 = mid + d * 0.5 * gap
    s1, s2 = rng.uniform(1.5, 6.0), rng.uniform(0.0, 6.0)
    lines.append(ball_line(c1, r1, d * s1 + [0, 0.5, 0]))
    if rng.random() < 0.7:
        lines.append(ball_line(c2, r2, -d * s2 + [0, 0.5, 0]))
        other = "ball"
    else:
        s = block_size(rng)
        lines.append(block_line(c2, s, rng.uniform(-30, 30), -d * s2, rng.uniform(0, 90)))
        other = "block"
    return lines, {"pair": "ball+" + other, "speeds": [s1, s2]}


CATEGORIES = {"ball": scene_ball, "block": scene_block, "static": scene_static, "moving": scene_moving,
              "multi": scene_multi}


def plan(out, n, seed, multi):
    os.makedirs(f"{out}/scenes", exist_ok=True)
    master = np.random.default_rng(seed)
    n_multi = int(round(n * multi))
    base = ["ball", "block", "static", "moving"]
    cats = [base[i % 4] for i in range(n - n_multi)] + ["multi"] * n_multi
    master.shuffle(cats)
    trajs = []
    for i, cat in enumerate(cats):
        tseed = int(master.integers(1, 2**31 - 1))
        rng = np.random.default_rng(tseed)
        lines, info = CATEGORIES[cat](rng)
        duration = float(rng.uniform(1.0, 3.0) if cat in ("ball", "block") else rng.uniform(1.5, 3.0))
        frames = int(math.ceil(duration / FRAME))
        noise_seed = int(rng.integers(1, 1_000_000))
        path = f"{out}/scenes/traj_{i:04d}.scene"
        with open(path, "w") as f:
            f.write(f"# trajectory {i}: {cat}, seed {tseed}\n" + "\n".join(lines) + "\n")
        trajs.append({"id": i, "category": cat, "seed": tseed, "noise_seed": noise_seed, "duration": duration,
                      "frames": frames, "scene": os.path.relpath(path, out), "info": info,
                      "bodies": sum(1 for ln in lines if ln.startswith(("ball", "block")))})
    # splits per category: 80 / 10 / 10, every category in every split when there are enough
    for cat in CATEGORIES:
        ids = [t["id"] for t in trajs if t["category"] == cat]
        master.shuffle(ids)
        k = len(ids)
        n_val = max(1, int(round(0.1 * k))) if k >= 3 else 0
        n_test = max(1, int(round(0.1 * k))) if k >= 3 else 0
        for j, tid in enumerate(ids):
            trajs[tid]["split"] = "val" if j < n_val else "test" if j < n_val + n_test else "train"
    manifest = {"seed": seed, "n": n, "multi": multi, "material": MATERIAL, "fixed": FIXED,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "trajectories": trajs}
    with open(f"{out}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    counts = {}
    for t in trajs:
        counts.setdefault((t["category"], t["split"]), 0)
        counts[(t["category"], t["split"])] += 1
    print(f"planned {n} trajectories in {out}")
    for k in sorted(counts):
        print(f"  {k[0]:7s} {k[1]:5s} {counts[k]}")


def run(out, jobs, only, extra):
    with open(f"{out}/manifest.json") as f:
        man = json.load(f)
    todo = [t for t in man["trajectories"] if (only is None or t["id"] in only)
            and not os.path.exists(f"{out}/traj_{t['id']:04d}/stats.json")]
    print(f"{len(todo)} trajectories to run, {jobs} at a time")
    running = []
    t_start = time.time()
    while todo or running:
        while todo and len(running) < jobs:
            t = todo.pop(0)
            d = f"{out}/traj_{t['id']:04d}"
            os.makedirs(d, exist_ok=True)
            args = [MPM, f"scene_file={out}/{t['scene']}", *man["material"], *man["fixed"],
                    f"seed={t['noise_seed']}", f"frames={t['frames']}", f"out={d}",
                    f"dataset={d}", f"traj={t['id']}", *extra]
            with open(f"{d}/params.txt", "w") as f:
                f.write(" ".join(args[1:]) + "\n")
            log = open(f"{d}/log.txt", "w")
            running.append((t, subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT), time.time(), log))
        time.sleep(1.0)
        for item in list(running):
            t, proc, t0, log = item
            if proc.poll() is None:
                continue
            running.remove(item)
            log.close()
            el = time.time() - t0
            d = f"{out}/traj_{t['id']:04d}"
            ok = proc.returncode == 0 and os.path.exists(f"{d}/stats.json")
            with open(f"{d}/run.json", "w") as f:
                json.dump({"returncode": proc.returncode, "wall_seconds": el, "jobs": jobs,
                           "start": t0, "end": time.time()}, f)
            print(f"traj {t['id']:4d} {t['category']:7s} {'ok ' if ok else 'FAILED'} {el:6.1f} s "
                  f"(elapsed {time.time() - t_start:.0f} s, {len(todo)} waiting)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("out"); p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--multi", type=float, default=0.0)
    r = sub.add_parser("run")
    r.add_argument("out"); r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--only", type=str, default=None)
    r.add_argument("extra", nargs="*", help="extra simulator options, e.g. ds_verify=1")
    a, unknown = ap.parse_known_args()
    bad = [u for u in unknown if "=" not in u or u.startswith("-")]
    if bad or (unknown and a.cmd != "run"):
        ap.error(f"unrecognized arguments: {' '.join(bad or unknown)}")
    if a.cmd == "run":
        a.extra = list(a.extra) + unknown
    if a.cmd == "plan":
        plan(a.out, a.n, a.seed, a.multi)
    else:
        only = None if a.only is None else {int(x) for x in a.only.split(",")}
        run(a.out, a.jobs, only, a.extra)


if __name__ == "__main__":
    sys.exit(main())
