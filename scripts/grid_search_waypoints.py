"""Grid search over metatron_waypoints_masked config parts (headless, Newton).

Every run uses the same fixed obstacle layout (the 7 boxes the default config
generates: 0.5 x 0.5 x 1.0 m walls on the straight line to the goal) and the
same goal (16.02, 22.83) in the robot frame. Each grid point is one
inference_agent.py process; metatron_grid_probe.py writes its outcome JSON.

  python scripts/grid_search_waypoints.py --jobs 3
  python scripts/grid_search_waypoints.py --summary-only   # re-rank existing results

Results: results/grid_waypoints/<run>.json + <run>.png (top-down trace),
summary.csv sorted best first.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = "data/pretrained_models/metatron/G1/inference_last.ckpt"
CONFIG = "examples/inference/metatron_waypoints_masked.py"

GOAL = (16.02, 22.83)
BOXES = [
    [13.401, 19.367, 0.5, 0.5, 1.0],
    [6.348, 9.342, 0.5, 0.5, 1.0],
    [14.546, 20.734, 0.5, 0.5, 1.0],
    [3.812, 5.86, 0.5, 0.5, 1.0],
    [4.856, 7.16, 0.5, 0.5, 1.0],
    [1.646, 2.276, 0.5, 0.5, 1.0],
    [7.462, 11.016, 0.5, 0.5, 1.0],
]
PATHS = {
    "direct": [GOAL],
    # The exponential-gap curved path from the config comments (same end goal).
    "curve10": [
        (1.00, 0.00), (2.24, 0.00), (3.77, 0.15), (5.65, 0.53), (7.82, 1.49),
        (10.18, 3.26), (12.37, 6.19), (14.22, 10.34), (15.33, 15.87), GOAL,
    ],
}

GRID = {
    "path": list(PATHS),
    # Deadline speed: each waypoint is due in (path distance) / path.speed s.
    "path.speed": [0.8, 1.2, 1.6, 2.0],
    # Steering velocity command toward the current waypoint, in m/s, set
    # independently of the deadline speed. None = velocity token masked (off).
    "velocity": [None, 0.8, 1.2, 1.6, 2.0],
    "style.preset": ["off", "walk", "auto"],
    "world.torso_heading": [True, False],
}


def path_length(points):
    prev, total = (0.0, 0.0), 0.0
    for p in points:
        total += math.dist(prev, p)
        prev = p
    return total


def run_name(point):
    point = {k: ("off" if v is None else v) for k, v in point.items()}
    text = json.dumps(point, sort_keys=True)
    short = "_".join(
        f"{k.split('.')[-1]}={v}" for k, v in point.items()
    ).replace(" ", "")
    return f"{short}_{hashlib.md5(text.encode()).hexdigest()[:6]}"


def overrides_for(point, out_dir, name):
    o = {
        "path.waypoints": PATHS[point["path"]],
        "scene.enabled": True,
        "scene.observe": True,
        "scene.boxes": BOXES,
        "trace.output": os.path.join(out_dir, name + ".png"),
        "velocity.enabled": point["velocity"] is not None,
        "velocity.speed": point["velocity"],
    }
    o.update({k: v for k, v in point.items() if k not in ("path", "velocity")})
    return o


def run_one(point, args):
    name = run_name(point)
    result = os.path.join(args.out, name + ".json")
    if os.path.exists(result) and not args.rerun:
        return name, "cached"
    length = path_length(PATHS[point["path"]])
    timeout = min(args.max_sim_s, 1.5 * length / point["path.speed"] + 10)
    env = dict(
        os.environ,
        GRID_RESULT=result,
        GRID_TIMEOUT_S=f"{timeout:.1f}",
        GRID_OVERRIDES=json.dumps(overrides_for(point, args.out, name)),
        LOCK_CAMERA="0",
    )
    cmd = [
        sys.executable, "protomotions/inference_agent.py", "--simulator", "newton",
        "--num-envs", "1", "--headless", "--checkpoint", CKPT,
        "--inference-config", CONFIG,
    ]
    start = time.time()
    with open(os.path.join(args.out, name + ".log"), "w") as log:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    status = "ok" if os.path.exists(result) else f"FAILED rc={proc.returncode}"
    return name, f"{status} ({time.time() - start:.0f}s wall, {timeout:.0f}s sim)"


def summarize(out_dir):
    rows = []
    for f in sorted(os.listdir(out_dir)):
        if not f.endswith(".json") or f == "smoke.json":
            continue
        r = json.load(open(os.path.join(out_dir, f)))
        o = r.pop("overrides")
        n = len(o.get("path.waypoints", []))
        row = dict(
            run=f[:-5],
            path="direct" if n == 1 else f"curve{n}",
            deadline_speed=o.get("path.speed"),
            velocity=o.get("velocity.speed") if o.get("velocity.enabled") else "off",
            style=o.get("style.preset"),
            heading=o.get("world.torso_heading"),
        )
        row.update(r)
        rows.append(row)
    rows.sort(
        key=lambda r: (
            not r["reached"], r["falls"], r["contact_seconds"],
            r["time_to_goal"] or 1e9, r["min_goal_distance"],
        )
    )
    if rows:
        path = os.path.join(out_dir, "summary.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{sum(r['reached'] for r in rows)}/{len(rows)} reached the goal; {path}")
        cols = ("path", "deadline_speed", "velocity", "style", "heading", "reached", "time_to_goal",
                "min_goal_distance", "falls", "contact_seconds", "boxes_touched")
        print(" | ".join(cols))
        for r in rows[:15]:
            print(" | ".join(
                f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in cols
            ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/grid_waypoints"))
    ap.add_argument("--max-sim-s", type=float, default=70.0)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N grid points")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.summary_only:
        summarize(args.out)
        return
    keys = list(GRID)
    points = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    points = points[: args.limit]
    print(f"{len(points)} grid points, {args.jobs} parallel", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_one, p, args) for p in points]
        for i, fut in enumerate(futures, 1):
            name, status = fut.result()
            print(f"[{i}/{len(points)}] {name}: {status}", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
