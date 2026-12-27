# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Is the navigator's teacher good enough to learn from?

    python scripts/check_teacher.py plan    # A: planned paths. CPU, no simulator
    python scripts/check_teacher.py run     # B: the teacher walks them in Newton

Both exit with 1 if a gate fails. Do not train before both pass.

A draws random scenes and goals exactly as training does and checks the paths:
clear of boxes, complete, as short as the grid allows, drivable at the asked
speed, valid from anywhere the robot may stray to, and for velocity goals moving
the commanded way. B needs 95% of trials to reach the goal and at most 2% to
touch a box; the recovery set (any start heading, pushes) is reported only.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from examples.inference.metatron_navigator_report import (  # noqa: E402
    add_run_arguments,
    badness,
    load_trials,
    plot_run,
    plot_trials,
    print_table,
    run_trials,
    summarize,
)

BATCH = 128
MAX_SPEED = 3.0  # NavigatorTeacherConfig.max_speed


# ---------------------------------------------------------------- A: planned


def exact_length_cost(cost, start, goal, cfg):
    """Dijkstra on the planner's own graph: the reference for its distance field."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    side = cost.shape[-1]
    weight, index = cost.numpy().astype(float).ravel(), np.arange(side * side)
    index = index.reshape(side, side)
    rows, columns, values = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = index[: side - dy, max(0, -dx): side - max(0, dx)].ravel()
        b = index[dy:, max(0, dx): side + min(0, dx)].ravel()
        rows.append(a)
        columns.append(b)
        values.append(0.5 * (weight[a] + weight[b]) * cfg.cell * math.hypot(dy, dx))
    graph = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(side * side,) * 2,
    ).tocsr()
    return dijkstra(graph, directed=False, indices=goal)[start]


def path_clearance(points, boxes, grid):
    """Smallest distance to a box along each path, sampled every few cm. [n]"""
    import torch

    part = (torch.arange(200) + 0.5) / 200
    step = (points[:, 1:] - points[:, :-1])[:, :, None]
    samples = points[:, :-1, None] + part[None, None, :, None] * step
    return grid.clearance(samples.flatten(1, 2), boxes)


def turns(points):
    """Largest turn between consecutive (non-repeated) segments, degrees. [n]"""
    largest = []
    for path in points.numpy():
        step = np.diff(path, axis=0)
        step = step[np.linalg.norm(step, axis=1) > 1e-3]
        heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
        largest.append(np.degrees(np.abs(np.diff(heading)).max()) if len(step) > 1 else 0.0)
    return largest


def check_plans(args):
    import torch

    from protomotions.envs.control.navigation import planner as grid
    from protomotions.envs.control.navigation.goals import (
        NavigationGoalsConfig,
        sample_velocity,
        sample_waypoints,
    )
    from protomotions.envs.control.navigation.layouts import LayoutConfig, make_layouts

    torch.set_num_threads(args.threads)
    cfg, goals = grid.PlannerConfig(), NavigationGoalsConfig(stop_share=0.0)
    generator = torch.Generator().manual_seed(args.seed)
    legs = {k: [] for k in ("clear", "complete", "end", "ratio", "speed", "turn")}
    strays = {k: [] for k in ("inside", "end", "complete")}
    steer = {k: [] for k in ("clear", "complete", "progress", "resumes")}
    exact, panels = [], []
    for offset in range(0, args.scenes, BATCH):
        count = min(BATCH, args.scenes - offset)
        layout = make_layouts(LayoutConfig(seed=args.seed, offset=offset), count)
        boxes = torch.tensor(layout)[..., [0, 1, 2, 3, 4, 6]]
        cost = grid.cost_map(boxes, cfg)
        angle = 2 * math.pi * torch.rand(count, generator=generator)
        start = 0.5 * torch.rand(count, 1, generator=generator).sqrt()
        start = start * torch.stack((angle.cos(), angle.sin()), -1)

        # Waypoints, leg by leg.
        drawn = sample_waypoints(start, boxes, cfg.arena, goals, generator)
        at, before, routes = start, torch.zeros(count), []
        for leg in range(drawn.points.shape[1]):
            used = leg < drawn.count
            goal = drawn.points[:, leg]
            field = grid.distance_field(cost, grid.point_goal(goal, cfg), cfg)
            plan = grid.plan_leg(field, cost, boxes, at, goal, cfg)
            length = grid.polyline_length(plan.points)
            straight = (goal - at).norm(dim=-1).clamp_min(1e-6)
            legs["clear"] += path_clearance(plan.points, boxes, grid).amin(1)[used].tolist()
            legs["complete"] += plan.complete[used].tolist()
            legs["end"] += (plan.points[:, -1] - goal).norm(dim=-1)[used].tolist()
            legs["ratio"] += (length / straight)[used & (straight > 0.5)].tolist()
            seconds = drawn.seconds[:, leg] - before
            legs["speed"] += (length / seconds.clamp_min(1e-6))[used].tolist()
            legs["turn"] += turns(plan.points[used])
            routes.append(torch.where(used[:, None, None], plan.points, at[:, None]))
            if leg == 0:
                if offset == 0:
                    for k in range(min(args.exact, count)):
                        cell = int(grid.cell_index(start[k : k + 1], cfg))
                        target = int(grid.cell_index(goal[k : k + 1], cfg))
                        reference = exact_length_cost(cost[k], cell, target, cfg)
                        exact.append(abs(float(field[k].flatten()[cell]) - reference))
                # Replanning from beside the path, also from inside the margin.
                t = torch.rand(count, 1, generator=generator)
                push = 0.6 * (2 * torch.rand(count, 2, generator=generator) - 1)
                stray = (at + t * (goal - at) + push).clamp(-4.6, 4.6)
                ok = grid.clearance(stray[:, None], boxes)[:, 0] > 0.1
                again = grid.plan_leg(field, cost, boxes, stray, goal, cfg)
                strays["inside"] += path_clearance(again.points, boxes, grid).amin(1)[ok].tolist()
                strays["end"] += (again.points[:, -1] - goal).norm(dim=-1)[ok].tolist()
                strays["complete"] += again.complete[ok].tolist()
            at = torch.where(used[:, None], goal, at)
            before = torch.where(used, drawn.seconds[:, leg], before)

        # A steering velocity.
        command, _ = sample_velocity(start, cfg.arena, goals, generator)
        way = command / command.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        field = grid.distance_field(cost, grid.direction_goal(start, way, cfg), cfg)
        chain = grid.trace(field, cost, start, cfg)
        end = grid.cell_centers(cfg, start.device).view(-1, 2)[chain[:, -1]]
        plan = grid.shortcut(chain, field, boxes, start, end, cfg)
        steer["clear"] += path_clearance(plan.points, boxes, grid).amin(1).tolist()
        steer["complete"] += plan.complete.tolist()
        moved = ((plan.points[:, -1] - start) * way).sum(-1)
        steer["progress"] += moved.tolist()
        for k, path in enumerate(plan.points):
            # Only where the command still applies: training replaces it when the
            # robot gets within `border` of the edge, before the path's last bit.
            step = path[1:] - path[:-1]
            live = path[:-1].abs().amax(-1) <= cfg.arena / 2 - goals.border
            step = step[live & (step.norm(dim=-1) > 1e-3)]
            steer["resumes"].append(len(step) > 0 and float(step[-1] @ way[k]) > 0)

        if offset == 0:
            route = torch.cat(routes, 1).numpy()
            crowded = np.argsort(-layout[..., 6].sum(1), kind="stable")
            for k in crowded[: args.plots].tolist():
                n = int(drawn.count[k])
                panels.append({
                    "title": f"scene {k}: {n} waypoint{'s' * (n > 1)}",
                    "boxes": layout[k], "route": route[k],
                    "waypoints": drawn.points[k, :n].numpy(), "inflate": cfg.inflate,
                })
            for k in crowded[args.plots : 2 * args.plots].tolist():
                panels.append({
                    "title": f"scene {k}: {float(command[k].norm()):.1f} m/s",
                    "boxes": layout[k], "route": plan.points[k].numpy(),
                    "command": command[k].numpy(), "inflate": cfg.inflate,
                })

    tolerance = 0.05  # half a grid cell
    limit = cfg.inflate - tolerance
    hurried = float(np.mean(np.array(legs["speed"]) > MAX_SPEED))
    checks = [
        ("waypoint paths keep the margin", min(legs["clear"]), f">= {limit:.2f} m",
         min(legs["clear"]) >= limit),
        ("waypoint paths are complete", np.mean(legs["complete"]), "all",
         all(legs["complete"])),
        ("they end on the waypoint", max(legs["end"]), "<= 0.05 m", max(legs["end"]) <= 0.05),
        ("grid cost matches Dijkstra", max(exact), "<= 0.01", max(exact) <= 0.01),
        # A long detour can make a deadline too tight. The teacher then goes at
        # its top speed and is late: a fair label, as long as it is rare.
        (f"share of legs needing over {MAX_SPEED:g} m/s", hurried, "<= 0.01",
         hurried <= 0.01),
        ("replans from off the path avoid boxes", min(strays["inside"]), "> 0 m",
         min(strays["inside"]) > 0),
        ("replans reach the waypoint", max(strays["end"]), "<= 0.05 m",
         max(strays["end"]) <= 0.05 and all(strays["complete"])),
        ("velocity paths keep the margin", min(steer["clear"]), f">= {limit:.2f} m",
         min(steer["clear"]) >= limit),
        ("velocity paths are complete", np.mean(steer["complete"]), "all",
         all(steer["complete"])),
        ("velocity paths go the commanded way", min(steer["progress"]), "> 0 m",
         min(steer["progress"]) > 0),
        ("and resume it after a detour", np.mean(steer["resumes"]), "all",
         all(steer["resumes"])),
    ]
    print(f"{args.scenes} scenes, {len(legs['clear'])} waypoint legs, "
          f"{len(strays['inside'])} replans, {len(steer['clear'])} velocity paths")
    for name, value, bound, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<40}{value:>9.3f}   (needs {bound})")
    print("For information:")
    for name, values in (("length / straight line", legs["ratio"]),
                         ("largest turn per leg, deg", legs["turn"]),
                         ("speed needed, m/s", legs["speed"])):
        low, high = np.quantile(values, (0.5, 0.95))
        print(f"  {name:<28} median {low:6.2f}   95% {high:6.2f}   max {max(values):6.2f}")
    plot_trials(panels, Path(args.output) / "plan_check.png",
                "Teacher's planned paths (top row(s): waypoints, bottom: velocity)")
    return all(passed for *_, passed in checks)


# --------------------------------------------------------------- B: executed


def split(rows, key, edges, unit):
    """Summaries of trials binned by ``key``."""
    table = {}
    for low, high in zip(edges, edges[1:]):
        part = [r for r in rows if low <= r[key] < high]
        if part:
            table[f"{key} {low:g}-{high:g} {unit}"] = summarize(part)
    return table


def check_runs(args):
    folder = run_trials(args, "teacher", "mixed", args.trials, args.metatron)
    recovery = run_trials(args, "teacher", "recovery", args.recovery_trials, args.metatron)
    rows, hard = load_trials(folder), load_trials(recovery)
    total = summarize(rows)
    print()
    print_table({
        "mixed": total,
        **{f"  {m}": summarize([r for r in rows if r["mode"] == m])
           for m in ("waypoints", "velocity") if any(r["mode"] == m for r in rows)},
        **split(rows, "asked_speed", (0, 0.8, 1.5, 2.2, 9), "m/s"),
        "recovery": summarize(hard),
    })
    plot_run(folder, sorted(rows, key=badness), "worst", "Teacher, mixed: worst trials", 20)
    plot_run(folder, rows, "first", "Teacher, mixed: first trials", 12)
    plot_run(recovery, sorted(hard, key=badness), "worst", "Teacher, recovery: worst trials", 20)
    success, touched = total["success"] >= 0.95, total["touched"] <= 0.02
    print(f"\n  {'PASS' if success else 'FAIL'}  reaches the goal: "
          f"{100 * total['success']:.1f}% (needs 95%)")
    print(f"  {'PASS' if touched else 'FAIL'}  touches a box: "
          f"{100 * total['touched']:.1f}% (needs at most 2%)")
    if not touched:
        print(f"  Tracking error, mean of the trials' 95th percentiles: "
              f"{total['track_p95_m']:.2f} m. "
              "If it is near the margin, raise `inflate` or lower the speeds.")
    return success and touched


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("plan", help="A: planned paths, no simulator")
    plan.add_argument("--scenes", type=int, default=1024)
    plan.add_argument("--exact", type=int, default=32, help="Scenes compared with Dijkstra.")
    plan.add_argument("--plots", type=int, default=8, help="Panels per goal type.")
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--threads", type=int, default=4)
    plan.add_argument("--output", default="output/navigator")
    run = modes.add_parser("run", help="B: executed paths, in the simulator")
    add_run_arguments(run)
    run.add_argument("--trials", type=int, default=1000)
    run.add_argument("--recovery-trials", type=int, default=250)
    args = parser.parse_args()
    passed = check_plans(args) if args.mode == "plan" else check_runs(args)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
