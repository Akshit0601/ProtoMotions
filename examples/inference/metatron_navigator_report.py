# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run navigation trials in the simulator, and turn their files into tables and plots.

Shared by scripts/check_teacher.py and scripts/eval_navigator.py. The trials
themselves are in metatron_navigator_trials.py.
"""

import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METATRON = "data/pretrained_models/metatron/G1/inference_last.ckpt"
MOTION = "data/motion_for_trackers/g1_random_subset_tiny.pt"

# Text and marks for a white background; blue/orange are the plan and the walk.
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
PLAN, WALK, BAD = "#257de0", "#f47230", "#c62828"


# --------------------------------------------------------------- simulator


def add_run_arguments(parser):
    parser.add_argument("--simulator", default="newton")
    parser.add_argument("--num-envs", type=int, default=250, help="Trials run at once.")
    parser.add_argument("--metatron", default=METATRON)
    parser.add_argument("--motion-file", default=MOTION,
                        help="Any G1 clip; it is only read, never imitated.")
    parser.add_argument("--output", default="output/navigator")
    parser.add_argument("--reuse", action="store_true",
                        help="Keep finished batches of an earlier, identical run.")


def run_trials(args, policy, trial_set, trials, checkpoint):
    """Run ``trials`` trials of a policy in batches; return their folder."""
    folder = Path(args.output) / trial_set / policy
    folder.mkdir(parents=True, exist_ok=True)
    wanted = set()
    for offset in range(0, trials, args.num_envs):
        count = min(args.num_envs, trials - offset)
        table = folder / f"trials_{offset:05d}.csv"
        wanted.add(table.name)
        if args.reuse and table.exists() and len(_read(table)) == count:
            continue
        table.unlink(missing_ok=True)
        command = [
            sys.executable, "protomotions/inference_agent.py",
            "--simulator", args.simulator, "--headless",
            "--num-envs", str(count),
            "--checkpoint", str(checkpoint),
            "--motion-file", args.motion_file,
            "--inference-config", "examples/inference/metatron_navigator.py",
        ]
        env = {
            **os.environ,
            "NAV_TRIALS": trial_set,
            "NAV_OFFSET": str(offset),
            "NAV_POLICY": policy,
            "NAV_OUT": str(folder.resolve()),
        }
        print(f"[{trial_set}/{policy}] trials {offset}-{offset + count - 1}", flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env)
        if result.returncode or not table.exists():
            raise SystemExit(
                f"The run failed (exit {result.returncode}) without writing {table}"
            )
    stale = sorted(p.name for p in folder.glob("trials_*.csv") if p.name not in wanted)
    if stale:
        raise SystemExit(
            f"{folder} also holds {stale} from a run with other settings; "
            "use another --output or remove them"
        )
    return folder


# ------------------------------------------------------------------ results


def _read(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def load_trials(folder):
    """All trials of a folder: CSV values as numbers where they are numbers."""
    rows = []
    for path in sorted(Path(folder).glob("trials_*.csv")):
        for row in _read(path):
            for key, value in row.items():
                try:
                    row[key] = float(value) if value != "" else math.nan
                except ValueError:
                    pass
            row["trial"] = int(row["trial"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"No trials in {folder}")
    return rows


def _mean(values):
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else math.nan


def summarize(rows):
    """The benchmark's numbers. Success: the goal is reached, whatever was
    touched on the way; ``clean`` also requires no touch and no fall."""
    walked = [r["walked_m"] / r["planned_m"] for r in rows
              if r["outcome"] == "goal" and r["mode"] == "waypoints" and r["planned_m"] > 1]
    return {
        "trials": len(rows),
        "success": _mean([float(r["outcome"] == "goal") for r in rows]),
        "clean": _mean([
            float(r["outcome"] == "goal" and not r["touched"] and not r["falls"]) for r in rows
        ]),
        "touched": _mean([r["touched"] for r in rows]),
        "fell": _mean([float(r["falls"] > 0) for r in rows]),
        "stuck": _mean([float(r["outcome"] == "stuck") for r in rows]),
        "deadline_error_s": _mean([r["deadline_error_s"] for r in rows]),
        "velocity_error": _mean([r["velocity_error"] for r in rows]),
        "length_ratio": _mean(walked),
        "track_mean_m": _mean([r["track_mean_m"] for r in rows]),
        "track_p95_m": _mean([r["track_p95_m"] for r in rows]),
        "track_max_m": max(r["track_max_m"] for r in rows),
    }


SHARES = ("success", "clean", "touched", "fell", "stuck")


def print_table(named):
    """``named``: {label: summary}."""
    columns = list(next(iter(named.values())))
    width = max(len(label) for label in named) + 2
    print(" " * width + "".join(f"{c:>18}" for c in columns))
    for label, summary in named.items():
        cells = []
        for column in columns:
            value = summary[column]
            if isinstance(value, float) and math.isnan(value):
                cells.append("-")
            elif column in SHARES:
                cells.append(f"{100 * value:.1f}%")
            else:
                cells.append(f"{value:.3g}" if isinstance(value, float) else str(value))
        print(f"{label:<{width}}" + "".join(f"{c:>18}" for c in cells))


def badness(row):
    """Sort key: worst first."""
    order = {"down": 0, "stuck": 1, "timeout": 2, "missed": 3, "goal": 4}
    return (
        order.get(row["outcome"], 0) if not row["touched"] else min(order.get(row["outcome"], 0), 2),
        -row["touch_seconds"],
        row["min_clearance_m"],
    )


def load_paths(folder, trials):
    """{trial: arrays} for the given trial numbers."""
    wanted, found = set(trials), {}
    for path in sorted(Path(folder).glob("paths_*.npz")):
        with np.load(path) as data:
            numbers = data["trial"]
            if not wanted.intersection(numbers.tolist()):
                continue
            arrays = {k: data[k] for k in data.files}
        for row, number in enumerate(numbers.tolist()):
            if number in wanted:
                found[number] = {
                    k: (v[row] if np.ndim(v) else v) for k, v in arrays.items() if k != "trial"
                }
    return found


# -------------------------------------------------------------------- plots


def draw_scene(ax, boxes, inflate, half=5.0):
    """Boxes (x, y, yaw, width, depth, height, valid) and the planner's margin."""
    from matplotlib.patches import Polygon

    side = np.linspace(-half, half, 161)
    grid = np.stack(np.meshgrid(side, side), -1)
    nearest = np.full(grid.shape[:2], np.inf)
    for x, y, yaw, width, depth, height, valid in boxes:
        if not valid:
            continue
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = grid[..., 0] - x, grid[..., 1] - y
        qx, qy = abs(c * dx + s * dy) - width / 2, abs(c * dy - s * dx) - depth / 2
        nearest = np.minimum(nearest, np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)))
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        corners = [(a * width / 2, b * depth / 2) for a, b in corners]
        ax.add_patch(Polygon(
            [(x + c * a - s * b, y + s * a + c * b) for a, b in corners],
            facecolor="#b9b9b9", edgecolor=MUTED, linewidth=0.8, zorder=2,
        ))
    if np.isfinite(nearest).any():
        ax.contour(side, side, nearest, levels=[inflate], colors=[MUTED],
                   linewidths=0.8, linestyles="dotted", zorder=2)
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xticks([-4, 0, 4])
    ax.set_yticks([-4, 0, 4])
    ax.tick_params(colors=MUTED, labelsize=7, length=2)
    ax.grid(color=GRID, linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_trials(panels, path, title):
    """Top-down small multiples. A panel is a dict with ``title``, ``boxes``,
    ``route`` and optionally ``waypoints``, ``command``, ``walk``, ``inflate``."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    columns = min(4, len(panels))
    rows = math.ceil(len(panels) / columns)
    fig = Figure(figsize=(3.3 * columns, 3.4 * rows + 0.7), dpi=130, facecolor="white")
    FigureCanvasAgg(fig)
    walked = any(p.get("walk") is not None for p in panels)
    for k, panel in enumerate(panels):
        ax = fig.add_subplot(rows, columns, k + 1)
        draw_scene(ax, panel["boxes"], float(panel.get("inflate", 0.45)))
        route = panel["route"]
        ax.plot(*route.T, color=PLAN, linewidth=2, zorder=3)
        ax.plot(*route[0], "o", color=INK, markersize=6, markeredgecolor="white", zorder=6)
        for number, point in enumerate(panel.get("waypoints", ()), start=1):
            ax.plot(*point, "o", markersize=8, markerfacecolor="white",
                    markeredgecolor=INK, markeredgewidth=1.2, zorder=5)
            ax.annotate(str(number), point, xytext=(6, 5), textcoords="offset points",
                        fontsize=8, color=INK, zorder=7)
        command = panel.get("command")
        if command is not None and np.linalg.norm(command) > 0:
            tip = route[0] + 1.6 * np.asarray(command) / np.linalg.norm(command)
            ax.annotate("", tip, route[0], zorder=5,
                        arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.4))
        walk = panel.get("walk")
        if walk is not None:
            walk = walk[np.isfinite(walk[:, 0])]
            ax.plot(walk[:, 0], walk[:, 1], color=WALK, linewidth=2, zorder=4)
            for column, marker in ((3, "x"), (4, "v")):
                hit = walk[walk[:, column] > 0]
                ax.plot(hit[:, 0], hit[:, 1], marker, color=BAD, markersize=7,
                        linestyle="none", zorder=6)
        ax.set_title(panel["title"], fontsize=8.5, color=INK, loc="left")
    handles = [
        Line2D([], [], color=PLAN, linewidth=2, label="planned path"),
        Line2D([], [], marker="o", color=INK, linestyle="none", label="start"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK,
               linestyle="none", label="waypoint"),
        Line2D([], [], marker=r"$\rightarrow$", color=INK, linestyle="none",
               markersize=11, label="commanded velocity"),
        Patch(facecolor="#b9b9b9", edgecolor=MUTED, label="box"),
        Line2D([], [], color=MUTED, linestyle="dotted", label="planner's margin"),
    ]
    if walked:
        handles[1:1] = [
            Line2D([], [], color=WALK, linewidth=2, label="walked path"),
            Line2D([], [], marker="x", color=BAD, linestyle="none", label="touching a box"),
            Line2D([], [], marker="v", color=BAD, linestyle="none", label="down"),
        ]
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left", y=1 - 0.12 / fig.get_figheight(), va="top")
    fig.legend(handles=handles, loc="upper left", ncol=9 if columns == 4 else 2 * columns, frameon=False, fontsize=8,
               labelcolor=INK, bbox_to_anchor=(0.0, 1 - 0.32 / fig.get_figheight()))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"Saved {path}")


def plot_run(folder, rows, name, title, count):
    """Plot the first ``count`` of ``rows`` (trial summaries) from ``folder``."""
    chosen = rows[:count]
    paths = load_paths(folder, [r["trial"] for r in chosen])
    panels = []
    for row in chosen:
        data = paths[row["trial"]]
        notes = [row["outcome"]] + ["touched"] * bool(row["touched"])
        panels.append({
            "title": f"#{row['trial']}: {', '.join(notes)}, {row['duration_s']:.0f} s",
            "boxes": data["boxes"], "route": data["route"], "walk": data["walk"],
            "waypoints": data["waypoints"][: int(data["count"])],
            "command": data["command"], "inflate": data["inflate"],
        })
    plot_trials(panels, Path(folder) / f"{name}.png", title)
