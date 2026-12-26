"""Randomised waypoint-following benchmark: one random trial per env, many envs.

Builds on metatron_waypoints_masked.py and takes every goal part from
metatron_waypoints_masked_config.py (``GoalParts``), with two exceptions,
which are sampled per trial:

  - path speed (the deadline speed, ``parts.path.speed``)
  - steering velocity speed (``parts.velocity.speed``), set equal to the path speed

Everything else (world/local stream switches, style preset, velocity
on/off, arrive radius, ...) is the config's. ``style.preset="auto"`` is
resolved per env (run at speed >= 1.6 m/s, else walk), because each env has
its own speed.

Each trial (seeded by SEED + trial index, so a trial is the same whatever
the env count):
  1. speed ~ U(SPEED_RANGE)
  2. NUM_WAYPOINTS waypoints, each one = the previous one (or the start) +
     r * (cos a, sin a), r ~ U(RADIUS_RANGE), a ~ U(ANGLE_RANGE_DEG).
     ANGLE_MODE="absolute": a is measured from the robot's +x at reset;
     "relative": a is a turn from the previous step's direction.
     A step that would leave WORKSPACE is redrawn.
     Waypoints are in the robot frame at reset (+x ahead, +y left, (0,0) = start).

An env's trial ends at the first of:
  goal     the last waypoint is reached (torso within ARRIVE_RADIUS)
  stuck    the torso stays within STUCK_RADIUS of one spot for STUCK_ITERATIONS
           control steps (this includes lying fallen and failing to get up)
  timeout  EPISODE_SECONDS have elapsed (the episode limit)
Ended envs stop being measured. Once every env has ended, the results are
written and the process exits.

Measured per trial: outcome, waypoints reached, falls (get-up recovery
entries), cross-track error = torso XY distance to the straight segment
from the previous waypoint to the one being approached (standing steps
only), distance walked, and the torso trajectory (XY + heading).

Outputs, in $RW_OUT (default OUTPUT_DIR), for trials offset..offset+num_envs-1:
  trials_<offset>.csv        one row per trial: TRIAL_COLUMNS (outcome, waypoints
                             reached, falls, cross-track mean/rms/max, ...) and
                             the waypoints wp1_x, wp1_y, ..., wp10_y
  trajectories_<offset>.csv  one row per control step (TRAJ_CSV_STRIDE) per trial:
                             trial, step, time_s, x, y, heading, recovering,
                             target_waypoint, waypoints_reached, falls,
                             cross_track_error, distance_to_target
  traces/trial_<id>.png      top-down plot, same style as parts.trace (path_tracer.py)
All XY and headings are in the robot frame at reset (+x ahead, +y left,
(0, 0) = start), the same frame as the waypoints, so the two CSVs plot together.

Run one batch (or use scripts/random_waypoints_sweep.py for 1000 trials):
  RW_TRIAL_OFFSET=0 python protomotions/inference_agent.py --simulator newton \\
      --num-envs 100 --headless \\
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \\
      --inference-config examples/inference/metatron_random_waypoints.py

Newton puts each env in its own world, so robots never collide with each
other however far apart their paths go.
"""

import logging
import math
import os
import random

import numpy as np
from dataclasses import dataclass

import torch

from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_waypoints import RUN_SPEED_THRESHOLD, load_style_clip
from examples.inference.metatron_waypoints_masked import (
    MaskedWaypointControl,
    MaskedWaypointControlConfig,
)
from examples.inference.path_tracer import PathTracer
from protomotions.utils.robot_heading import semantic_forward_xy

# ------------------------------------------------------------ experiment
WORKSPACE = (-20.0, 20.0)  # m: every waypoint keeps x and y in this range (robot frame)
NUM_WAYPOINTS = 10
SPEED_RANGE = (0.5, 3.0)  # m/s: path speed = steering velocity speed
RADIUS_RANGE = (2.0, 3.0)  # m: distance from one waypoint to the next
ANGLE_RANGE_DEG = (10.0, 360.0)  # deg: direction of the step to the next waypoint
ANGLE_MODE = "absolute"  # absolute | relative (see the module doc)
MAX_REDRAWS = 1000  # draws per waypoint before giving up on staying in WORKSPACE

EPISODE_SECONDS = 90.0  # episode limit (30 m at 0.5 m/s takes 60 s)
STUCK_ITERATIONS = 250  # control steps (5 s at G1's 50 Hz) without leaving STUCK_RADIUS
STUCK_RADIUS = 0.25  # m

SEED = 0


def _range_override(name, default):
    """RW_SPEED_RANGE / RW_RADIUS_RANGE="low,high" (set by the sweep launcher)."""
    text = os.environ.get(name)
    if not text:
        return default
    low, high = (float(v) for v in text.split(","))
    if not 0 < low <= high:
        raise ValueError(f"{name} must be 'low,high' with 0 < low <= high")
    return (low, high)


SPEED_RANGE = _range_override("RW_SPEED_RANGE", SPEED_RANGE)
RADIUS_RANGE = _range_override("RW_RADIUS_RANGE", RADIUS_RANGE)
ANGLE_MODE = os.environ.get("RW_ANGLE_MODE") or ANGLE_MODE
if ANGLE_MODE not in ("absolute", "relative"):
    raise ValueError("RW_ANGLE_MODE must be absolute or relative")
_angle = os.environ.get("RW_ANGLE_RANGE")  # "low,high" deg; may be negative (relative turns)
if _angle:
    ANGLE_RANGE_DEG = tuple(float(v) for v in _angle.split(","))
    if len(ANGLE_RANGE_DEG) != 2 or ANGLE_RANGE_DEG[0] > ANGLE_RANGE_DEG[1]:
        raise ValueError("RW_ANGLE_RANGE must be 'low,high' degrees with low <= high")
OUTPUT_DIR = "output/random_waypoints"
SAVE_TRACE_PNG = True  # one PNG per trial (matplotlib, ~0.3 s each at the end)
# Trajectory CSV row every N control steps (1 = every step at 50 Hz; ~4500
# rows for a 90 s trial, ~70 bytes each).
TRAJ_CSV_STRIDE = 1

# Turn-aware speed profile (off = constant trial speed). Per step, the
# commanded speed (velocity token and deadlines) is the minimum of:
#   the trial speed;
#   braking toward the next waypoint: sqrt(v_corner^2 + 2 * BRAKE_DECEL * d),
#     v_corner = CORNER_SPEEDS at that waypoint's turn, d = distance to it;
#   after a waypoint: its corner speed, held until the torso faces the new
#     segment (within ALIGN_DEG), then rising at RAMP_ACCEL.
# The last waypoint has no turn (no slow-down for the goal).
SPEED_PROFILE = False  # RW_SPEED_PROFILE=1 / 0 overrides
CORNER_SPEEDS = ((0.0, 3.0), (30.0, 3.0), (90.0, 1.5), (180.0, 1.0))  # (turn deg, m/s), linear
BRAKE_DECEL = 1.2  # m/s^2
RAMP_ACCEL = 1.0  # m/s^2
ALIGN_DEG = 20.0
MIN_SPEED = 0.3  # m/s
if os.environ.get("RW_SPEED_PROFILE"):
    SPEED_PROFILE = os.environ["RW_SPEED_PROFILE"] == "1"
# -----------------------------------------------------------------------

OUTCOMES = ("running", "goal", "stuck", "timeout")
# Per-step values kept in rw_traj (the trajectory CSV adds trial, step, time
# and recovering). target_waypoint = the 1-based waypoint being approached;
# cross_track_error is empty on steps it is not measured (fallen or done).
TRAJ_COLUMNS = (
    "x", "y", "heading", "target_waypoint", "waypoints_reached", "falls",
    "cross_track_error", "distance_to_target", "cmd_speed",
)
TRIAL_COLUMNS = (
    "trial", "seed", "speed", "style", "profile", "path_length", "outcome", "duration_s",
    "waypoints_reached", "num_waypoints", "falls", "cross_track_mean",
    "cross_track_rms", "cross_track_max", "walked_m", "final_goal_distance", "trace",
)
STYLE_FIELDS = (
    "style_pose_samples",
    "style_velocity_samples",
    "style_condition_masks",
    "style_frame_masks",
)

log = logging.getLogger("metatron_random_waypoints")


def sample_trial(trial: int):
    """(speed, waypoints) of one trial, waypoints in the robot frame at reset."""
    rng = random.Random(SEED * 1_000_003 + trial)
    speed = rng.uniform(*SPEED_RANGE)
    low, high = WORKSPACE
    x = y = direction = 0.0
    points = []
    for _ in range(NUM_WAYPOINTS):
        for _ in range(MAX_REDRAWS):
            radius = rng.uniform(*RADIUS_RANGE)
            angle = math.radians(rng.uniform(*ANGLE_RANGE_DEG))
            step = angle if ANGLE_MODE == "absolute" else direction + angle
            nx, ny = x + radius * math.cos(step), y + radius * math.sin(step)
            if low <= nx <= high and low <= ny <= high:
                break
        else:
            raise RuntimeError(f"trial {trial}: no waypoint inside WORKSPACE")
        x, y, direction = nx, ny, step
        points.append((x, y))
    return speed, tuple(points)


def _corner_speeds(speed, points):
    """[N+1] corner speed per path point: the turn there (the start: from the
    robot's facing), through CORNER_SPEEDS, capped at the trial speed; the
    last waypoint has no turn."""
    pts = np.vstack([[0.0, 0.0], points])
    segment = np.diff(pts, axis=0)
    heading = np.arctan2(segment[:, 1], segment[:, 0])
    turns = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(np.concatenate([[0.0], heading]))))))
    turns = np.append(turns, 0.0)
    caps = np.interp(turns, [t for t, _ in CORNER_SPEEDS], [v for _, v in CORNER_SPEEDS])
    return np.minimum(caps, speed)


def _path_length(points):
    return sum(math.dist(a, b) for a, b in zip([(0.0, 0.0)] + list(points), points))


class _TrialTracer(PathTracer):
    """PathTracer with the trial's speed and outcome in the title."""

    def __init__(self, info, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = info

    def _summary(self):
        return super()._summary() + "\n" + self.info


@dataclass
class RandomWaypointControlConfig(MaskedWaypointControlConfig):
    _target_: str = "examples.inference.metatron_random_waypoints.RandomWaypointControl"


class RandomWaypointControl(MaskedWaypointControl):
    """One random trial per env; per-env speed, path, metrics and termination."""

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        device, num_envs = inputs.device, inputs.num_envs
        self.offset = int(os.environ.get("RW_TRIAL_OFFSET", 0))
        self.out_dir = os.environ.get("RW_OUT", OUTPUT_DIR)
        self.trials = [sample_trial(self.offset + i) for i in range(num_envs)]
        const = self.state.constant
        self.trial_speed = const(
            "trial_speed", torch.tensor([s for s, _ in self.trials], device=device)
        )
        self.trial_local = const(
            "trial_local", torch.tensor([p for _, p in self.trials], device=device)
        )
        self.dt = float(inputs.dt)
        self.max_steps = int(round(EPISODE_SECONDS / self.dt))

        # Per-env auto style: both clips, chosen per row in _pack_style.
        self.style_sets = None
        if config.parts.style.preset == "auto":
            self.style_sets = {}
            for name in ("walk", "run"):
                clip, dt = load_style_clip(name, self.anchor)
                clip = {
                    key: const(f"rw_style_{name}_{key}", value.to(device))
                    for key, value in clip.items()
                }
                span = max(clip["gts"].shape[0] * dt - waypoints.STYLE_OFFSETS[-1] - dt, dt)
                self.style_sets[name] = (clip, dt, span)
            self.style_run = const("rw_style_run", self.trial_speed >= RUN_SPEED_THRESHOLD)

        add = self.state.add
        self.rw_done = add("rw_done", (), torch.bool, False)
        self.rw_outcome = add("rw_outcome", (), torch.long, 0)
        self.rw_steps = add("rw_steps", (), torch.long, 0)
        self.rw_falls = add("rw_falls", (), torch.long, 0)
        self.rw_was_recovering = add("rw_was_recovering", (), torch.bool, False)
        self.rw_reached = add("rw_reached", (), torch.long, 0)
        self.rw_xte_sum = add("rw_xte_sum", (), torch.float, 0.0)
        self.rw_xte_sq = add("rw_xte_sq", (), torch.float, 0.0)
        self.rw_xte_max = add("rw_xte_max", (), torch.float, 0.0)
        self.rw_xte_count = add("rw_xte_count", (), torch.long, 0)
        self.rw_walked = add("rw_walked", (), torch.float, 0.0)
        self.rw_prev_xy = add("rw_prev_xy", (2,), torch.float, 0.0)
        self.rw_still_xy = add("rw_still_xy", (2,), torch.float, 0.0)
        self.rw_still = add("rw_still", (), torch.long, 0)
        # Start XY + forward XY at reset: converts the trace to the robot frame.
        self.rw_frame = add("rw_frame", (4,), torch.float, 0.0)
        # Every control step: TRAJ_COLUMNS (x, y, heading in world; converted
        # to the robot frame when written) and recovering.
        self.rw_traj = add("rw_traj", (self.max_steps + 1, len(TRAJ_COLUMNS)), torch.float, 0.0)
        self.rw_traj_recovering = add(
            "rw_traj_recovering", (self.max_steps + 1,), torch.bool, False
        )
        if SPEED_PROFILE:
            self.corner_speed = const(
                "corner_speed",
                torch.tensor(np.array([_corner_speeds(s, p) for s, p in self.trials]),
                             dtype=torch.float, device=device),
            )  # [E, N+1]: corner speed at path point k (0 = the start)
            self.rw_ramp = add("rw_ramp", (), torch.float, 0.0)
            self.rw_last_index = add("rw_last_index", (), torch.long, 1)
        self._written = False
        log.warning(
            "[random] speed profile: %s", "turn-aware " + str(CORNER_SPEEDS) if SPEED_PROFILE
            else "constant trial speed")
        log.warning(
            "[random] trials %d-%d, episode limit %.0f s, stuck = %d steps (%.1f s) "
            "within %.2f m, style %s",
            self.offset, self.offset + num_envs - 1, EPISODE_SECONDS,
            STUCK_ITERATIONS, STUCK_ITERATIONS * self.dt, STUCK_RADIUS,
            "auto per env" if self.style_sets else self.style_name,
        )

    # ----------------------------------------------------------------- path

    def _set_path(self, env_ids):
        """This env's sampled waypoints, in the robot frame at its current pose."""
        start = self.body_pos[env_ids, self.anchor, :2]
        forward = semantic_forward_xy(
            self.body_rot[env_ids, self.anchor], self.forward_axis, w_last=True
        )
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        local = self.trial_local[env_ids]
        world = start[:, None] + local[..., 0:1] * forward[:, None] + local[..., 1:2] * left[:, None]
        self.path[env_ids, 0] = start
        self.path[env_ids, 1:] = world
        self.path_index[env_ids] = 1
        self.rw_frame[env_ids] = torch.cat((start, forward), dim=-1)

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self.path_speed[env_ids] = self.trial_speed[env_ids]
        xy = self.body_pos[env_ids, self.anchor, :2]
        self.rw_prev_xy[env_ids] = xy
        self.rw_still_xy[env_ids] = xy
        if SPEED_PROFILE:
            self.rw_ramp[env_ids] = self.corner_speed[env_ids, 0]
            self.rw_last_index[env_ids] = 1
            self.path_speed[env_ids] = self.rw_ramp[env_ids].clamp_min(MIN_SPEED)

    # ---------------------------------------------------------------- style

    def _pack_prompt(self, env_ids=None):
        # Bypass the attribute guard: a row index is not per-env state.
        self.__dict__["_rows"] = slice(None) if env_ids is None else env_ids
        return super()._pack_prompt(env_ids)

    def _pack_style(self, packed, clock, recovering):
        if self.style_sets is None:
            return super()._pack_style(packed, clock, recovering)
        packs = {}
        for name, (clip, dt, span) in self.style_sets.items():
            self.style_clip, self.style_dt, self.style_span = clip, dt, span
            super()._pack_style(packed, clock, recovering)
            packs[name] = [getattr(packed, f) for f in STYLE_FIELDS]
        run = self.style_run[self._rows]
        for field, walk_value, run_value in zip(STYLE_FIELDS, packs["walk"], packs["run"]):
            mask = run.view(-1, *([1] * (walk_value.ndim - 1)))
            setattr(packed, field, torch.where(mask, run_value, walk_value))

    # -------------------------------------------------------------- metrics

    def advance(self, state):
        logging_out = super().advance(state)  # updates recovering and path_index
        if SPEED_PROFILE:
            self._update_speed()
        self._track()
        return logging_out

    def _update_speed(self):
        """Turn-aware commanded speed (see SPEED_PROFILE), into path_speed."""
        rows, index = self.env_rows, self.path_index
        passed = index != self.rw_last_index
        self.rw_ramp.copy_(torch.where(passed, self.corner_speed[rows, index - 1], self.rw_ramp))
        self.rw_last_index.copy_(index)
        xy = self.body_pos[:, self.anchor, :2]
        a, b = self.path[rows, index - 1], self.path[rows, index]
        segment = b - a
        forward = semantic_forward_xy(
            self.body_rot[:, self.anchor], self.forward_axis, w_last=True
        )
        error = torch.atan2(forward[:, 1], forward[:, 0]) - torch.atan2(segment[:, 1], segment[:, 0])
        error = torch.atan2(torch.sin(error), torch.cos(error)).abs()
        aligned = (error < math.radians(ALIGN_DEG)) & ~self.recovering
        ramp = torch.minimum(self.rw_ramp + RAMP_ACCEL * self.dt, self.trial_speed)
        self.rw_ramp.copy_(torch.where(aligned, ramp, self.rw_ramp))
        corner = self.corner_speed[rows, index]
        brake = torch.sqrt(corner * corner + 2 * BRAKE_DECEL * (b - xy).norm(dim=-1))
        speed = torch.minimum(torch.minimum(self.trial_speed, brake), self.rw_ramp)
        self.path_speed.copy_(speed.clamp_min(MIN_SPEED))

    def _track(self):
        live = ~self.rw_done
        rows = self.env_rows
        xy = self.body_pos[:, self.anchor, :2]
        recovering = self.recovering
        forward = semantic_forward_xy(
            self.body_rot[:, self.anchor], self.forward_axis, w_last=True
        )
        heading = torch.atan2(forward[:, 1], forward[:, 0])

        self.rw_falls += (live & recovering & ~self.rw_was_recovering).long()
        self.rw_was_recovering.copy_(recovering)
        self.rw_walked += torch.where(live, (xy - self.rw_prev_xy).norm(dim=-1), 0.0)
        self.rw_prev_xy.copy_(xy)

        finished = self._finished(slice(None))
        index = self.path_index
        a, b = self.path[rows, index - 1], self.path[rows, index]
        segment = b - a
        t = ((xy - a) * segment).sum(-1) / (segment * segment).sum(-1).clamp_min(1e-9)
        error = (a + t.clamp(0, 1)[:, None] * segment - xy).norm(dim=-1)
        use = live & ~recovering & ~finished
        self.rw_xte_sum += torch.where(use, error, 0.0)
        self.rw_xte_sq += torch.where(use, error * error, 0.0)
        self.rw_xte_max.copy_(torch.where(use, torch.maximum(self.rw_xte_max, error), self.rw_xte_max))
        self.rw_xte_count += use.long()
        self.rw_reached.copy_(
            torch.where(live, torch.maximum(self.rw_reached, index - 1 + finished.long()), self.rw_reached)
        )

        reached = index - 1 + finished.long()
        step = self.rw_steps.clamp_max(self.max_steps)
        row = torch.stack(
            (
                xy[:, 0], xy[:, 1], heading, index.float(), reached.float(),
                self.rw_falls.float(), torch.where(use, error, float("nan")),
                (b - xy).norm(dim=-1), self.path_speed,
            ),
            dim=-1,
        )
        self.rw_traj[rows[live], step[live]] = row[live]
        self.rw_traj_recovering[rows[live], step[live]] = recovering[live]

        moved = (xy - self.rw_still_xy).norm(dim=-1) > STUCK_RADIUS
        self.rw_still_xy[moved] = xy[moved]
        self.rw_still.copy_(torch.where(moved, 0, self.rw_still + 1))
        self.rw_steps += live.long()

        goal = live & finished
        stuck = live & ~goal & (self.rw_still >= STUCK_ITERATIONS)
        timeout = live & ~goal & ~stuck & (self.rw_steps >= self.max_steps)
        for code, ended in ((1, goal), (2, stuck), (3, timeout)):
            self.rw_outcome[ended] = code
        self.rw_done |= goal | stuck | timeout
        if bool(self.rw_done.all()):
            self._write()
            os._exit(0)

    # -------------------------------------------------------------- results

    def _write(self):
        if self._written:
            return
        self._written = True
        import csv

        import numpy as np

        os.makedirs(self.out_dir, exist_ok=True)
        tag = f"{self.offset:05d}"
        steps = self.rw_steps.cpu().numpy()
        lengths = np.minimum(steps, self.max_steps + 1)  # rows 0..steps-1 are written
        frame = self.rw_frame.cpu().numpy()
        traj = self.rw_traj.cpu().numpy()
        # World -> robot frame at reset (x ahead, y left, (0, 0) = start).
        rel = traj[..., :2] - frame[:, None, :2]
        fx, fy = frame[:, None, 2], frame[:, None, 3]
        traj[..., 0], traj[..., 1] = (
            rel[..., 0] * fx + rel[..., 1] * fy,
            -rel[..., 0] * fy + rel[..., 1] * fx,
        )
        traj[..., 2] = np.angle(np.exp(1j * (traj[..., 2] - np.arctan2(fy, fx))))
        recovering = self.rw_traj_recovering.cpu().numpy()
        goal_distance = (
            (self.path[:, -1] - self.body_pos[:, self.anchor, :2]).norm(dim=-1).cpu().tolist()
        )
        stats = {
            k: getattr(self, f"rw_{k}").cpu().tolist()
            for k in ("outcome", "falls", "reached", "xte_sum", "xte_sq", "xte_max",
                      "xte_count", "walked")
        }

        waypoint_columns = [f"wp{i}_{a}" for i in range(1, NUM_WAYPOINTS + 1) for a in "xy"]
        with open(os.path.join(self.out_dir, f"trials_{tag}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(TRIAL_COLUMNS + tuple(waypoint_columns))
            outcomes = []
            for e, (speed, points) in enumerate(self.trials):
                trial = self.offset + e
                count = max(stats["xte_count"][e], 1)
                outcome = OUTCOMES[stats["outcome"][e]]
                outcomes.append(outcome)
                trace = None
                if SAVE_TRACE_PNG:
                    trace = os.path.join(self.out_dir, "traces", f"trial_{trial:05d}.png")
                    self._save_trace(trace, e, speed, points, outcome, traj, recovering, lengths)
                style = self.style_name
                if self.style_sets:
                    style = "run" if speed >= RUN_SPEED_THRESHOLD else "walk"
                writer.writerow([
                    trial, SEED, f"{speed:.4f}", style, "turn" if SPEED_PROFILE else "constant",
                    f"{_path_length(points):.4f}",
                    outcome, f"{int(steps[e]) * self.dt:.3f}", int(stats["reached"][e]),
                    len(points), int(stats["falls"][e]),
                    f"{stats['xte_sum'][e] / count:.4f}",
                    f"{math.sqrt(stats['xte_sq'][e] / count):.4f}",
                    f"{stats['xte_max'][e]:.4f}", f"{stats['walked'][e]:.3f}",
                    f"{goal_distance[e]:.4f}", trace or "",
                    *(f"{v:.4f}" for p in points for v in p),
                ])

        stride = max(1, TRAJ_CSV_STRIDE)
        with open(os.path.join(self.out_dir, f"trajectories_{tag}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("trial", "step", "time_s") + TRAJ_COLUMNS[:3] + ("recovering",)
                            + TRAJ_COLUMNS[3:])
            for e in range(len(self.trials)):
                trial = self.offset + e
                for k in range(0, int(lengths[e]), stride):
                    x, y, h, target, reached, falls, xte, dist, cmd = traj[e, k].tolist()
                    writer.writerow((
                        trial, k, f"{k * self.dt:.3f}", f"{x:.4f}", f"{y:.4f}", f"{h:.4f}",
                        int(recovering[e, k]), int(target), int(reached), int(falls),
                        "" if math.isnan(xte) else f"{xte:.4f}", f"{dist:.4f}", f"{cmd:.3f}",
                    ))
        log.warning(
            "[random] wrote %d trials to %s (goal %d, stuck %d, timeout %d, running %d)",
            len(outcomes), self.out_dir,
            *(outcomes.count(o) for o in ("goal", "stuck", "timeout", "running")),
        )

    def _save_trace(self, path, e, speed, points, outcome, traj, recovering, lengths):
        trace = self.config.parts.trace
        n = int(lengths[e])
        info = f"trial {self.offset + e}: speed {speed:.2f} m/s, outcome {outcome}"
        tracer = _TrialTracer(info, path, self.dt, 1e9, trace.arrow_every_seconds)
        tracer.start((0.0, 0.0), points, self.config.arrive_radius)
        tracer.xy = [tuple(p) for p in traj[e, :n, :2].tolist()]
        tracer.heading = traj[e, :n, 2].tolist()
        tracer.recovering = recovering[e, :n].tolist()
        tracer.reached = int(self.rw_reached[e])
        tracer.finished = outcome == "goal"
        tracer.save()

    def close(self):
        self._write()  # partial results (outcome "running") if stopped early
        super().close()


def apply_inference_overrides(configs, args) -> None:
    waypoints.apply_inference_overrides(configs, args, config_cls=RandomWaypointControlConfig)
    parts = configs.env.control_components["masked_mimic"].parts
    if parts.scene.enabled:
        raise ValueError("random waypoints: scene boxes are not supported (scene.enabled)")
    # Only the speeds and the path change; the rest is the config's.
    # The path and speed here are placeholders: each env replaces them with
    # its own trial in reset_rows (num_points must match NUM_WAYPOINTS).
    offset = int(os.environ.get("RW_TRIAL_OFFSET", 0))
    parts.path.waypoints = sample_trial(offset)[1]
    parts.path.frame = "robot"
    parts.path.speed = SPEED_RANGE[1]
    if parts.velocity.enabled:
        parts.velocity.speed = None  # follow each env's path speed
    parts.trace.output = None  # per-trial traces are written by this file
    parts.validate()
