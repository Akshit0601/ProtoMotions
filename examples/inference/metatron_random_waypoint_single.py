"""One random waypoint trajectory, one env, a trace PNG at the end.

A cut-down metatron_random_waypoints.py: no metrics and no CSVs. It samples
one random path of NUM_WAYPOINTS waypoints and one speed, follows them with
metatron_waypoints_masked.py, and stops when the last waypoint is reached
or after EPISODE_SECONDS. Every other goal part (world/local streams, style,
velocity, ...) comes from metatron_waypoints_masked_config.py.

There is one speed, sampled from SPEED_RANGE. With SPEED_PROFILE on (the
default) it is slowed at turns every step (see below); the steering velocity
and the deadlines both use that per-step speed
(deadline = path distance / steering speed + DEADLINE_BUFFER).

Each step goes from the previous waypoint (or the start) by r * (cos a, sin a),
with r ~ U(RADIUS_RANGE) and a ~ U(ANGLE_RANGE_DEG) measured from the robot's +x
at reset. A step that would leave WORKSPACE is drawn again. SEED picks the path
(RW_SEED overrides it).

Run:
  RW_SEED=3 python protomotions/inference_agent.py --simulator newton \\
      --num-envs 1 --headless \\
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \\
      --inference-config examples/inference/metatron_random_waypoint_single.py
"""

import logging
import math
import os
import random
from dataclasses import dataclass

import numpy as np
import torch

from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_waypoints_masked import (
    MaskedWaypointControl,
    MaskedWaypointControlConfig,
)
from protomotions.utils.robot_heading import semantic_forward_xy

NUM_WAYPOINTS = 20
WORKSPACE = (-50.0, 50.0)  # m, robot frame at reset (only limits the sampled path)
MAX_REDRAWS = 1000  # draws per waypoint before giving up on staying in WORKSPACE
SPEED_RANGE = (1.0,2.5)  # m/s: sampled speed = steering velocity speed
RADIUS_RANGE = (1.0, 2.0)  # m between consecutive waypoints
ANGLE_RANGE_DEG = (10.0,50)
EPISODE_SECONDS = 90.0
# Heading goal of the waypoint being approached: True = face it from where the
# torso was when the robot started heading for it (set once per waypoint),
# False = the fixed direction of its path segment.
FACE_WAYPOINT = os.environ.get("RW_FACE_WAYPOINT", "1") == "1"
# Deadline of each waypoint = path distance / steering speed + DEADLINE_BUFFER
# (s). Applied to the world and local goals alike, so they stay in step.
DEADLINE_BUFFER = 1.5
# Turn-aware speed profile. Per step, the speed (steering and deadlines) is the
# minimum of:
#   the sampled speed;
#   braking toward the next waypoint: sqrt(v_corner^2 + 2 * BRAKE_DECEL * d),
#     v_corner = CORNER_SPEEDS at that waypoint's turn, d = distance to it;
#   after a waypoint: its corner speed, held until the torso faces the new
#     segment (within ALIGN_DEG), then rising at RAMP_ACCEL.
# The last waypoint has no turn (no slow-down for the goal).
SPEED_PROFILE = os.environ.get("RW_SPEED_PROFILE", "1") == "1"
# (turn deg, m/s), linear in between; None = the sampled speed (no slow-down),
# so turns up to 30 deg keep the current steering speed.
CORNER_SPEEDS = ((0.0, None), (30.0, None), (90.0, 1.0), (180.0, 1.0))
BRAKE_DECEL = 1.2  # m/s^2
RAMP_ACCEL = 1.0  # m/s^2
ALIGN_DEG = 20.0
MIN_SPEED = 0.3  # m/s
SEED = int(os.environ.get("RW_SEED", 0))
TRACE_PNG = os.environ.get("RW_TRACE", f"output/random_waypoint_single/seed_{SEED}.png")

log = logging.getLogger("metatron_random_waypoint_single")


def sample_path(seed):
    """(speed, waypoints): waypoints in the robot frame at reset (+x ahead, +y left)."""
    rng = random.Random(seed)
    speed = rng.uniform(*SPEED_RANGE)
    low, high = WORKSPACE
    x = y = 0.0
    points = []
    for k in range(NUM_WAYPOINTS):
        for _ in range(MAX_REDRAWS):
            r = rng.uniform(*RADIUS_RANGE)
            a = math.radians(rng.uniform(*ANGLE_RANGE_DEG))
            nx, ny = x + r * math.cos(a), y + r * math.sin(a)
            if low <= nx <= high and low <= ny <= high:
                break
        else:
            raise RuntimeError(
                f"waypoint {k + 1}: no step stays inside WORKSPACE {WORKSPACE} from "
                f"({x:.1f}, {y:.1f}); widen WORKSPACE or the angle range"
            )
        x, y = nx, ny
        points.append((x, y))
    return speed, tuple(points)


def turn_angles(points):
    """[N+1] turn in degrees at each path point (the start: from the robot's
    facing, +x); the last waypoint has no turn (0)."""
    pts = np.vstack([[0.0, 0.0], points])
    segment = np.diff(pts, axis=0)
    heading = np.arctan2(segment[:, 1], segment[:, 0])
    turns = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(np.concatenate([[0.0], heading]))))))
    return np.append(turns, 0.0)


def corner_speeds(speed, points):
    """[N+1] corner speed per path point: the turn there (the start: from the
    robot's facing, +x), through CORNER_SPEEDS (None = the sampled speed),
    capped at the sampled speed; the last waypoint has no turn."""
    turns = turn_angles(points)
    speeds = [speed if v is None else v for _, v in CORNER_SPEEDS]
    caps = np.interp(turns, [t for t, _ in CORNER_SPEEDS], speeds)
    return np.minimum(caps, speed)


@dataclass
class SingleRandomWaypointConfig(MaskedWaypointControlConfig):
    _target_: str = (
        "examples.inference.metatron_random_waypoint_single.SingleRandomWaypointControl"
    )


class SingleRandomWaypointControl(MaskedWaypointControl):
    """Saves the trace and exits once the path is done or time runs out."""

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        self.dt = float(inputs.dt)
        self.max_steps = int(round(EPISODE_SECONDS / self.dt))
        self.steps = 0
        add = self.state.add
        # Facing heading of the waypoint being approached, and that waypoint's
        # path index (set once per waypoint: at reset and on each arrival).
        self.face_heading = add("face_heading", (), torch.float, 0.0)
        self.face_index = add("face_index", (), torch.long, 1)
        if SPEED_PROFILE:
            speed = config.path_speed
            caps = corner_speeds(speed, config.parts.path.waypoints)
            const, add = self.state.constant, self.state.add
            self.top_speed = const("top_speed", torch.full((inputs.num_envs,), speed, device=inputs.device))
            # [E, N+1]: corner speed at path point k (0 = the start)
            self.corner_speed = const(
                "corner_speed",
                torch.tensor(caps, dtype=torch.float, device=inputs.device).expand(inputs.num_envs, -1).clone(),
            )
            self.ramp = add("ramp", (), torch.float, 0.0)
            self.last_index = add("last_index", (), torch.long, 1)
            self.turns = turn_angles(config.parts.path.waypoints).tolist()  # for the log
            self.speed_phase = None  # env 0's last logged phase (see _log_speed)

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self._latch_facing(env_ids)
        if SPEED_PROFILE:
            self.ramp[env_ids] = self.corner_speed[env_ids, 0]
            self.last_index[env_ids] = 1
            self.path_speed[env_ids] = self.ramp[env_ids].clamp_min(MIN_SPEED)

    def _update_speed(self):
        """Turn-aware speed (see SPEED_PROFILE), into path_speed, which the
        steering velocity and the deadlines both read."""
        rows, index = self.env_rows, self.path_index
        passed = index != self.last_index
        self.ramp.copy_(torch.where(passed, self.corner_speed[rows, index - 1], self.ramp))
        self.last_index.copy_(index)
        xy = self.body_pos[:, self.anchor, :2]
        a, b = self.path[rows, index - 1], self.path[rows, index]
        segment = b - a
        forward = semantic_forward_xy(self.body_rot[:, self.anchor], self.forward_axis, w_last=True)
        error = torch.atan2(forward[:, 1], forward[:, 0]) - torch.atan2(segment[:, 1], segment[:, 0])
        error = torch.atan2(torch.sin(error), torch.cos(error)).abs()
        aligned = (error < math.radians(ALIGN_DEG)) & ~self.recovering
        ramp = torch.minimum(self.ramp + RAMP_ACCEL * self.dt, self.top_speed)
        self.ramp.copy_(torch.where(aligned, ramp, self.ramp))
        corner = self.corner_speed[rows, index]
        brake = torch.sqrt(corner * corner + 2 * BRAKE_DECEL * (b - xy).norm(dim=-1))
        speed = torch.minimum(torch.minimum(self.top_speed, brake), self.ramp)
        self.path_speed.copy_(speed.clamp_min(MIN_SPEED))
        self._log_speed(brake[0], aligned[0], error[0])

    def _log_speed(self, brake, aligned, error):
        """Env 0: one log line each time the speed phase changes."""
        if bool(self.recovering[0]):
            phase = "recovering"
        else:
            top, ramp = float(self.top_speed[0]), float(self.ramp[0])
            if float(brake) < min(top, ramp) - 1e-3:
                phase = "braking"
            elif ramp < top - 1e-3:
                phase = "accelerating" if bool(aligned) else "turning"
            else:
                phase = "cruise"
        if phase == self.speed_phase:
            return
        self.speed_phase = phase
        k = int(self.path_index[0])
        speed = float(self.path_speed[0])
        if phase == "braking":
            message = (f"turn of {self.turns[k]:.0f} deg ahead at waypoint {k}: "
                       f"reducing speed (now {speed:.2f}, corner "
                       f"{float(self.corner_speed[0, k]):.2f} m/s)")
        elif phase == "turning":
            message = (f"turning now toward waypoint {k} ({math.degrees(float(error)):.0f} deg "
                       f"off the segment): holding {speed:.2f} m/s")
        elif phase == "accelerating":
            message = f"facing waypoint {k}'s segment: speeding up from {speed:.2f} m/s"
        elif phase == "cruise":
            message = f"full speed {speed:.2f} m/s toward waypoint {k}"
        else:
            message = "fallen: get-up recovery"
        log.warning("[speed] %s", message)

    def _slot_plan(self, selected):
        """Slot 0 (the waypoint being approached) faces that waypoint from
        where the torso was when the robot started heading for it (set once
        per waypoint, in _latch_facing). Later slots keep the segment heading,
        the bearing from the waypoint before them."""
        plan = super()._slot_plan(selected)
        if not FACE_WAYPOINT:
            return plan
        target, _, seconds, visible = plan[0]
        plan[0] = (target, self.face_heading[selected], seconds, visible)
        return plan

    def _latch_facing(self, env_ids):
        """Facing heading for the waypoint each of ``env_ids`` now approaches:
        the bearing from the torso to it, fixed until the next waypoint."""
        to_target = self.path[env_ids, self.path_index[env_ids]] - self.body_pos[env_ids, self.anchor, :2]
        self.face_heading[env_ids] = torch.atan2(to_target[:, 1], to_target[:, 0])
        self.face_index[env_ids] = self.path_index[env_ids]

    def advance(self, state):
        out = super().advance(state)  # moves path_index on arrival
        changed = (self.path_index != self.face_index).nonzero().squeeze(-1)
        if changed.numel():
            self._latch_facing(changed)
        if SPEED_PROFILE:
            self._update_speed()
        self.steps += 1
        done = bool(self._finished(slice(None)).all())
        if done or self.steps >= self.max_steps:
            if self.tracer is not None:
                self.tracer.save()
            log.warning(
                "[single] %s after %.1f s, trace: %s",
                "goal reached" if done else "timeout",
                self.steps * float(self.inputs.dt),
                TRACE_PNG,
            )
            os._exit(0)
        return out


def apply_inference_overrides(configs, args) -> None:
    if args.num_envs != 1:
        raise ValueError("metatron_random_waypoint_single runs one env: --num-envs 1")
    waypoints.apply_inference_overrides(configs, args, config_cls=SingleRandomWaypointConfig)
    parts = configs.env.control_components["masked_mimic"].parts
    if parts.scene.enabled:
        raise ValueError("scene boxes are not supported here (scene.enabled)")
    # One sampled speed: the steering velocity is set to it, and the deadlines
    # (path.speed) use it, so deadline = distance / steering speed + DEADLINE_BUFFER.
    speed, points = sample_path(SEED)
    parts.path.waypoints = points
    parts.path.frame = "robot"
    parts.path.speed = speed
    # Steering velocity = the sampled speed. With SPEED_PROFILE the speed
    # changes every step (path_speed), so the steering command must read it
    # from there (velocity.speed = None), else it would stay at full speed
    # through the turns while the deadlines slow down.
    parts.velocity.speed = None if SPEED_PROFILE else speed
    parts.world.time_shift = DEADLINE_BUFFER
    parts.local.time_shift = DEADLINE_BUFFER
    parts.trace.output = TRACE_PNG
    os.makedirs(os.path.dirname(TRACE_PNG) or ".", exist_ok=True)
    parts.validate()
    log.warning(
        "[single] seed %d, steering speed %.2f m/s (%s), %d waypoints, deadline buffer %.2f s",
        SEED, speed, "slowed at turns" if SPEED_PROFILE else "constant",
        len(points), DEADLINE_BUFFER,
    )
