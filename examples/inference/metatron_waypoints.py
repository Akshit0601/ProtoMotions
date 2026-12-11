"""Metatron v1 waypoint path following: sparse torso XY waypoints, no velocity command.

A path is a short list of XY waypoints. At every control step the next few
waypoints (up to the 5 slots of the goal canvas) go into the world target
stream as torso goals:

  - position: XY, plus standing torso height (UPRIGHT=1; UPRIGHT=0 = XY only)
  - rotation: heading only, facing along the path segment that ends there
    (FACE_PATH=0 drops it and lets the policy choose its facing)
  - deadline: now + (distance along the path to that waypoint) / PATH_SPEED

No other body is constrained. To keep the motion to plain walking/running, the
style token shows 5 frames of a walking or running clip (STYLE), sliding with
the clock as the training sampler's window does; the policy fills in the gait
in that style. A waypoint counts as
reached when the torso is within ARRIVE_RADIUS of it in XY, and the window then
slides to the next one. Deadlines are recomputed every step from the robot's
current position, so the implied speed stays PATH_SPEED even if the robot lags.
After the last waypoint the robot holds there (LOOP=1 cycles back to the start).
Waypoints farther than LOOKAHEAD_S seconds away are hidden; the next one
is always shown. Falls trigger the built-in get-up recovery, and the path then
continues.

Run (visible window):
  python protomotions/inference_agent.py --simulator mujoco --num-envs 1 \
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \
      --inference-config examples/inference/metatron_waypoints.py

  WAYPOINTS="3,0;3,3;0,3;0,0" LOOP=1 PATH_SPEED=1.2 python protomotions/inference_agent.py ...

Env vars (defaults):
  WAYPOINTS          "x,y;x,y;..." in meters (an S-shaped path, see DEFAULT_WAYPOINTS)
  PATH_FRAME         robot | world  (robot: +x = the robot's facing at reset, +y = its left,
                     origin = its torso at reset; world: absolute world XY)
  PATH_SPEED         1.0   m/s along the path (capped at 5.0)
  ARRIVE_RADIUS      0.4   m
  VISIBLE_WAYPOINTS  5     waypoints shown at once (1 = only the next one)
  LOOKAHEAD_S        6.0   s; farther waypoints stay hidden until they come closer
  FACE_PATH          1     heading goal along each segment (0 = position only)
  PATH_VELOCITY      0     1 = also send the velocity command toward the next waypoint
  LOOP               0     1 = after the last waypoint return to the start and repeat
  STYLE              auto  walk | run | auto | off: the style token shows 5 frames of a walking
                     or running clip (STYLE_PRESETS) sliding over time, so the policy
                     locomotes in that gait. auto = run at PATH_SPEED >= 1.6, else walk
  STYLE_VELOCITY     1     include the clip's body velocities (they carry its speed)
  UPRIGHT            1     waypoint goals also pin the torso at standing height (XY+Z)
  STAND_START        1     reset into the default standing pose (0 = motion-clip pose)
  LOCK_CAMERA        1     Newton only: locked chase camera
  RECORD_S           0     with --headless: log the robot for this many seconds to
                     output/renderings/metatron_waypoints-<time>.npz and exit; render it with
                     scripts/render_state_log_mujoco.py <file.npz> (draws the waypoints)

Record a video (headless):
  RECORD_S=40 python protomotions/inference_agent.py --simulator mujoco --num-envs 1 --headless \
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \
      --inference-config examples/inference/metatron_waypoints.py
  python scripts/render_state_log_mujoco.py output/renderings/metatron_waypoints-<time>.npz

Keys (visible window):
  N       restart the path from the robot's current pose (robot frame)
  C / Z   path speed +/- 0.1 m/s
  plus the simulator keys (R reset, M markers, O switch robot, L record, Q quit)

Markers: small blue spheres on the ground = every waypoint; green spheres at
torso height = the waypoints currently shown to the policy.
"""

import logging
import math
import os
from dataclasses import dataclass, fields
from typing import Tuple

import torch

from protomotions.envs.control.masked_mimic_tasks.controller import (
    GetupRecoveryConfig,
    MaskedMimicTaskControl,
    MaskedMimicTaskControlConfig,
    configure_masked_mimic_task,
)
from protomotions.envs.control.masked_mimic_tasks.goals import BodyGoal, pack_goals
from protomotions.envs.obs.masked_mimic import (
    apply_style_condition_masks,
    compute_style_pose_samples,
    compute_style_velocity_samples,
)
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.utils.robot_heading import (
    heading_to_quat_for_forward_axis,
    semantic_forward_xy,
)

log = logging.getLogger("metatron_waypoints")

# Robot frame: +x ahead of the robot at reset, +y to its left (meters).
DEFAULT_WAYPOINTS = ((2.0, 0.0), (4.0, 1.5), (5.0, 4.0), (3.5, 6.0), (1.0, 6.5))

# Style sources: (motion file, clip-name prefix, torso speed band in m/s). The
# longest stretch of the clip whose torso speed stays in the band is used.
STYLE_PRESETS = {
    # ~14.5 s of steady walking at ~0.86 m/s
    "walk": ("data/motion_for_trackers/g1_random_subset_tiny.pt", "rub071_0027_circle_walk", (0.5, 1.4)),
    # ~2.6 s of running at ~2.2 m/s
    "run": ("data/motion_for_trackers/g1_random_subset_tiny.pt", "Female1Running", (1.5, 4.0)),
}
# Seconds ahead of the clip phase each style frame samples (training draws
# rand()^2 * 2 s per episode: biased toward the near future).
STYLE_OFFSETS = (0.0, 0.1, 0.3, 0.6, 1.0)
RUN_SPEED_THRESHOLD = 1.6  # STYLE=auto: run style at or above this PATH_SPEED
HIDDEN_Z = -1000.0  # marker height that hides it below the ground


def load_style_clip(name, anchor):
    """Anchor-speed-banded stretch of a preset clip: dict of [T, 33, *] tensors + dt."""
    path, prefix, (low, high) = STYLE_PRESETS[name]
    data = torch.load(path, weights_only=False, map_location="cpu")
    index = next(
        i for i, f in enumerate(data["motion_files"]) if f.startswith(prefix)
    )
    start = int(data["length_starts"][index])
    frames = int(data["motion_num_frames"][index])
    clip = {k: data[k][start : start + frames] for k in ("gts", "grs", "gvs", "gavs")}
    speed = clip["gvs"][:, anchor, :2].norm(dim=-1)
    ok = ((speed >= low) & (speed <= high)).tolist() + [False]
    best, begin = (0, 0), None
    for k, inside in enumerate(ok):
        if inside and begin is None:
            begin = k
        if not inside and begin is not None:
            best = max(best, (begin, k), key=lambda r: r[1] - r[0])
            begin = None
    clip = {k: v[best[0] : best[1]] for k, v in clip.items()}
    dt = float(data["motion_dt"][index])
    log.warning(
        "style '%s': %s frames %d-%d (%.1f s, torso speed %.2f m/s)",
        name, data["motion_files"][index], best[0], best[1],
        (best[1] - best[0]) * dt, float(speed[best[0] : best[1]].mean()),
    )
    return clip, dt


def parse_waypoints(text: str) -> Tuple[Tuple[float, float], ...]:
    """'x,y;x,y;...' -> ((x, y), ...)."""
    points = []
    for item in text.replace(" ", "").strip(";").split(";"):
        x, y = item.split(",")
        points.append((float(x), float(y)))
    return tuple(points)


@dataclass
class WaypointPathControlConfig(MaskedMimicTaskControlConfig):
    """Waypoint path on top of the stock Metatron task controller (see module doc)."""

    _target_: str = "examples.inference.metatron_waypoints.WaypointPathControl"
    waypoints: Tuple[Tuple[float, float], ...] = DEFAULT_WAYPOINTS
    path_frame: str = "robot"
    path_speed: float = 1.0
    arrive_radius: float = 0.4
    visible_waypoints: int = 5
    max_lookahead_seconds: float = 6.0
    face_path: bool = True
    use_velocity: bool = False
    loop: bool = False
    style: str = "auto"  # walk | run | auto | off
    style_velocity: bool = True  # include the clip's body velocities in the style token
    upright: bool = True  # waypoint goals also pin the torso at standing height

    def resolved_style(self):
        if self.style == "auto":
            return "run" if self.path_speed >= RUN_SPEED_THRESHOLD else "walk"
        return self.style

    def validate(self):
        super().validate()
        if self.style not in ("walk", "run", "auto", "off"):
            raise ValueError("style must be walk, run, auto or off")
        if self.style != "off" and self.canvas.style_frames != len(STYLE_OFFSETS):
            raise ValueError(
                f"style needs a model trained with {len(STYLE_OFFSETS)} style frames"
            )
        if len(self.waypoints) < 1 or not all(
            len(p) == 2 and all(math.isfinite(v) for v in p) for p in self.waypoints
        ):
            raise ValueError("Waypoints must be a non-empty list of finite (x, y)")
        if self.path_frame not in ("robot", "world"):
            raise ValueError("path_frame must be 'robot' or 'world'")
        if not (0 < self.path_speed <= MaskedMimicTaskControl.MAX_SPEED):
            raise ValueError("path_speed must be in (0, 5] m/s")
        if self.arrive_radius <= 0 or self.max_lookahead_seconds <= 0:
            raise ValueError("arrive_radius and max_lookahead_seconds must be positive")
        if self.visible_waypoints < 1:
            raise ValueError("visible_waypoints must be at least 1")
        if self.use_velocity and not self.canvas.has_velocity_command:
            raise ValueError("use_velocity needs a model trained with velocity commands")
        if not self.canvas.anchor_pose_submasking:
            raise ValueError("XY-only waypoints need anchor_pose_submasking")


class WaypointPathControl(MaskedMimicTaskControl):
    """Packs the next few path waypoints as timed torso XY (+ heading) goals."""

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        self.num_points = len(config.waypoints) + 1  # index 0 = the start point
        self.last = self.num_points - 1
        add = self.state.add
        # World XY of [start, waypoint 1, ..., waypoint N] per env.
        self.path = add("path", (self.num_points, 2), torch.float, 0.0)
        # Index into ``path`` of the waypoint currently being approached.
        self.path_index = add("path_index", (), torch.long, 1)
        self.path_speed = add("path_speed", (), torch.float, config.path_speed)
        self.path_local = self.state.constant(
            "path_local",
            torch.tensor(config.waypoints, dtype=torch.float, device=inputs.device),
        )
        self.num_slots = min(
            config.canvas.num_masked_future_steps, config.visible_waypoints
        )
        self.env_rows = self.state.constant(
            "env_rows", torch.arange(inputs.num_envs, device=inputs.device)
        )
        self.style_name = config.resolved_style()
        if self.style_name != "off":
            clip, dt = load_style_clip(self.style_name, self.anchor)
            self.style_dt = dt
            self.style_clip = {
                key: self.state.constant(f"style_{key}", value.to(inputs.device))
                for key, value in clip.items()
            }
            self.style_offsets = self.state.constant(
                "style_offsets", torch.tensor(STYLE_OFFSETS, device=inputs.device)
            )
            self.style_body_ids = self.state.constant(
                "style_body_ids", torch.tensor(self.body_ids, device=inputs.device)
            )
            # Clock period over which the style window slides through the clip.
            self.style_span = max(clip["gts"].shape[0] * dt - STYLE_OFFSETS[-1] - dt, dt)
        self.record_seconds = (
            float(os.environ.get("RECORD_S", 0)) if inputs.headless else 0.0
        )
        self._log = {k: [] for k in (
            "root_pos", "root_rot_xyzw", "dof_pos", "body_pos",
            "torso_xy_all", "recovering_all", "path_index_all",
        )}
        self._path_keys = {}
        if not inputs.headless:
            bindings = inputs.ui.scope("waypoint_path")
            for key, label in (
                ("N", "Restart the waypoint path from the current pose"),
                ("C", "Path speed +0.1 m/s"),
                ("Z", "Path speed -0.1 m/s"),
            ):
                self._path_keys[key] = bindings.register(key, key, label)

    def _active_env(self):
        return 0 if self.inputs.headless else int(self.inputs.ui.active_env_id)

    def _wrap(self, index):
        """Path index -> (valid index, visible): wraps when looping, else
        clamps at the last waypoint (hidden past it)."""
        if self.config.loop:
            return index % self.num_points, torch.ones_like(index, dtype=torch.bool)
        return index.clamp_max(self.last), index <= self.last

    # ----------------------------------------------------------------- path

    def _set_path(self, env_ids):
        """Anchor the path at the robot's current torso pose (robot frame)."""
        start = self.body_pos[env_ids, self.anchor, :2]
        local = self.path_local
        if self.config.path_frame == "world":
            world = local.unsqueeze(0).expand(len(env_ids), -1, -1)
        else:
            forward = semantic_forward_xy(
                self.body_rot[env_ids, self.anchor], self.forward_axis, w_last=True
            )
            left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
            world = (
                start[:, None]
                + local[None, :, 0:1] * forward[:, None]
                + local[None, :, 1:2] * left[:, None]
            )
        self.path[env_ids, 0] = start
        self.path[env_ids, 1:] = world
        self.path_index[env_ids] = 1

    def _finished(self, selected):
        """Non-looping path whose last waypoint is reached."""
        if self.config.loop:
            return torch.zeros_like(self.recovering[selected])
        target = self.path[selected, -1]
        near = (target - self.body_pos[selected, self.anchor, :2]).norm(dim=-1)
        return (self.path_index[selected] == self.last) & (near < self.config.arrive_radius)

    def _slot_plan(self, selected):
        """Per slot: (world XY [n,2], segment heading [n], seconds ahead [n], visible [n])."""
        path = self.path[selected]
        index = self.path_index[selected]
        count = path.shape[0]
        rows = torch.arange(count, device=path.device)
        previous = self.body_pos[selected, self.anchor, :2]
        speed = self.path_speed[selected].clamp_min(0.05)
        distance = torch.zeros(count, device=path.device)
        plan = []
        for slot in range(self.num_slots):
            target_index, visible = self._wrap(index + slot)
            target = path[rows, target_index]
            segment = target - path[rows, (target_index - 1) % self.num_points]
            distance = distance + (target - previous).norm(dim=-1)
            previous = target
            seconds = (distance / speed).clamp_min(self.config.min_target_time_seconds)
            if slot > 0:
                visible = visible & (seconds <= self.config.max_lookahead_seconds)
            heading = torch.atan2(segment[:, 1], segment[:, 0])
            plan.append((target, heading, seconds, visible))
        return plan

    def _goal_positions(self, xy):
        """World XYZ with Z at standing torso height above the terrain (masked anyway)."""
        height = torch.full_like(xy[:, :1], self.inputs.robot.default_root_height)
        return self._world(torch.cat((xy, height), dim=-1))

    # --------------------------------------------------------------- prompt

    def _pack_prompt(self, env_ids=None):
        selected = slice(None) if env_ids is None else env_ids
        clock = self._clock()[selected]
        recovering = self.recovering[selected]
        canvas = self.config.canvas
        body_pos, body_rot = self.body_pos[selected], self.body_rot[selected]
        current = body_pos[:, self.anchor]
        plan = self._slot_plan(selected)
        goals = []
        for slot, (xy, heading, seconds, visible) in enumerate(plan):
            rotation = None
            if self.config.face_path:
                rotation = heading_to_quat_for_forward_axis(
                    heading, self.forward_axis, w_last=True
                )
            goals.append(
                BodyGoal(
                    self.anchor,
                    slot,
                    clock + seconds,
                    visible & ~recovering,
                    position=self._goal_positions(xy),
                    rotation=rotation,
                    # XY, plus standing torso height when upright
                    translation=(True, self.config.upright),
                    orientation=(False, True),  # heading only
                )
            )
        velocity = velocity_mask = None
        if self.config.use_velocity:
            direction = plan[0][0] - current[:, :2]
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            velocity = direction * self.path_speed[selected, None]
            velocity_mask = (~recovering & ~self._finished(selected))[:, None]
        packed = pack_goals(
            goals,
            clock=clock,
            body_count=len(self.inputs.robot.kinematic_info.body_names),
            conditionable_ids=self.body_ids,
            anchor_id=self.anchor,
            frames=canvas.num_masked_future_steps,
            style_frames=canvas.style_frames or 0,
            ground_height=self.inputs.ground_height(current),
            velocity=velocity,
            velocity_mask=velocity_mask,
        )
        if self.style_name != "off":
            self._pack_style(packed, clock, recovering)
        if recovering.any():
            self._pack_getup(packed, recovering, clock, body_pos, body_rot)
        return packed

    def _pack_style(self, packed, clock, recovering):
        """Style token: 5 frames of the walk/run clip, sliding with the clock.

        Every frame shows all conditionable bodies (position + rotation) and,
        with style_velocity, their velocities; hidden while recovering.
        """
        clip, num_frames = self.style_clip, len(STYLE_OFFSETS)
        total, num_bodies = clip["gts"].shape[:2]
        times = (clock % self.style_span)[:, None] + self.style_offsets[None]
        frame = (times / self.style_dt).long().clamp(0, total - 1).reshape(-1)
        shape = (clock.shape[0], num_frames, num_bodies)
        rot = clip["grs"][frame].reshape(*shape, 4)
        body_ids = self.style_body_ids
        pose = compute_style_pose_samples(
            clip["gts"][frame].reshape(*shape, 3),
            rot,
            anchor_body_index=self.anchor,
            conditionable_body_ids=body_ids,
        )
        velocity = compute_style_velocity_samples(
            clip["gvs"][frame].reshape(*shape, 3),
            clip["gavs"][frame].reshape(*shape, 3),
            rot,
            anchor_body_index=self.anchor,
            conditionable_body_ids=body_ids,
        )
        frame_masks = (~recovering)[:, None].expand(-1, num_frames).clone()
        condition = frame_masks[..., None].expand(-1, -1, 2 * len(self.body_ids) + 1).clone()
        condition[..., -1] &= self.config.style_velocity
        pose, velocity = apply_style_condition_masks(pose, velocity, condition)
        packed.style_pose_samples = pose
        packed.style_velocity_samples = velocity
        packed.style_condition_masks = condition
        packed.style_frame_masks = frame_masks

    # ------------------------------------------------------------ lifecycle

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self.path_speed[env_ids] = self.config.path_speed
        self._set_path(env_ids)

    def _record(self, state):
        """Headless RECORD_S: log env 0 every control step, save an .npz, exit."""
        seconds = self.record_seconds
        if seconds <= 0:
            return
        # Every env, for tracking metrics (scripts/eval_waypoint_tracking.py).
        self._log["torso_xy_all"].append(state.rigid_body_pos[:, self.anchor, :2].cpu().numpy())
        self._log["recovering_all"].append(self.recovering.cpu().numpy())
        self._log["path_index_all"].append(self.path_index.cpu().numpy())
        self._log["root_pos"].append(state.rigid_body_pos[0, 0].cpu().numpy())
        self._log["root_rot_xyzw"].append(state.rigid_body_rot[0, 0].cpu().numpy())
        self._log["dof_pos"].append(state.dof_pos[0].cpu().numpy())
        self._log["body_pos"].append(state.rigid_body_pos[0].cpu().numpy())
        if len(self._log["root_pos"]) * float(self.inputs.dt) < seconds:
            return
        import numpy as np
        from datetime import datetime

        os.makedirs("output/renderings", exist_ok=True)
        path = os.environ.get(
            "RECORD_LOG",
            f"output/renderings/metatron_waypoints-{datetime.now():%Y-%m-%d-%H-%M-%S}.npz",
        )
        waypoints = self.path[0].cpu().numpy()
        np.savez(
            path,
            fps=round(1 / float(self.inputs.dt)),
            waypoints=waypoints if self.config.loop else waypoints[1:],
            path_all=self.path.cpu().numpy(),  # [E, N+1, 2]: start + waypoints
            path_speed=self.config.path_speed,
            arrive_radius=self.config.arrive_radius,
            **{k: np.stack(v) for k, v in self._log.items()},
        )
        log.warning("Recorded %.1fs to %s", seconds, path)
        log.warning("Render it: python scripts/render_state_log_mujoco.py %s", path)
        os._exit(0)

    def advance(self, state):
        logging_out = super().advance(state)
        self._record(state)
        self._handle_path_keys()
        cur = self.body_pos[:, self.anchor, :2]
        target = self.path[self.env_rows, self.path_index]
        reached = ((target - cur).norm(dim=-1) < self.config.arrive_radius) & (
            ~self.recovering
        )
        advanced = torch.where(
            reached, self._wrap(self.path_index + 1)[0], self.path_index
        )
        active = self._active_env()
        if advanced[active] != self.path_index[active]:
            log.warning(
                "[path env=%d] reached waypoint %d/%d",
                active, int(self.path_index[active]), self.last,
            )
        self.path_index[:] = advanced
        return logging_out

    def _handle_path_keys(self):
        for key, handle in self._path_keys.items():
            if not handle.consume():
                continue
            index = self._active_env()
            ids = torch.tensor([index], device=self.inputs.device)
            if key == "N":
                self._set_path(ids)
                log.warning("[path env=%d] path restarted from the current pose", index)
            else:
                delta = 0.1 if key == "C" else -0.1
                self.path_speed[ids] = (self.path_speed[ids] + delta).clamp(
                    0.1, self.MAX_SPEED
                )
                log.warning(
                    "[path env=%d] path speed %.1f m/s", index, float(self.path_speed[index])
                )

    def _maybe_print_status(self, state):
        interval = self.config.status_print_interval_seconds
        if interval <= 0:
            return
        if self._status_steps_until_print > 0:
            self._status_steps_until_print -= 1
            return
        self._status_steps_until_print = max(1, round(interval / self.inputs.dt)) - 1
        index = self._active_env()
        if self.recovering[index]:
            message = "recovering (get-up); path goals masked"
        else:
            i = int(self.path_index[index])
            position = state.rigid_body_pos[index, self.anchor, :2]
            speed = state.rigid_body_vel[index, self.anchor, :2].norm()
            distance = (self.path[index, i] - position).norm()
            done = bool(self._finished(torch.tensor([index], device=position.device))[0])
            message = (
                f"{'holding at last waypoint' if done else f'to waypoint {i}/{self.last}'}; "
                f"distance={distance:.2f} m; speed actual={speed:.2f}, "
                f"target={float(self.path_speed[index]):.2f} m/s"
            )
        log.warning("[path env=%d] %s", index, message)

    # -------------------------------------------------------------- markers

    def create_visualization_markers(self, headless):
        if headless:
            return {}
        return {
            "path_points": VisualizationMarkerConfig(
                type="sphere",
                color=(0.2, 0.3, 0.9),
                markers=[MarkerConfig(size="small") for _ in range(self.num_points)],
            ),
            "path_goals": VisualizationMarkerConfig(
                type="sphere",
                color=(0.1, 0.8, 0.2),
                markers=[MarkerConfig(size="regular") for _ in range(self.num_slots)],
            ),
        }

    def get_markers_state(self, state):
        if self.inputs.headless:
            return {}
        count = self.path.shape[0]
        points = torch.cat((self.path, torch.zeros_like(self.path[..., :1])), dim=-1)
        points[..., 2] = (self.inputs.ground_height(points.reshape(-1, 3)) + 0.05).reshape(
            count, self.num_points
        )
        if not self.config.loop:
            points[:, 0, 2] = HIDDEN_Z  # the start point is not a waypoint
        xys, _, _, visibles = zip(*self._slot_plan(slice(None)))
        goals = torch.stack([self._goal_positions(xy) for xy in xys], dim=1)
        hidden = ~torch.stack(visibles, dim=1) | self.recovering[:, None]
        goals[..., 2] = torch.where(hidden, goals.new_tensor(HIDDEN_Z), goals[..., 2])
        identity = points.new_tensor([0.0, 0.0, 0.0, 1.0])
        return {
            "path_points": MarkerState(
                translation=points, orientation=identity.expand(count, self.num_points, 4)
            ),
            "path_goals": MarkerState(
                translation=goals, orientation=identity.expand(count, self.num_slots, 4)
            ),
        }


def _flag(value):
    return value == "1"


# Env var -> (config field, parser). Unset vars keep the dataclass defaults.
ENV_OVERRIDES = {
    "WAYPOINTS": ("waypoints", parse_waypoints),
    "PATH_FRAME": ("path_frame", str),
    "PATH_SPEED": ("path_speed", float),
    "ARRIVE_RADIUS": ("arrive_radius", float),
    "VISIBLE_WAYPOINTS": ("visible_waypoints", int),
    "LOOKAHEAD_S": ("max_lookahead_seconds", float),
    "FACE_PATH": ("face_path", _flag),
    "PATH_VELOCITY": ("use_velocity", _flag),
    "LOOP": ("loop", _flag),
    "STYLE": ("style", str),
    "STYLE_VELOCITY": ("style_velocity", _flag),
    "UPRIGHT": ("upright", _flag),
}


def apply_inference_overrides(
    configs, args, config_cls=WaypointPathControlConfig, **forced
) -> None:
    """``config_cls``/``forced``: variants (metatron_waypoints_masked.py) swap
    the config class and pin fields over the env-var overrides."""
    if args.full_eval:
        raise ValueError("Waypoint following does not define a motion-tracking evaluation")
    from examples.inference.stand_start import install as stand_start

    stand_start()  # reset into the default standing pose (STAND_START=0: clip pose)
    if args.simulator == "newton" and _flag(os.environ.get("LOCK_CAMERA", "1")):
        from examples.inference.locked_camera import install as lock_camera

        lock_camera()

    configure_masked_mimic_task(
        configs.env, configs.robot, "idle", getup=GetupRecoveryConfig()
    )
    base = configs.env.control_components["masked_mimic"]
    copied = {f.name: getattr(base, f.name) for f in fields(base) if f.init}
    copied.pop("_target_")
    copied.update(command_source="script", reach_body_name=None, speed=0.0)
    for env, (field, parse) in ENV_OVERRIDES.items():
        if os.environ.get(env):
            copied[field] = parse(os.environ[env])
    copied.update(forced)
    configs.env.control_components["masked_mimic"] = config_cls(**copied)
