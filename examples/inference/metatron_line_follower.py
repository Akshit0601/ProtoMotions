"""Line-following waypoint controller for Metatron, on the random-waypoint benchmark.

Same trials, termination and CSV outputs as metatron_random_waypoints.py
(trial speed ~ U(0.5, 3) m/s, 10 waypoints r ~ U(2, 3) m apart), but the
goals are built to keep the robot on the straight line between waypoints
and to move smoothly:

  STEER="pursuit"   the velocity token points at a carrot on the current
                    segment, LOOKAHEAD ahead of the torso's projection onto
                    it (clamped at the waypoint), instead of straight at the
                    waypoint. Off the line, it steers back onto it.
  DENSE_S           world slots are points along the path every DENSE_S *
                    speed metres (plus the waypoints themselves), so the
                    model's 5 timed torso goals trace the line, not just
                    the corners.
  SMOOTH_S          low-pass time constant of the commanded direction.
  SPEED_PROFILE     slow for turns, speed back up once facing the new
                    segment (metatron_random_waypoints.py CORNER_SPEEDS);
                    never faster than the trial speed.

A waypoint still counts as reached only within ARRIVE_RADIUS, as in the
benchmark. Every knob has an LF_* environment override (see _env below) so
scripts/line_follower_sweep.sh can compare variants on the same trials.

  RW_OUT=output/line_follower/best python protomotions/inference_agent.py \\
      --simulator newton --num-envs 250 --headless \\
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \\
      --inference-config examples/inference/metatron_line_follower.py
  python scripts/line_follow_metrics.py output/line_follower/best
"""

import logging
import math
import os
from dataclasses import dataclass

import torch

from examples.inference import metatron_random_waypoints as rw
from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_random_waypoints import (
    RandomWaypointControl,
    RandomWaypointControlConfig,
)

# ------------------------------------------------------------ follower
STEER = "pursuit"  # waypoint | pursuit
LOOKAHEAD_S = 0.4  # s: carrot distance = max(LOOKAHEAD_MIN_M, LOOKAHEAD_S * speed)
LOOKAHEAD_MIN_M = 0.5  # m
DENSE_S = 0.2  # s between dense world slots (0 = slots at the waypoints only)
SMOOTH_S = 0.0  # s: commanded-direction low-pass (0 = off)
SPEED_PROFILE = True
WORLD_HEADING = True  # world slots also ask to face along the segment
OUTPUT_DIR = "output/line_follower"


def _env(name, default, parse=float):
    text = os.environ.get(f"LF_{name}")
    return default if text in (None, "") else parse(text)


STEER = _env("STEER", STEER, str)
LOOKAHEAD_S = _env("LOOKAHEAD_S", LOOKAHEAD_S)
LOOKAHEAD_MIN_M = _env("LOOKAHEAD_MIN_M", LOOKAHEAD_MIN_M)
DENSE_S = _env("DENSE_S", DENSE_S)
SMOOTH_S = _env("SMOOTH_S", SMOOTH_S)
WORLD_HEADING = _env("WORLD_HEADING", WORLD_HEADING, lambda v: v == "1")
if STEER not in ("waypoint", "pursuit"):
    raise ValueError("LF_STEER must be waypoint or pursuit")
# The benchmark module owns the speed profile and the output folder.
if not os.environ.get("RW_SPEED_PROFILE"):
    rw.SPEED_PROFILE = SPEED_PROFILE
rw.OUTPUT_DIR = OUTPUT_DIR
# -----------------------------------------------------------------------

log = logging.getLogger("metatron_line_follower")


@dataclass
class LineFollowerControlConfig(RandomWaypointControlConfig):
    _target_: str = "examples.inference.metatron_line_follower.LineFollowerControl"


class LineFollowerControl(RandomWaypointControl):
    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        # Cumulative path length at each path point [E, N+1], set in _set_path.
        self.lf_arc = self.state.add("lf_arc", (self.num_points,), torch.float, 0.0)
        self.lf_dir = self.state.add("lf_dir", (2,), torch.float, 0.0)
        log.warning(
            "[line] steer %s (lookahead %.2f s, min %.2f m), dense %.2f s, smooth %.2f s, "
            "speed profile %s, world heading %s", STEER, LOOKAHEAD_S, LOOKAHEAD_MIN_M,
            DENSE_S, SMOOTH_S, rw.SPEED_PROFILE, WORLD_HEADING,
        )

    def _set_path(self, env_ids):
        super()._set_path(env_ids)
        seg = self.path[env_ids, 1:] - self.path[env_ids, :-1]
        arc = torch.cumsum(seg.norm(dim=-1), dim=-1)
        self.lf_arc[env_ids] = torch.cat((torch.zeros_like(arc[:, :1]), arc), dim=-1)
        forward = self.rw_frame[env_ids, 2:]
        self.lf_dir[env_ids] = forward

    # ------------------------------------------------------------ geometry

    def _projection(self, rows):
        """Arc length of the torso's projection onto the current segment, and
        the distance from the torso to that projection."""
        index = self.path_index[rows]
        n = index.shape[0]
        r = torch.arange(n, device=index.device)
        path, arc = self.path[rows], self.lf_arc[rows]
        a, b = path[r, index - 1], path[r, index]
        seg = b - a
        length = seg.norm(dim=-1).clamp_min(1e-6)
        xy = self.body_pos[rows, self.anchor, :2]
        t = (((xy - a) * seg).sum(-1) / (length * length)).clamp(0, 1)
        foot = a + t[:, None] * seg
        return arc[r, index - 1] + t * length, (xy - foot).norm(dim=-1)

    def _point_at(self, rows, s):
        """Path point and segment heading at arc length s [n, k]."""
        path, arc = self.path[rows], self.lf_arc[rows]
        last = self.num_points - 1
        s = torch.minimum(s, arc[:, -1:])
        j = torch.searchsorted(arc.contiguous(), s.contiguous()).clamp(1, last)  # segment end
        a = torch.gather(path, 1, (j - 1)[..., None].expand(-1, -1, 2))
        b = torch.gather(path, 1, j[..., None].expand(-1, -1, 2))
        s0 = torch.gather(arc, 1, j - 1)
        seg = b - a
        length = seg.norm(dim=-1).clamp_min(1e-6)
        point = a + ((s - s0) / length)[..., None] * seg
        return point, torch.atan2(seg[..., 1], seg[..., 0])

    # --------------------------------------------------------------- goals

    def _slot_plan(self, selected):
        if DENSE_S <= 0:
            return super()._slot_plan(selected)
        rows = self._row_ids(selected)
        index = self.path_index[rows]
        arc = self.lf_arc[rows]
        speed = self.path_speed[rows].clamp_min(0.05)
        s_p, offset = self._projection(rows)
        step = (DENSE_S * speed).clamp_min(0.2)
        k = torch.arange(1, self.num_slots + 1, device=arc.device, dtype=arc.dtype)
        dense = s_p[:, None] + k[None] * step[:, None]
        # Drop dense points within 0.4 steps of a waypoint (the waypoint is kept).
        corners = arc.clone()
        point_ids = torch.arange(self.num_points, device=arc.device)
        corners[point_ids[None] < index[:, None]] = float("inf")
        near = ((dense[..., None] - corners[:, None]).abs() < 0.4 * step[:, None, None]).any(-1)
        dense = torch.where(near | (dense > arc[:, -1:]), float("inf"), dense)
        cand = torch.sort(torch.cat((corners, dense), dim=-1), dim=-1).values[:, : self.num_slots]
        visible = torch.isfinite(cand)
        finite = torch.where(visible, cand, arc[:, -1:].expand_as(cand))
        points, heading = self._point_at(rows, finite)
        seconds = ((offset[:, None] + finite - s_p[:, None]) / speed[:, None]).clamp_min(
            self.config.min_target_time_seconds
        )
        visible = visible & (seconds <= self.config.max_lookahead_seconds)
        visible[:, 0] = True
        return [
            (points[:, i], heading[:, i], seconds[:, i], visible[:, i])
            for i in range(self.num_slots)
        ]

    def _row_ids(self, selected):
        if isinstance(selected, slice):
            return self.env_rows[selected]
        return selected

    def _velocity(self, plan, selected, body_pos, standing):
        parts = self.config.parts.velocity
        if not parts.enabled:
            return {}
        rows = self._row_ids(selected)
        xy = body_pos[:, self.anchor, :2]
        speed = self.path_speed[rows]
        if STEER == "pursuit":
            s_p, _ = self._projection(rows)
            index = self.path_index[rows]
            r = torch.arange(index.shape[0], device=index.device)
            end = self.lf_arc[rows][r, index]
            look = torch.clamp(LOOKAHEAD_S * speed, min=LOOKAHEAD_MIN_M)
            carrot, _ = self._point_at(rows, torch.minimum(s_p + look, end)[:, None])
            target = carrot[:, 0]
        else:
            target = self.path[rows, self.path_index[rows]]
        direction = target - xy
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if SMOOTH_S > 0:
            alpha = min(1.0, float(self.inputs.dt) / SMOOTH_S)
            blended = self.lf_dir[rows] + alpha * (direction - self.lf_dir[rows])
            blended = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            # Fallen rows snap to the raw direction so they restart cleanly.
            direction = torch.where(standing[:, None], blended, direction)
            self.lf_dir[rows] = direction
        mask = (standing & ~self._finished(selected))[:, None]
        return dict(velocity=direction * speed[:, None], velocity_mask=mask)


def apply_inference_overrides(configs, args) -> None:
    """metatron_random_waypoints.apply_inference_overrides with this config class."""
    waypoints.apply_inference_overrides(configs, args, config_cls=LineFollowerControlConfig)
    parts = configs.env.control_components["masked_mimic"].parts
    if parts.scene.enabled:
        raise ValueError("line follower: scene boxes are not supported (scene.enabled)")
    offset = int(os.environ.get("RW_TRIAL_OFFSET", 0))
    parts.path.waypoints = rw.sample_trial(offset)[1]  # placeholder, replaced per env
    parts.path.frame = "robot"
    parts.path.speed = rw.SPEED_RANGE[1]
    if parts.velocity.enabled:
        parts.velocity.speed = None  # follow each env's path speed
    parts.trace.output = None
    parts.world.torso_heading = WORLD_HEADING and not parts.world.torso_full_rotation
    parts.validate()
