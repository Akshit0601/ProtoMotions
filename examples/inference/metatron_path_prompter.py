"""How a path becomes a Metatron prompt: the part of the waypoint controllers that
the benchmark and the navigation teacher share.

Mix these in front of ``MaskedWaypointControl`` (which packs the world goals,
posture and get-up goals). Neither class samples anything or ends an episode.

TurnSpeedMixin   the commanded speed (slow for turns, ramp up once aligned) and
                 a walk or run style clip per env
LinePromptMixin  dense goals along the path and a velocity that steers back onto
                 it (pursuit)

Used by metatron_random_waypoints.py, metatron_line_follower.py and
examples/experiments/metatron/metatron_navigator_control.py. The numbers below are the
defaults; the two scripts override them from their own constants and env vars.
"""

import math

import torch

from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_waypoints import load_style_clip
from protomotions.utils.robot_heading import semantic_forward_xy

STYLE_FIELDS = (
    "style_pose_samples",
    "style_velocity_samples",
    "style_condition_masks",
    "style_frame_masks",
)


class TurnSpeedMixin:
    """Needs, from the class using it: ``trial_speed`` [E] (m/s, the speed never
    exceeded), ``corner_speed`` [E, N+1] (speed allowed at each path point),
    ``rw_ramp`` [E], ``rw_last_index`` [E], ``dt``, and for the auto style
    ``style_sets`` (None or filled by ``_load_style_sets``) and ``style_run`` [E]."""

    brake_decel = 1.2  # m/s^2
    ramp_accel = 1.0  # m/s^2
    align_deg = 20.0
    min_speed = 0.3  # m/s

    def _load_style_sets(self):
        """Per-env auto style: both clips, chosen per row in _pack_style."""
        self.style_sets = {}
        for name in ("walk", "run"):
            clip, dt = load_style_clip(name, self.anchor)
            clip = {
                key: self.state.constant(
                    f"rw_style_{name}_{key}", value.to(self.inputs.device)
                )
                for key, value in clip.items()
            }
            span = max(clip["gts"].shape[0] * dt - waypoints.STYLE_OFFSETS[-1] - dt, dt)
            self.style_sets[name] = (clip, dt, span)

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

    def _update_speed(self):
        """Turn-aware commanded speed, into path_speed."""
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
        aligned = (error < math.radians(self.align_deg)) & ~self.recovering
        ramp = torch.minimum(self.rw_ramp + self.ramp_accel * self.dt, self.trial_speed)
        self.rw_ramp.copy_(torch.where(aligned, ramp, self.rw_ramp))
        corner = self.corner_speed[rows, index]
        brake = torch.sqrt(corner * corner + 2 * self.brake_decel * (b - xy).norm(dim=-1))
        speed = torch.minimum(torch.minimum(self.trial_speed, brake), self.rw_ramp)
        self.path_speed.copy_(speed.clamp_min(self.min_speed))


class LinePromptMixin:
    """Needs ``lf_arc`` [E, N+1] (path length up to each path point, filled by
    ``_set_arc`` whenever the path changes) and ``lf_dir`` [E, 2]."""

    steer = "pursuit"  # waypoint | pursuit
    lookahead_s = 0.4  # s: carrot distance = max(lookahead_min_m, lookahead_s * speed)
    lookahead_min_m = 0.5  # m
    dense_s = 0.2  # s between dense world slots (0 = slots at the waypoints only)
    smooth_s = 0.0  # s: commanded-direction low-pass (0 = off)

    def _set_arc(self, env_ids):
        seg = self.path[env_ids, 1:] - self.path[env_ids, :-1]
        arc = torch.cumsum(seg.norm(dim=-1), dim=-1)
        self.lf_arc[env_ids] = torch.cat((torch.zeros_like(arc[:, :1]), arc), dim=-1)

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
        if self.dense_s <= 0:
            return super()._slot_plan(selected)
        rows = self._row_ids(selected)
        index = self.path_index[rows]
        arc = self.lf_arc[rows]
        speed = self.path_speed[rows].clamp_min(0.05)
        s_p, offset = self._projection(rows)
        step = (self.dense_s * speed).clamp_min(0.2)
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
        if self.steer == "pursuit":
            s_p, _ = self._projection(rows)
            index = self.path_index[rows]
            r = torch.arange(index.shape[0], device=index.device)
            end = self.lf_arc[rows][r, index]
            look = torch.clamp(self.lookahead_s * speed, min=self.lookahead_min_m)
            carrot, _ = self._point_at(rows, torch.minimum(s_p + look, end)[:, None])
            target = carrot[:, 0]
        else:
            target = self.path[rows, self.path_index[rows]]
        direction = target - xy
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if self.smooth_s > 0:
            alpha = min(1.0, float(self.inputs.dt) / self.smooth_s)
            blended = self.lf_dir[rows] + alpha * (direction - self.lf_dir[rows])
            blended = blended / blended.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            # Fallen rows snap to the raw direction so they restart cleanly.
            direction = torch.where(standing[:, None], blended, direction)
            self.lf_dir[rows] = direction
        mask = (standing & ~self._finished(selected))[:, None]
        return dict(velocity=direction * speed[:, None], velocity_mask=mask)
