"""Headless outcome probe for metatron_waypoints_masked.py (used by the grid search).

Active only when GRID_RESULT is set (and the run is headless). Tracks env 0:
whether the last waypoint is reached, when, falls, and box contacts, then writes
a JSON summary to GRID_RESULT and exits the process. The run ends at the goal
(after GRID_HOLD_S more seconds, to check it stays up) or after GRID_TIMEOUT_S.

GRID_OVERRIDES='{"path.speed": 1.2, "velocity.enabled": true}' (JSON, dotted
GoalParts fields) is applied to the goal-parts config before validation.
"""

import json
import math
import os

import torch

from examples.inference import metatron_scene_clutter as scene_clutter


def apply_overrides(parts) -> dict:
    """GRID_OVERRIDES JSON -> setattr on the nested GoalParts dataclasses."""
    text = os.environ.get("GRID_OVERRIDES")
    if not text:
        return {}
    overrides = json.loads(text)
    for dotted, value in overrides.items():
        target = parts
        *path, name = dotted.split(".")
        for key in path:
            target = getattr(target, key)
        if not hasattr(target, name):
            raise ValueError(f"GRID_OVERRIDES: unknown field {dotted}")
        if isinstance(value, list):  # JSON has no tuples
            value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
        setattr(target, name, value)
    return overrides


class GridProbe:
    def __init__(self, control):
        self.control = control
        self.output = os.environ["GRID_RESULT"]
        self.timeout = float(os.environ.get("GRID_TIMEOUT_S", 60))
        self.hold = float(os.environ.get("GRID_HOLD_S", 1.0))
        self.dt = float(control.inputs.dt)
        parts = control.config.parts
        device = control.inputs.device
        boxes = (
            scene_clutter.build_boxes(parts.scene, parts.path.waypoints)
            if parts.scene.enabled
            else []
        )
        self.margin = parts.scene.contact_margin
        if boxes:
            b = torch.tensor(boxes, dtype=torch.float, device=device)
            self.centers = torch.stack((b[:, 0], b[:, 1], b[:, 4] / 2), dim=-1)
            self.half = b[:, 2:5] / 2
        else:
            self.centers = None
        self.num_boxes = len(boxes)
        self.origin = None
        self.steps = 0
        self.contact_steps = 0
        self.touched = set()
        self.min_clearance = math.inf
        self.falls = 0
        self.was_recovering = False
        self.reached_at = None
        self.min_goal_distance = math.inf
        self.max_waypoint = 0

    def step(self):
        c = self.control
        if self.origin is None:
            ids = torch.tensor([0], device=c.inputs.device)
            self.origin = c.inputs.reference.spawn_translation(ids)[0].float()
        self.steps += 1
        bodies = c.body_pos[0]  # [B, 3]
        if self.centers is not None:
            local = bodies - self.origin
            outside = (local[:, None] - self.centers).abs() - self.half
            distance = outside.clamp_min(0).norm(dim=-1).amin(dim=0)  # [N]
            self.min_clearance = min(self.min_clearance, float(distance.min()))
            hit = (distance < self.margin).nonzero().flatten().tolist()
            if hit:
                self.contact_steps += 1
                self.touched.update(hit)
        recovering = bool(c.recovering[0])
        if recovering and not self.was_recovering:
            self.falls += 1
        self.was_recovering = recovering
        goal = c.path[0, -1]
        self.min_goal_distance = min(
            self.min_goal_distance, float((goal - bodies[c.anchor, :2]).norm())
        )
        ids = torch.tensor([0], device=c.inputs.device)
        finished = bool(c._finished(ids)[0])
        self.max_waypoint = max(
            self.max_waypoint, int(c.path_index[0]) - 1 + int(finished)
        )
        elapsed = self.steps * self.dt
        if finished and self.reached_at is None:
            self.reached_at = elapsed
        done = self.reached_at is not None and elapsed >= self.reached_at + self.hold
        if done or elapsed >= self.timeout:
            self.finish(elapsed)

    def finish(self, elapsed):
        c = self.control
        goal_distance = float((c.path[0, -1] - c.body_pos[0, c.anchor, :2]).norm())
        result = dict(
            reached=self.reached_at is not None,
            time_to_goal=self.reached_at,
            elapsed=elapsed,
            final_goal_distance=goal_distance,
            min_goal_distance=self.min_goal_distance,
            waypoints_reached=self.max_waypoint,
            num_waypoints=c.last,
            falls=self.falls,
            contact_seconds=self.contact_steps * self.dt,
            boxes_touched=len(self.touched),
            num_boxes=self.num_boxes,
            min_clearance=None if math.isinf(self.min_clearance) else self.min_clearance,
            overrides=json.loads(os.environ.get("GRID_OVERRIDES") or "{}"),
        )
        os.makedirs(os.path.dirname(os.path.abspath(self.output)), exist_ok=True)
        with open(self.output, "w") as f:
            json.dump(result, f, indent=1)
        if c.tracer is not None:
            c.tracer.save()
        os._exit(0)
