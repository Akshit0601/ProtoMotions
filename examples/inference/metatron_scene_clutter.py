"""Cluttered scene of static boxes for benchmarking Metatron's scene-box inputs.

Used by metatron_waypoints_masked.py when ``parts.scene.enabled`` is set (see
``SceneParts`` in metatron_waypoints_masked_config.py). It does three things:

1. Builds the clutter: the explicit ``scene.boxes``, or ``scene.count`` random
   boxes of different sizes in a corridor along the path (seeded, so a run
   is repeatable).
   They become one inline scene of fixed boxes, so the simulator (Newton or
   MuJoCo) collides the robot with them.

2. Feeds the model: replaces the stock ``SceneBoxesControl``, which always
   publishes an empty scene, with ``ClutterBoxesControl``. Each step it picks
   the ``max_observed`` boxes nearest the pelvis within ``sense_radius`` and
   publishes them in the 2 scene-box slots: one object at the scene origin,
   each box a centre and full extents in that frame. The observation kernel
   (envs/obs/scene_boxes.py) turns them into 8 corners in the robot's heading
   frame. ``observe=False`` publishes nothing (the benchmark baseline).

3. Measures: approximate box contacts from the body origins (a body within
   ``contact_margin`` of a box counts), the closest clearance and the boxes
   touched, logged every 2 s and on close.

Placement: the robot spawns standing at the scene origin facing +x
(stand_start.py), so scene coordinates are the robot frame at reset, the same
frame as the ``path.frame="robot"`` waypoints. A reset that breaks this logs a
warning. With several envs, scenes are 10 m apart (terrain
spacing_between_scenes), so clutter wider than that reaches into the
neighbouring env.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from protomotions.components.scene_lib import BoxSceneObject, ObjectOptions, Scene
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.base import ControlComponent
from protomotions.envs.control.scene_boxes_control import (
    SceneBoxesControl,
    SceneBoxesControlConfig,
)
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.utils.robot_heading import semantic_forward_xy

log = logging.getLogger("metatron_scene")

Box = Tuple[float, float, float, float, float]  # x, y, width_x, depth_y, height
ROOT_BODY = 0  # the pelvis; the scene-box kernel's heading frame is its frame
HIDDEN_Z = -1000.0
LOG_SECONDS = 2.0


# ------------------------------------------------------------------ clutter


def _rect_distance(px: float, py: float, box: Box) -> float:
    """XY distance from a point to a box's footprint (0 inside)."""
    x, y, w, d, _ = box
    dx = max(abs(px - x) - w / 2, 0.0)
    dy = max(abs(py - y) - d / 2, 0.0)
    return math.hypot(dx, dy)


def _path_distance(box: Box, points: List[Tuple[float, float]], step: float = 0.05) -> float:
    """XY distance from a box's footprint to the polyline through ``points``."""
    best = math.inf
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        n = max(1, int(math.hypot(bx - ax, by - ay) / step))
        for i in range(n + 1):
            t = i / n
            best = min(best, _rect_distance(ax + t * (bx - ax), ay + t * (by - ay), box))
    return best


def _overlaps(a: Box, b: Box, gap: float) -> bool:
    return (
        abs(a[0] - b[0]) < (a[2] + b[2]) / 2 + gap
        and abs(a[1] - b[1]) < (a[3] + b[3]) / 2 + gap
    )


def build_boxes(scene, waypoints) -> List[Box]:
    """The explicit ``scene.boxes``, else ``scene.count`` random boxes."""
    if scene.boxes:
        return [tuple(float(v) for v in box) for box in scene.boxes]
    path = [(0.0, 0.0)] + [(float(x), float(y)) for x, y in waypoints]
    segments = [(a, b, math.dist(a, b)) for a, b in zip(path, path[1:])]
    total = sum(length for _, _, length in segments)
    rng = random.Random(scene.seed)

    def corridor_point():
        """Uniform along the path, then up to ``spread`` to either side."""
        s = rng.uniform(0.0, total)
        for (ax, ay), (bx, by), length in segments:
            if s <= length or length == total:
                break
            s -= length
        t = s / max(length, 1e-9)
        side = rng.uniform(-scene.spread, scene.spread)
        nx, ny = -(by - ay) / max(length, 1e-9), (bx - ax) / max(length, 1e-9)
        return ax + t * (bx - ax) + side * nx, ay + t * (by - ay) + side * ny

    boxes: List[Box] = []
    attempts = 0
    while len(boxes) < scene.count and attempts < 2000 * scene.count:
        attempts += 1
        box = (
            *corridor_point(),
            rng.uniform(*scene.size_xy),
            rng.uniform(*scene.size_xy),
            rng.uniform(*scene.height),
        )
        if _rect_distance(0.0, 0.0, box) < scene.start_clearance:
            continue
        if scene.path_clearance > 0 and _path_distance(box, path) < scene.path_clearance:
            continue
        if any(_overlaps(box, other, scene.gap) for other in boxes):
            continue
        boxes.append(tuple(round(v, 3) for v in box))
    if len(boxes) < scene.count:
        log.warning(
            "[scene] placed %d of %d boxes; loosen the clearances or widen scene.spread",
            len(boxes),
            scene.count,
        )
    return boxes


def make_scene(boxes: List[Box], heights: Tuple[float, float]) -> Scene:
    """One scene of fixed boxes resting on the ground, coloured by height."""
    low, high = heights
    objects = []
    for x, y, w, d, h in boxes:
        t = 0.0 if high <= low else min(max((h - low) / (high - low), 0.0), 1.0)
        objects.append(
            BoxSceneObject(
                width=w,
                depth=d,
                height=h,
                translation=(x, y, h / 2),
                rotation=(0.0, 0.0, 0.0, 1.0),
                options=ObjectOptions(
                    fix_base_link=True, color=(0.9, 0.75 - 0.5 * t, 0.25 + 0.2 * t)
                ),
            )
        )
    return Scene(objects=objects)


# ------------------------------------------------------------------ control


@dataclass
class ClutterBoxesControlConfig(SceneBoxesControlConfig):
    _target_: str = "examples.inference.metatron_scene_clutter.ClutterBoxesControl"
    boxes: Tuple[Box, ...] = ()
    observe: bool = True
    max_observed: int = 2
    sense_radius: float = 3.0
    contact_margin: float = 0.08

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.boxes:
            raise ValueError("ClutterBoxesControl needs at least one box")
        if not 1 <= self.max_observed <= self.max_boxes_per_object:
            raise ValueError(
                f"max_observed={self.max_observed}, but the model has "
                f"{self.max_boxes_per_object} box slots per object"
            )


class ClutterBoxesControl(SceneBoxesControl):
    """Publishes the nearest clutter boxes as the scene-box stream; logs contacts."""

    config: ClutterBoxesControlConfig

    def __init__(self, config: ClutterBoxesControlConfig, inputs):
        # Skip SceneBoxesControl.__init__: its refusal of a scene with objects
        # is exactly what this control replaces.
        ControlComponent.__init__(self, config, inputs)
        if not inputs.reference.has_scene_objects:
            raise ValueError("ClutterBoxesControl needs the clutter scene in the scene library")
        device = inputs.device
        boxes = torch.tensor(config.boxes, dtype=torch.float, device=device)
        centers = torch.zeros(len(boxes), 3, device=device)
        centers[:, :2] = boxes[:, :2]
        centers[:, 2] = boxes[:, 4] / 2
        self.num_boxes = len(boxes)
        self.slots = config.max_boxes_per_object
        self.box_centers = self.state.constant("box_centers", centers)
        self.box_half = self.state.constant("box_half", boxes[:, 2:5] / 2)
        add = self.state.add
        self.origin = add("scene_origin", (3,), torch.float, 0.0)
        self.seen = add("seen", (self.slots,), torch.long, -1)  # box index, -1 = empty
        self.steps = add("steps", (), torch.long, 0)
        self.contact_steps = add("contact_steps", (), torch.long, 0)
        self.min_clearance = add("min_clearance", (), torch.float, math.inf)
        self.touched = add("touched", (self.num_boxes,), torch.bool, False)
        self._log_every = max(1, round(LOG_SECONDS / inputs.dt))
        self._warned_frame = False

    # ---------------------------------------------------------- geometry

    def _distances(self, points, rows):
        """[n, P, 3] world points -> [n, P, N] distance to each box (0 inside)."""
        local = points - self.origin[rows, None]
        outside = (local[:, :, None] - self.box_centers).abs() - self.box_half
        return outside.clamp_min(0).norm(dim=-1)

    def _select(self, rows, state):
        """The ``max_observed`` boxes nearest the pelvis (XY) within the radius."""
        if not self.config.observe:
            self.seen[rows] = -1
            return
        pelvis = state.rigid_body_pos[rows, ROOT_BODY, :2] - self.origin[rows, :2]
        outside = (pelvis[:, None] - self.box_centers[:, :2]).abs() - self.box_half[:, :2]
        distance = outside.clamp_min(0).norm(dim=-1)  # [n, N], XY to the footprint
        k = min(self.config.max_observed, self.num_boxes)
        nearest, index = distance.topk(k, dim=-1, largest=False)
        index = torch.where(nearest <= self.config.sense_radius, index, -1)
        seen = torch.full((len(index), self.slots), -1, dtype=torch.long, device=index.device)
        seen[:, :k] = index
        self.seen[rows] = seen

    # ---------------------------------------------------------- lifecycle

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self.origin[env_ids] = self.inputs.reference.spawn_translation(env_ids).float()
        self._check_frame(env_ids, state)
        self._select(env_ids, state)

    def _check_frame(self, env_ids, state):
        """Warn once if the robot did not spawn at the origin facing +x."""
        if self._warned_frame:
            return
        root = state.rigid_body_pos[env_ids, ROOT_BODY, :2]
        offset = (root - self.origin[env_ids, :2]).norm(dim=-1)
        forward = semantic_forward_xy(
            state.rigid_body_rot[env_ids, ROOT_BODY],
            self.inputs.robot.semantic_forward_axis_xy,
            w_last=True,
        )
        yaw = torch.atan2(forward[:, 1], forward[:, 0]).abs()
        if (offset > 0.15).any() or (yaw > math.radians(5)).any():
            self._warned_frame = True
            log.warning(
                "[scene] robot spawned %.2f m / %.0f deg off the scene frame; boxes and the "
                "robot-frame path no longer line up",
                float(offset.max()),
                math.degrees(float(yaw.max())),
            )

    def advance(self, state):
        rows = torch.arange(self.inputs.num_envs, device=self.inputs.device)
        self._select(rows, state)
        distance = self._distances(state.rigid_body_pos, rows).amin(dim=1)  # [E, N]
        contact = distance < self.config.contact_margin
        self.steps += 1
        self.contact_steps += contact.any(dim=-1).long()
        self.touched |= contact
        self.min_clearance.copy_(torch.minimum(self.min_clearance, distance.amin(dim=-1)))
        if int(self.steps[0]) % self._log_every == 0:
            self._log(0, distance[0])
        return {}

    def _log(self, index, distance=None):
        seen = [int(i) for i in self.seen[index] if i >= 0]
        if distance is None:
            shown = ", ".join(f"#{i}" for i in seen)
        else:
            shown = ", ".join(f"#{i} {float(distance[i]):.2f} m" for i in seen)
        log.warning(
            "[scene env=%d] model sees: %s; clearance now %s, min %.2f m; "
            "contact %.2f s of %.2f s; boxes touched %d/%d",
            index,
            shown or ("nothing (observe=False)" if not self.config.observe else "nothing in range"),
            f"{float(distance.min()):.2f} m" if distance is not None else "-",
            float(self.min_clearance[index]),
            int(self.contact_steps[index]) * self.inputs.dt,
            int(self.steps[index]) * self.inputs.dt,
            int(self.touched[index].sum()),
            self.num_boxes,
        )

    def close(self):
        if int(self.steps[0]) > 0:
            log.warning("[scene] final:")
            self._log(0)

    # ---------------------------------------------------------- publish

    def publish(self, env_ids: Optional[torch.Tensor]):
        rows = slice(None) if env_ids is None else env_ids
        seen = self.seen[rows]  # [n, B]
        count = seen.shape[0]
        valid = seen >= 0
        index = seen.clamp_min(0)
        centers = torch.where(valid[..., None], self.box_centers[index], 0.0)
        extents = torch.where(valid[..., None], 2 * self.box_half[index], 0.0)
        objects = self.config.max_objects
        device = seen.device
        # Object 0 holds the boxes; any further object slots stay padding.
        all_centers = torch.zeros(count, objects, self.slots, 3, device=device)
        all_extents = torch.zeros_like(all_centers)
        all_valid = torch.zeros(count, objects, self.slots, dtype=torch.bool, device=device)
        all_centers[:, 0], all_extents[:, 0], all_valid[:, 0] = centers, extents, valid
        visible = all_valid.any(dim=-1, keepdim=True)  # [n, O, 1]
        object_pos = torch.zeros(count, objects, 3, device=device)
        object_pos[:, 0] = self.origin[rows]
        object_rot = torch.zeros(count, objects, 4, device=device)
        object_rot[..., 3] = 1.0
        names = EnvContext.scene_boxes
        return {
            names.centers.path: all_centers,
            names.extents.path: all_extents,
            names.valid.path: all_valid,
            names.visible.path: visible,
            names.object_pos.path: object_pos,
            names.object_rot.path: object_rot,
            names.position_offset.path: torch.zeros(count, 3, device=device),
            names.yaw_offset.path: torch.zeros(count, device=device),
        }

    # ---------------------------------------------------------- markers

    def create_visualization_markers(self, headless):
        if headless:
            return {}
        return {
            "scene_seen": VisualizationMarkerConfig(
                type="sphere",
                color=(0.95, 0.2, 0.2),
                markers=[MarkerConfig(size="regular") for _ in range(self.slots)],
            )
        }

    def get_markers_state(self, state):
        if self.inputs.headless:
            return {}
        valid = self.seen >= 0
        index = self.seen.clamp_min(0)
        top = self.box_centers[index] + self.origin[:, None]
        top[..., 2] = top[..., 2] + self.box_half[index][..., 2] + 0.15
        top[..., 2] = torch.where(valid, top[..., 2], top.new_tensor(HIDDEN_Z))
        identity = top.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(*top.shape[:2], 4)
        return {"scene_seen": MarkerState(translation=top, orientation=identity)}


# ------------------------------------------------------------------ install


def install(configs, scene, waypoints, num_envs: int = 1) -> None:
    """Put the clutter in the scene library and swap in ClutterBoxesControl."""
    if not scene.enabled:
        return
    boxes = build_boxes(scene, waypoints)
    if not boxes:
        raise ValueError("scene.enabled but no boxes were placed")
    configs.scene_lib.scene_file = None
    configs.scene_lib.inline_scenes = [make_scene(boxes, scene.height)]
    base = configs.env.control_components["scene_boxes"]
    configs.env.control_components["scene_boxes"] = ClutterBoxesControlConfig(
        max_objects=base.max_objects,
        max_boxes_per_object=base.max_boxes_per_object,
        boxes=tuple(boxes),
        observe=scene.observe,
        max_observed=scene.max_observed,
        sense_radius=scene.sense_radius,
        contact_margin=scene.contact_margin,
    )
    log.warning(
        "[scene] %d boxes (x, y, width, depth, height), model %s:\n  %s",
        len(boxes),
        f"sees the nearest {scene.max_observed}" if scene.observe else "sees no boxes",
        "\n  ".join(f"#{i}: {box}" for i, box in enumerate(boxes)),
    )
    if num_envs > 1:
        log.warning("[scene] %d envs: scenes are 10 m apart, clutter may overlap", num_envs)
