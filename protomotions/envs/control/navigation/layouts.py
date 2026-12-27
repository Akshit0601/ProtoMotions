# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seeded random obstacle layouts, one per env.

A layout depends only on ``(seed, index)``, so the scene library (which builds
the boxes) and the control (which plans around them and shows them to the
policy) each generate it and agree. Boxes stand in an env-centred square arena,
leave the middle clear, and never cut the free space in two: every free goal is
reachable from every free start.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from protomotions.components.scene_lib import (
    BoxSceneObject,
    ObjectOptions,
    Scene,
    SceneLibConfig,
)

COLUMNS = ("x", "y", "yaw", "width", "depth", "height", "valid")
PARKED_Z = -10.0  # padding boxes wait here, under the ground


@dataclass
class LayoutConfig:
    seed: int = 0
    boxes: Tuple[int, int] = (0, 8)  # per env, inclusive
    slots: int = 8  # Newton needs the same count everywhere; the rest is padding
    arena: float = 10.0  # m, as PlannerConfig.arena
    width: Tuple[float, float] = (0.3, 1.5)
    depth: Tuple[float, float] = (0.3, 1.2)
    height: Tuple[float, float] = (0.3, 1.8)
    start_clearance: float = 1.0  # m kept free around the arena's centre
    inflate: float = 0.45  # as PlannerConfig.inflate, for the connectivity test
    offset: int = 0  # number of the first env's layout
    # Explicit boxes (x, y, yaw, width, depth, height) used in every env.
    fixed: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        low, high = self.boxes
        if not 0 <= low <= high <= self.slots:
            raise ValueError("boxes must be (low, high) within the slot count")
        if len(self.fixed) > self.slots or any(len(b) != 6 for b in self.fixed):
            raise ValueError("fixed needs at most `slots` rows of 6 values")


def _footprint_distance(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Distance ``[p]`` from points ``[p, 2]`` to the nearest of ``[b, 7]`` boxes."""
    if len(boxes) == 0:
        return np.full(len(points), np.inf)
    dx = points[:, None, 0] - boxes[:, 0]
    dy = points[:, None, 1] - boxes[:, 1]
    cos, sin = np.cos(boxes[:, 2]), np.sin(boxes[:, 2])
    qx = np.abs(cos * dx + sin * dy) - boxes[:, 3] / 2
    qy = np.abs(cos * dy - sin * dx) - boxes[:, 4] / 2
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)).min(1)


def _connected(distance: np.ndarray, cfg: LayoutConfig, side: int) -> bool:
    from scipy import ndimage

    free = distance >= cfg.inflate
    return ndimage.label(free.reshape(side, side))[1] == 1


def make_layout(cfg: LayoutConfig, index: int) -> np.ndarray:
    """One layout, ``[slots, 7]`` in ``COLUMNS`` order, padding rows zero."""
    layout = np.zeros((cfg.slots, len(COLUMNS)), dtype=np.float32)
    if cfg.fixed:
        layout[: len(cfg.fixed), :6] = np.asarray(cfg.fixed, dtype=np.float32)
        layout[: len(cfg.fixed), 6] = 1
        return layout
    rng = np.random.default_rng([cfg.seed, index])
    side = round(cfg.arena / 0.1)
    axis = (np.arange(side) + 0.5) * 0.1 - cfg.arena / 2
    points = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    target = int(rng.integers(cfg.boxes[0], cfg.boxes[1] + 1))
    boxes = np.zeros((0, len(COLUMNS)))
    distance = np.full(len(points), np.inf)  # to the boxes placed so far
    for _ in range(50 * max(target, 1)):
        if len(boxes) == target:
            break
        half = cfg.arena / 2 - 0.5
        box = np.array(
            [
                rng.uniform(-half, half),
                rng.uniform(-half, half),
                rng.uniform(-math.pi, math.pi),
                rng.uniform(*cfg.width),
                rng.uniform(*cfg.depth),
                rng.uniform(*cfg.height),
                1.0,
            ]
        )[None]
        if _footprint_distance(np.zeros((1, 2)), box)[0] < cfg.start_clearance:
            continue
        nearer = np.minimum(distance, _footprint_distance(points, box))
        if _connected(nearer, cfg, side):
            boxes, distance = np.concatenate((boxes, box)), nearer
    layout[: len(boxes)] = boxes
    return layout


def make_layouts(cfg: LayoutConfig, count: int) -> np.ndarray:
    """One layout per env of this process, ``[count, slots, 7]``."""
    offset = cfg.offset + rank_offset(count)
    # The scene library and the control ask for the same layouts in one run.
    key = (repr(cfg), count, offset)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = np.stack([make_layout(cfg, offset + i) for i in range(count)])
    return _CACHE[key].copy()


_CACHE: dict = {}


def rank_offset(count: int) -> int:
    """Give every distributed rank its own layouts."""
    import torch.distributed as dist

    return dist.get_rank() * count if dist.is_available() and dist.is_initialized() else 0


def scene_from_layout(layout: np.ndarray) -> Scene:
    objects = []
    for slot, (x, y, yaw, width, depth, height, valid) in enumerate(layout.tolist()):
        if valid:
            position, size = (x, y, height / 2), (width, depth, height)
        else:
            position, yaw, size = (float(slot), 0.0, PARKED_Z), 0.0, (0.2, 0.2, 0.2)
        objects.append(
            BoxSceneObject(
                width=size[0],
                depth=size[1],
                height=size[2],
                translation=position,
                rotation=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
                options=ObjectOptions(fix_base_link=True, color=(0.85, 0.55, 0.3)),
            )
        )
    return Scene(objects=objects)


@dataclass
class NavigationSceneLibConfig(SceneLibConfig):
    """Generates one layout per env when the scene library is built."""

    layout: LayoutConfig = field(default_factory=LayoutConfig)

    def build_scenes(self, num_envs: int) -> List[Scene]:
        return [scene_from_layout(row) for row in make_layouts(self.layout, num_envs)]
