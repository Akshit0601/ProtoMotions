# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-world geometry of static scene boxes on the Newton/MuJoCo-Warp backend.

Newton compiles one MuJoCo model from world 0 and replicates it. Size and local
pose are then refreshed per world, but four things a static (world-attached)
geom is collided with are not, and stay world 0's in every world:

- ``geom_xpos`` / ``geom_xmat`` (data): a static geom's world pose is computed
  once, when the data is made, and skipped by the kinematics afterwards;
- ``geom_rbound`` and ``geom_aabb`` (model): the bounds of the broadphase's
  sphere and oriented-box filters.

:func:`static_box_geometry` computes the four from the Newton shapes, so the
simulator can write them right after building the solver. NumPy only: no solver
is needed to test it.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class StaticBoxGeometry(NamedTuple):
    """The entries to write, one row per (world, geom) pair of a static box."""

    world: np.ndarray  # [n]
    geom: np.ndarray  # [n]
    xpos: np.ndarray  # [n, 3]
    xmat: np.ndarray  # [n, 3, 3]
    rbound: np.ndarray  # [n]
    half_extents: np.ndarray  # [n, 3]: the aabb size; its centre is the origin


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    """``[n, 4]`` xyzw quaternions -> ``[n, 3, 3]`` rotation matrices."""
    x, y, z, w = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).T
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), -1, 0)


def static_box_geometry(
    geom_to_shape: np.ndarray,
    shape_body: np.ndarray,
    shape_world: np.ndarray,
    shape_transform: np.ndarray,
    shape_scale: np.ndarray,
) -> StaticBoxGeometry:
    """World pose and bounds of every static box that belongs to one world.

    Args:
        geom_to_shape: ``[worlds, geoms]`` Newton shape index, -1 for none.
        shape_body: ``[shapes]`` body index, -1 for static shapes.
        shape_world: ``[shapes]`` world index, -1 for global shapes (the ground).
        shape_transform: ``[shapes, 7]`` position + xyzw quaternion.
        shape_scale: ``[shapes, 3]`` half extents of the boxes.
    """
    present = geom_to_shape >= 0
    shape = np.where(present, geom_to_shape, 0)
    static = present & (shape_body[shape] < 0) & (shape_world[shape] >= 0)
    world, geom = np.nonzero(static)
    shape = shape[world, geom]
    if not np.array_equal(shape_world[shape], world):
        raise ValueError("a static scene box is mapped to another env's world")
    half = shape_scale[shape].astype(np.float32)
    return StaticBoxGeometry(
        world=world,
        geom=geom,
        xpos=shape_transform[shape, :3].astype(np.float32),
        xmat=quat_xyzw_to_matrix(shape_transform[shape, 3:7]).astype(np.float32),
        rbound=np.linalg.norm(half, axis=-1),
        half_extents=half,
    )


__all__ = ["StaticBoxGeometry", "quat_xyzw_to_matrix", "static_box_geometry"]
