# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference-free fall termination for locomotion tasks.

``anchor_height_error_value`` compares against a motion reference; this kernel
needs only the robot state, so it works with a steering control alone::

    "fall": TerminationRule(
        MdpComponent.from_kernel(torso_fall, min_height=0.45, max_tilt_deg=60.0)
    ),
"""

import math

import torch
from torch import Tensor

from protomotions.envs.context_views import EnvContext
from protomotions.utils import rotations


def torso_fall(
    rigid_body_pos: Tensor = EnvContext.current.rigid_body_pos,
    anchor_rot: Tensor = EnvContext.current.anchor_rot,
    anchor_idx: int = EnvContext.current.anchor_idx,
    progress_buf: Tensor = EnvContext.progress_buf,
    min_height: float = 0.45,
    max_tilt_deg: float = 60.0,
    grace_steps: int = 5,
) -> Tensor:
    """True when the anchor is low or tilted (after a short grace period).

    Height is measured from the lowest body, so it works on any terrain.
    Tilt is the angle between the anchor's up axis and world up.
    """
    height = rigid_body_pos[:, anchor_idx, 2] - rigid_body_pos[..., 2].amin(dim=-1)
    down = torch.zeros_like(anchor_rot[..., :3])
    down[..., 2] = -1.0
    gravity = rotations.quat_rotate_inverse(anchor_rot, down, True)
    # gravity_z = -cos(tilt)
    tilted = gravity[..., 2] > -math.cos(math.radians(max_tilt_deg))
    fallen = (height < min_height) | tilted
    return fallen & (progress_buf > grace_steps)
