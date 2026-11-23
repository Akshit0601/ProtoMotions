# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MaskedMimic prior inputs built from a steering command (no motion reference).

A MaskedMimic student trained with the local goal stream and a velocity command
expects these observation keys::

    masked_mimic_local_target_poses        [E, frames * bodies * 9]
    masked_mimic_local_target_masks        [E, frames * bodies * 2]
    masked_mimic_local_target_times        [E, frames]
    masked_mimic_local_target_poses_masks  [E, frames]
    masked_mimic_velocity_command          [E, 2]   heading-frame XY
    masked_mimic_velocity_command_mask     [E, 1]

During steering fine-tuning there is no reference clip. The velocity command
comes from the ``steering`` control namespace, and the local goals are one fixed
"stand upright" prompt: torso level at slot 0 and torso at standing height at
+0.5 s / +1.0 s, with every other body hidden. ``upright_local_goal`` builds
those tensors once through the training kernels (``compute_local_target_poses``
and friends), so their layout and features match training exactly. The
``broadcast_*`` kernels then expand them to every env.
"""

from typing import Dict, Sequence

import torch
from torch import Tensor

from protomotions.envs.context_views import EnvContext
from protomotions.envs.obs.masked_mimic import (
    compute_local_target_poses,
    compute_target_masks_only,
)
from protomotions.utils import rotations


def upright_local_goal(
    num_bodies: int,
    conditionable_body_ids: Sequence[int],
    anchor_body_index: int,
    standing_height: float,
    frames: int = 5,
    height_slots: Sequence[int] = (1, 2),
    height_times: Sequence[float] = (0.5, 1.0),
    rotation_slot: int = 0,
) -> Dict[str, Tensor]:
    """The fixed upright prompt as single-row [1, ...] observation tensors.

    Mirrors what ``MaskedMimicTaskControl``'s steering mode packs (an anchor
    heading goal plus torso-height goals), copied into the local stream.
    """
    ids = list(conditionable_body_ids)
    if anchor_body_index not in ids:
        raise ValueError("The anchor must be a conditionable body")
    anchor_slot = ids.index(anchor_body_index)
    pos = torch.zeros(1, frames, num_bodies, 3)
    rot = torch.zeros(1, frames, num_bodies, 4)
    rot[..., 3] = 1.0  # identity, w-last: upright and heading-aligned
    masks = torch.zeros(1, frames, len(ids), 2, dtype=torch.bool)
    times = torch.zeros(1, frames)
    masks[:, rotation_slot, anchor_slot, 1] = True
    for slot, t in zip(height_slots, height_times):
        pos[:, slot, anchor_body_index, 2] = standing_height
        masks[:, slot, anchor_slot, 0] = True
        times[:, slot] = t
    bodies_masks = masks.flatten(1)
    frame_masks = masks.flatten(2).any(-1)
    body_ids = torch.tensor(ids)
    poses = compute_local_target_poses(
        body_ids,
        masked_mimic_ref_pos=pos,
        masked_mimic_ref_rot=rot,
        masked_mimic_target_bodies_masks=bodies_masks,
        masked_mimic_target_poses_masks=frame_masks,
        anchor_body_index=anchor_body_index,
    )
    return {
        "poses": poses,
        "masks": compute_target_masks_only(
            body_ids, masked_mimic_target_bodies_masks=bodies_masks
        ),
        "times": times,
        "frame_masks": frame_masks.float(),
    }


def broadcast_constant(
    tar_speed: Tensor = EnvContext.steering.tar_speed,
    value: Tensor = None,
) -> Tensor:
    """Expand a fixed [1, D] (or [D]) tensor to [E, D]; ``tar_speed`` only sizes it."""
    value = value.to(tar_speed.device)
    if value.ndim == 1:
        value = value.unsqueeze(0)
    return value.expand(tar_speed.shape[0], -1).clone()


def compute_steering_velocity_command(
    anchor_rot: Tensor = EnvContext.current.anchor_rot,
    tar_dir: Tensor = EnvContext.steering.tar_dir,
    tar_speed: Tensor = EnvContext.steering.tar_speed,
) -> Tensor:
    """The commanded planar velocity in the anchor heading frame [E, 2].

    The same frame as ``compute_masked_mimic_velocity_command_obs``; wrap with
    ``sensed(..., "noisy")`` so the heading comes from the noisy IMU.
    """
    vel = tar_dir * tar_speed.unsqueeze(-1)
    vel3 = torch.cat([vel, torch.zeros_like(vel[..., :1])], dim=-1)
    heading_inv = rotations.calc_heading_quat_inv(anchor_rot, True)
    return rotations.quat_rotate(heading_inv, vel3, True)[..., :2]
