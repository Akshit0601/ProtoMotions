# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference-free locomotion reward kernels for velocity steering.

Pure tensor functions whose parameter defaults are their context bindings, so a
recipe binds them with ``MdpComponent.from_kernel`` and passes only constants
(body indices, sigmas, default pose)::

    "track_lin_vel": MdpComponent.from_kernel(
        compute_track_lin_vel_xy_rew, meta=RewardMeta(weight=1.0), sigma=0.25
    ),

None of them reads a motion reference: commands come from the ``steering``
control namespace (world-frame ``tar_dir`` / ``tar_face_dir``, scalar
``tar_speed``) and state from the privileged ``current`` view.
"""

import torch
from torch import Tensor

from protomotions.envs.context_views import EnvContext
from protomotions.utils import rotations


def _gravity_in_body(anchor_rot: Tensor) -> Tensor:
    """World gravity direction expressed in the anchor frame [E, 3]."""
    down = torch.zeros_like(anchor_rot[..., :3])
    down[..., 2] = -1.0
    return rotations.quat_rotate_inverse(anchor_rot, down, True)


def compute_track_lin_vel_xy_rew(
    anchor_vel: Tensor = EnvContext.current.anchor_vel,
    tar_dir: Tensor = EnvContext.steering.tar_dir,
    tar_speed: Tensor = EnvContext.steering.tar_speed,
    sigma: float = 0.25,
) -> Tensor:
    """``exp(-|v_cmd - v_xy|^2 / sigma)`` on the anchor's planar velocity.

    The error norm is frame independent, so the world frame is used directly.
    A stop command (speed 0) rewards standing still.
    """
    cmd = tar_dir * tar_speed.unsqueeze(-1)
    err = (anchor_vel[..., :2] - cmd).square().sum(dim=-1)
    return torch.exp(-err / sigma)


def compute_track_progress_rew(
    anchor_vel: Tensor = EnvContext.current.anchor_vel,
    tar_dir: Tensor = EnvContext.steering.tar_dir,
    tar_speed: Tensor = EnvContext.steering.tar_speed,
    speed_threshold: float = 0.1,
) -> Tensor:
    """Fraction of the commanded speed achieved along ``tar_dir``, in [-1, 1].

    Zero for standing still, so unlike the exp kernel it gives standing no
    credit at low commanded speeds. Inactive (0) for stop commands.
    """
    along = (anchor_vel[..., :2] * tar_dir).sum(dim=-1)
    frac = along / tar_speed.clamp(min=speed_threshold)
    return frac.clamp(-1.0, 1.0) * (tar_speed >= speed_threshold).float()


def compute_track_heading_rew(
    anchor_rot: Tensor = EnvContext.current.anchor_rot,
    tar_face_dir: Tensor = EnvContext.steering.tar_face_dir,
    sigma: float = 0.25,
) -> Tensor:
    """``exp(-yaw_err^2 / sigma)``: anchor heading toward the commanded facing.

    Unlike ``compute_heading_velocity_rew`` this pays when the command is a stop.
    """
    face3 = torch.cat([tar_face_dir, torch.zeros_like(tar_face_dir[..., :1])], -1)
    local = rotations.quat_rotate(
        rotations.calc_heading_quat_inv(anchor_rot, True), face3, True
    )
    yaw_err = torch.atan2(local[..., 1], local[..., 0])
    return torch.exp(-yaw_err.square() / sigma)


def compute_upright_orientation_penalty(
    anchor_rot: Tensor = EnvContext.current.anchor_rot,
) -> Tensor:
    """``|projected_gravity_xy|^2``: 0 when the torso is level."""
    return _gravity_in_body(anchor_rot)[..., :2].square().sum(dim=-1)


def compute_lin_vel_z_penalty(
    anchor_vel: Tensor = EnvContext.current.anchor_vel,
) -> Tensor:
    """Squared vertical velocity of the anchor."""
    return anchor_vel[..., 2].square()


def compute_ang_vel_xy_penalty(
    anchor_rot: Tensor = EnvContext.current.anchor_rot,
    anchor_ang_vel: Tensor = EnvContext.current.anchor_ang_vel,
) -> Tensor:
    """Squared roll/pitch rate of the anchor (in its own frame)."""
    local = rotations.quat_rotate_inverse(anchor_rot, anchor_ang_vel, True)
    return local[..., :2].square().sum(dim=-1)


def compute_foot_slip_penalty(
    rigid_body_pos: Tensor = EnvContext.current.rigid_body_pos,
    rigid_body_vel: Tensor = EnvContext.current.rigid_body_vel,
    foot_ids: Tensor = None,
    contact_height: float = 0.04,
) -> Tensor:
    """Sum over feet of ``|v_foot_xy|^2`` while the foot is on the ground.

    A foot counts as in contact when it is within ``contact_height`` of the
    lowest body (terrain independent: no height map or contact sensor needed).
    """
    lowest = rigid_body_pos[..., 2].amin(dim=-1, keepdim=True)
    foot_z = rigid_body_pos[:, foot_ids, 2]
    contact = (foot_z - lowest) < contact_height
    slip = rigid_body_vel[:, foot_ids, :2].square().sum(dim=-1)
    return (slip * contact.float()).sum(dim=-1)


def compute_stand_still_penalty(
    dof_vel: Tensor = EnvContext.current.dof_vel,
    tar_speed: Tensor = EnvContext.steering.tar_speed,
    speed_threshold: float = 0.1,
) -> Tensor:
    """``sum |dq|`` while the commanded speed is below the threshold.

    Penalises fidgeting during a stop command without pulling the posture
    toward a fixed default pose (which would fight the pretrained stance).
    """
    return dof_vel.abs().sum(dim=-1) * (tar_speed < speed_threshold).float()
