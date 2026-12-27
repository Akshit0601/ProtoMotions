# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An environment whose episodes start standing, where a control says.

Tracking episodes start from a pose of the reference clip. A navigation episode
starts from the robot's default standing pose at its scene, moved and turned by
the control component's ``start_pose(env_ids)``: ``(xy offset [n, 2], yaw [n])``.
"""

from __future__ import annotations

import torch

from protomotions.envs.base_env.env import BaseEnv
from protomotions.utils import rotations


class NavigationEnv(BaseEnv):
    """``BaseEnv`` that always resets into the standing pose; see the module."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        owners = [
            component
            for component in self.control_manager.components.values()
            if hasattr(component, "start_pose")
        ]
        if len(owners) != 1:
            raise ValueError("NavigationEnv needs exactly one control with start_pose()")
        self._pose = _StandingStart(self._pose, owners[0])

    def reset(
        self,
        env_ids=None,
        sample_flat=False,
        force_default_mask=None,
        disable_motion_resample=False,
    ):
        count = self.num_envs if env_ids is None else len(env_ids)
        standing = torch.ones(count, dtype=torch.bool, device=self.device)
        return super().reset(env_ids, sample_flat, standing, disable_motion_resample)


class _StandingStart:
    """The env's reset pose, moved and turned about the vertical."""

    def __init__(self, pose, control):
        self._inner = pose
        self._control = control

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def compute(self, env_ids, *args, **kwargs):
        states, objects = self._inner.compute(env_ids, *args, **kwargs)
        offset, yaw = self._control.start_pose(env_ids)
        states.root_pos[:, :2] += offset
        turn = rotations.heading_to_quat(yaw, w_last=True)
        states.root_rot[:] = rotations.quat_mul(turn, states.root_rot, True)
        return states, objects
