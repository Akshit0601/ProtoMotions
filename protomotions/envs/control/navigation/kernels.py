# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernels of the navigation recipe: two terminations, and the empty scene the
frozen teacher is shown (its box tokens were not trained for avoidance)."""

from __future__ import annotations

import torch
from torch import Tensor

from protomotions.envs.context_views import EnvContext


def navigation_down_seconds(
    down_seconds: Tensor = EnvContext.navigation.down_seconds,
) -> Tensor:
    """How long the robot has been fallen without a break."""
    return down_seconds


def navigation_stuck_seconds(
    stuck_seconds: Tensor = EnvContext.navigation.stuck_seconds,
) -> Tensor:
    """How long the robot has stayed in place although its goal is elsewhere."""
    return stuck_seconds


def hidden_scene_box_corners(
    valid: Tensor = EnvContext.scene_boxes.valid, slots: int = 2
) -> Tensor:
    """``scene_box_corners`` of a scene without boxes, ``[E, slots, 24]``."""
    return torch.zeros(valid.shape[0], slots, 24, device=valid.device)


def hidden_scene_box_mask(
    valid: Tensor = EnvContext.scene_boxes.valid, slots: int = 2
) -> Tensor:
    """``scene_box_mask`` of a scene without boxes, ``[E, slots]`` bool."""
    return torch.zeros(valid.shape[0], slots, dtype=torch.bool, device=valid.device)
