# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random navigation goals inside an obstacle arena. Pure tensor functions, in
the env's own frame (see ``planner.py``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor

from protomotions.envs.control.navigation.planner import clearance


@dataclass
class NavigationGoalsConfig:
    """What an episode asks for: waypoints with deadlines, or a velocity."""

    max_waypoints: int = 5
    waypoints: Tuple[int, int] = (1, 5)  # per task, inclusive
    leg: Tuple[float, float] = (1.5, 6.0)  # m between waypoints
    # A deadline allows ``detour * straight distance / speed + slack_seconds``.
    speed: Tuple[float, float] = (0.5, 2.5)  # m/s
    detour: float = 1.15
    slack_seconds: float = 0.5
    clearance: float = 0.55  # m from a waypoint to the nearest box
    border: float = 0.6  # m kept between a goal and the arena's edge

    velocity_share: float = 0.5  # of episodes
    velocity_speed: Tuple[float, float] = (0.4, 2.0)
    stop_share: float = 0.1  # of velocity commands
    command_seconds: Tuple[float, float] = (2.0, 6.0)

    hold_seconds: Tuple[float, float] = (0.5, 2.0)  # at the last waypoint
    change_per_second: float = 0.03  # chance of new waypoints mid-task

    # Fixed goals for inference, in the robot's frame at reset (+x ahead, +y
    # left). Waypoints are (x, y, deadline in seconds since reset).
    fixed_waypoints: Tuple[Tuple[float, float, float], ...] = ()
    fixed_velocity: Optional[Tuple[float, float]] = None

    @property
    def fixed(self) -> bool:
        return bool(self.fixed_waypoints) or self.fixed_velocity is not None

    def validate(self) -> None:
        low, high = self.waypoints
        if not 1 <= low <= high <= self.max_waypoints:
            raise ValueError("waypoints must be (low, high) within 1..max_waypoints")
        for name in ("leg", "speed", "velocity_speed", "command_seconds"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"{name} must be (low, high) with 0 < low <= high")
        if self.fixed_waypoints and self.fixed_velocity is not None:
            raise ValueError("Give fixed waypoints or a fixed velocity, not both")
        if any(len(w) != 3 or w[2] <= 0 for w in self.fixed_waypoints):
            raise ValueError("fixed waypoints are (x, y, seconds) with seconds > 0")


class Waypoints(NamedTuple):
    points: Tensor  # [n, W, 2]; rows past ``count`` repeat the last one
    seconds: Tensor  # [n, W] deadlines, from now
    count: Tensor  # [n]


def _uniform(shape, low, high, device, generator) -> Tensor:
    return low + (high - low) * torch.rand(shape, device=device, generator=generator)


def _first_valid(points: Tensor, valid: Tensor) -> Tensor:
    """The first valid candidate per row; the arena's centre when none is
    (layouts keep it clear)."""
    chosen = points[torch.arange(len(points), device=points.device), valid.long().argmax(1)]
    return torch.where(valid.any(1)[:, None], chosen, 0.0)


def sample_waypoints(
    start: Tensor,
    boxes: Tensor,
    arena: float,
    cfg: NavigationGoalsConfig,
    generator: Optional[torch.Generator] = None,
) -> Waypoints:
    """A chain of free points from ``start`` ``[n, 2]``."""
    n, device, half = len(start), start.device, arena / 2 - cfg.border
    low, high = cfg.waypoints
    count = torch.randint(low, high + 1, (n,), device=device, generator=generator)
    speed = _uniform((n,), *cfg.speed, device, generator)
    previous, elapsed = start, torch.zeros(n, device=device)
    points, seconds = [], []
    for index in range(cfg.max_waypoints):
        angle = _uniform((n, 48), -math.pi, math.pi, device, generator)
        radius = _uniform((n, 48), *cfg.leg, device, generator)
        near = previous[:, None] + radius[..., None] * torch.stack(
            (angle.cos(), angle.sin()), -1
        )
        # Fall back to anywhere free when no leg of the right length fits.
        anywhere = _uniform((n, 48, 2), -half, half, device, generator)
        candidates = torch.cat((near, anywhere), 1)
        valid = (candidates.abs() <= half).all(-1)
        valid &= clearance(candidates, boxes) >= cfg.clearance
        valid &= (candidates - previous[:, None]).norm(dim=-1) >= min(1.0, cfg.leg[0])
        used = index < count
        point = torch.where(used[:, None], _first_valid(candidates, valid), previous)
        leg = (point - previous).norm(dim=-1)
        elapsed = elapsed + used * (cfg.detour * leg / speed + cfg.slack_seconds)
        points.append(point)
        seconds.append(elapsed)
        previous = point
    return Waypoints(torch.stack(points, 1), torch.stack(seconds, 1), count)


def sample_velocity(
    start: Tensor,
    arena: float,
    cfg: NavigationGoalsConfig,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """A velocity ``[n, 2]`` toward a random spot of the arena (so commands do
    not march the robot out of it), or a stop, and its duration ``[n]``."""
    n, device, half = len(start), start.device, arena / 2 - cfg.border
    delta = _uniform((n, 2), -half, half, device, generator) - start
    distance = delta.norm(dim=-1, keepdim=True)
    direction = torch.where(
        distance > 0.3, delta / distance.clamp_min(1e-6), delta.new_tensor([1.0, 0.0])
    )
    speed = _uniform((n, 1), *cfg.velocity_speed, device, generator)
    stop = torch.rand((n, 1), device=device, generator=generator) < cfg.stop_share
    seconds = _uniform((n,), *cfg.command_seconds, device, generator)
    return torch.where(stop, 0.0, direction * speed), seconds
