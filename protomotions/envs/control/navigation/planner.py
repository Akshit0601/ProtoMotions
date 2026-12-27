# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched grid planner over box layouts. Pure tensor functions, CPU or GPU.

Everything is in an env's own frame: the arena is the square
``[-size/2, size/2]^2``, boxes are ``[n, B, 6]`` rows ``(x, y, yaw, width,
depth, valid)``.

1. :func:`cost_map`: the price of a metre at every cell. 1 in the open, rising
   near a box, high inside the inflated zone. It is finite everywhere, so a
   robot that ended up touching a box still has a way out.
2. :func:`distance_field`: the cheapest cost to the goal from every cell of an
   8-connected grid. Solved by directional sweeps: along a line, the best way
   to come from any cell behind is one cumulative minimum, so a sweep crosses
   the whole arena at once and a few rounds converge.
3. :func:`trace`: follow the field from the start to the goal cell.
4. :func:`shortcut`: replace the cell chain by a few straight segments. A
   shortcut is taken only when it costs no more than the chain it replaces, so
   it can cut through free space but not through an inflated box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional

import torch
from torch import Tensor

UNREACHED = 2000.0  # more than any real path costs, small enough for float32
_NEIGHBOURS = tuple(
    (dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
)


@dataclass
class PlannerConfig:
    arena: float = 10.0  # m, side of the square
    cell: float = 0.1  # m
    # Body centre to box surface: closer than this counts as blocked.
    inflate: float = 0.45
    # Between ``inflate`` and this, a metre costs up to 1 + soft_cost.
    soft_radius: float = 0.8
    soft_cost: float = 2.0
    inflated_cost: float = 20.0
    box_cost: float = 100.0
    max_segments: int = 8  # straight segments per goal
    max_cells: int = 256  # longest traced chain
    chunk: int = 256  # envs per batch in ``shortcut`` (memory)

    def __post_init__(self):
        if not 0 < self.cell < self.inflate < self.soft_radius < self.arena / 2:
            raise ValueError("Need 0 < cell < inflate < soft_radius < arena / 2")
        if not 1 < self.inflated_cost < self.box_cost:
            raise ValueError("Need 1 < inflated_cost < box_cost")
        if self.max_segments < 1 or self.chunk < 1:
            raise ValueError("max_segments and chunk must be positive")
        if self.max_cells < 2 or self.max_cells & (self.max_cells - 1):
            raise ValueError("max_cells must be a power of two")

    @property
    def cells(self) -> int:
        return round(self.arena / self.cell)


class Plan(NamedTuple):
    """``points[:, 0]`` is the start; rows past ``count`` repeat the last point."""

    points: Tensor  # [n, P, 2]
    count: Tensor  # [n] points in use, >= 2
    complete: Tensor  # [n] False when max_segments ran out before the goal


# ------------------------------------------------------------------- geometry


def box_distance(points: Tensor, boxes: Tensor) -> Tensor:
    """Signed XY distance ``[n, *, B]`` from ``points`` ``[n, *, 2]`` to each
    footprint: negative inside, ``inf`` for padding boxes."""
    view = (boxes.shape[0], *([1] * (points.ndim - 2)), boxes.shape[1])
    x, y, yaw, width, depth, valid = (boxes[..., k].view(view) for k in range(6))
    dx, dy = points[..., 0:1] - x, points[..., 1:2] - y
    cos, sin = yaw.cos(), yaw.sin()
    qx = (cos * dx + sin * dy).abs() - width / 2
    qy = (cos * dy - sin * dx).abs() - depth / 2
    outside = torch.hypot(qx.clamp_min(0), qy.clamp_min(0))
    distance = outside + torch.maximum(qx, qy).clamp_max(0)
    return torch.where(valid > 0, distance, math.inf)


def clearance(points: Tensor, boxes: Tensor) -> Tensor:
    """Signed distance ``[n, *]`` to the nearest box (``inf`` without boxes)."""
    return box_distance(points, boxes).amin(-1)


def metre_cost(distance: Tensor, cfg: PlannerConfig) -> Tensor:
    ramp = ((cfg.soft_radius - distance) / (cfg.soft_radius - cfg.inflate)).clamp(0, 1)
    cost = 1.0 + cfg.soft_cost * ramp.square()
    cost = torch.where(distance < cfg.inflate, cfg.inflated_cost, cost)
    return torch.where(distance < 0, cfg.box_cost, cost)


def cell_centers(cfg: PlannerConfig, device=None) -> Tensor:
    """``[G, G, 2]``, indexed ``[row (y), column (x)]``."""
    axis = (torch.arange(cfg.cells, device=device) + 0.5) * cfg.cell - cfg.arena / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x, y), -1)


def cell_index(points: Tensor, cfg: PlannerConfig) -> Tensor:
    """Flat cell index of ``[..., 2]`` points, clamped into the arena."""
    index = ((points + cfg.arena / 2) / cfg.cell).floor().long()
    index = index.clamp(0, cfg.cells - 1)
    return index[..., 1] * cfg.cells + index[..., 0]


def cost_map(boxes: Tensor, cfg: PlannerConfig) -> Tensor:
    """``[n, G, G]``, computed in chunks (one call per run, for every env)."""
    centers = cell_centers(cfg, boxes.device).reshape(1, -1, 2)
    maps = [
        metre_cost(clearance(centers.expand(len(part), -1, -1), part), cfg)
        for part in boxes.split(cfg.chunk)
    ]
    return torch.cat(maps).view(len(boxes), cfg.cells, cfg.cells)


# ---------------------------------------------------------------------- field


@lru_cache(maxsize=8)
def _lanes(cells: int, slope: int, device: str):
    """Lay the diagonals of one slope out as rows.

    ``take[k, t]`` is the flat cell at row ``t`` of lane ``k``; lanes wrap
    around the grid, and ``broken[k, t]`` marks the steps that do.
    """
    t = torch.arange(cells, device=device)
    k = t[:, None]
    column = (k + slope * t) % cells
    take = (t * cells + column).reshape(-1)
    give = torch.empty_like(take)
    give[take] = torch.arange(cells * cells, device=device)
    broken = (column[:, 1:] - column[:, :-1]) != slope
    return take, give, broken


def _cumulative(cost: Tensor, step: float, broken: Optional[Tensor] = None) -> Tensor:
    edge = 0.5 * (cost[..., 1:] + cost[..., :-1]) * step
    if broken is not None:
        edge = torch.where(broken, UNREACHED, edge)
    return torch.cat((torch.zeros_like(cost[..., :1]), edge.cumsum(-1)), -1)


def _sweep(value: Tensor, total: Tensor) -> Tensor:
    """Relax along the last axis, both ways."""
    value = (value - total).cummin(-1).values + total
    back = (value + total).flip(-1).cummin(-1).values.flip(-1)
    return back - total


def distance_field(cost: Tensor, initial: Tensor, cfg: PlannerConfig) -> Tensor:
    """Cheapest cost to the goal from every cell, ``[n, G, G]``.

    ``initial`` holds the terminal cost at the goal cells and ``UNREACHED``
    elsewhere.
    """
    n, cells, device = len(cost), cfg.cells, str(cost.device)
    rows = _cumulative(cost, cfg.cell)
    columns = _cumulative(cost.transpose(1, 2), cfg.cell)
    diagonals = []
    for slope in (1, -1):
        take, give, broken = _lanes(cells, slope, device)
        lanes = cost.flatten(1)[:, take].view(n, cells, cells)
        total = _cumulative(lanes, cfg.cell * math.sqrt(2.0), broken)
        diagonals.append((take, give, total))
    value = initial
    for _ in range(4 * cells):
        before = value
        value = torch.minimum(value, _sweep(value, rows))
        across = _sweep(value.transpose(1, 2), columns).transpose(1, 2)
        value = torch.minimum(value, across)
        for take, give, total in diagonals:
            lanes = value.flatten(1)[:, take].view(n, cells, cells)
            swept = _sweep(lanes, total).flatten(1)[:, give].view_as(value)
            value = torch.minimum(value, swept)
        if not bool(((before - value) > 5e-3).any()):
            break
    return value


def point_goal(goal: Tensor, cfg: PlannerConfig) -> Tensor:
    """Terminal cost of a point goal ``[n, 2]``: 0 at its cell."""
    initial = goal.new_full((len(goal), cfg.cells * cfg.cells), UNREACHED)
    initial.scatter_(1, cell_index(goal, cfg)[:, None], 0.0)
    return initial.view(-1, cfg.cells, cfg.cells)


def direction_goal(start: Tensor, direction: Tensor, cfg: PlannerConfig) -> Tensor:
    """Terminal cost of "keep going this way": any cell of the arena's border.

    A border cell is worth more the further along ``direction`` it lies and
    less the further it is off the straight line from ``start``.
    """
    offset = cell_centers(cfg, start.device)[None] - start[:, None, None]
    along = (offset * direction[:, None, None]).sum(-1)
    side = offset[..., 0] * direction[:, 1, None, None]
    side = (side - offset[..., 1] * direction[:, 0, None, None]).abs()
    initial = 1.5 * (2 * cfg.arena - along) + 2.0 * side
    border = torch.ones_like(initial[0], dtype=torch.bool)
    border[1:-1, 1:-1] = False
    return torch.where(border, initial, UNREACHED)


# ----------------------------------------------------------------------- path


def trace(field: Tensor, cost: Tensor, start: Tensor, cfg: PlannerConfig) -> Tensor:
    """Flat cell indices ``[n, max_cells]`` from ``start``'s cell to the goal,
    which repeats once reached. Pointer doubling: every cell points at its best
    neighbour, and squaring that map covers 256 steps in 8 rounds."""
    n, cells = len(field), cfg.cells
    here = torch.arange(cells * cells, device=field.device).view(cells, cells)
    best, pointer = field.clone(), here.expand(n, -1, -1).clone()
    # The neighbour whose value plus the step is lowest; only strictly lower
    # values qualify, so a goal cell keeps pointing at itself.
    reach = torch.full_like(field, math.inf)
    for dy, dx in _NEIGHBOURS:
        inner = (slice(max(0, -dy), cells - max(0, dy)), slice(max(0, -dx), cells - max(0, dx)))
        other = (slice(max(0, dy), cells + min(0, dy)), slice(max(0, dx), cells + min(0, dx)))
        near = field[(slice(None), *other)]
        step = 0.5 * cfg.cell * math.hypot(dy, dx)
        via = near + step * (cost[(slice(None), *inner)] + cost[(slice(None), *other)])
        at = (slice(None), *inner)
        better = (via < reach[at]) & (near < best[at] - 1e-3) & (via < best[at] + 2e-2)
        reach[at] = torch.where(better, via, reach[at])
        pointer[at] = torch.where(better, here[other].expand_as(near), pointer[at])
    jump = pointer.flatten(1)
    chain = cell_index(start, cfg)[:, None]
    while chain.shape[1] < cfg.max_cells:
        chain = torch.cat((chain, jump.gather(1, chain)), 1)
        jump = jump.gather(1, jump)
    return chain


def shortcut(
    chain: Tensor,
    field: Tensor,
    boxes: Tensor,
    start: Tensor,
    goal: Optional[Tensor],
    cfg: PlannerConfig,
) -> Plan:
    """At most ``max_segments`` straight segments along the traced chain."""
    parts = [
        _shortcut(
            chain[i : i + cfg.chunk],
            field[i : i + cfg.chunk],
            boxes[i : i + cfg.chunk],
            start[i : i + cfg.chunk],
            None if goal is None else goal[i : i + cfg.chunk],
            cfg,
        )
        for i in range(0, len(chain), cfg.chunk)
    ]
    return Plan(*(torch.cat(values) for values in zip(*parts)))


def _shortcut(chain, field, boxes, start, goal, cfg) -> Plan:
    n, device = len(chain), chain.device
    rows = torch.arange(n, device=device)
    # Every second cell is enough to choose corners from; the end is kept.
    keep = torch.arange(1, cfg.max_cells, 2, device=device)
    chain = torch.cat((chain[:, :1], chain[:, keep]), 1)
    points = cell_centers(cfg, device).view(-1, 2)[chain]
    value = field.flatten(1).gather(1, chain)
    points[:, 0] = start
    ended = chain == chain[:, -1:]
    if goal is not None:
        points = torch.where(ended[..., None], goal[:, None], points)
        points[:, 0] = start
    size = chain.shape[1]
    last = ended.long().argmax(1).clamp_min(1)  # first index at the goal
    order = torch.arange(size, device=device)
    fraction = (torch.arange(64, device=device) + 0.5) / 64
    free = clearance(points, boxes) >= cfg.inflate
    at = torch.zeros(n, dtype=torch.long, device=device)
    corners, count = [start], torch.ones(n, dtype=torch.long, device=device)
    for _ in range(cfg.max_segments):
        origin = points[rows, at]
        delta = points - origin[:, None]
        samples = origin[:, None, None] + fraction[:, None] * delta[:, :, None]
        gap = clearance(samples.flatten(1, 2), boxes).view(n, size, 64)
        length = delta.norm(dim=-1)
        price = metre_cost(gap, cfg).mean(-1) * length
        saved = value[rows, at][:, None] - value
        fits = price <= 1.02 * saved + 0.05
        # Between two free points, never clip a corner of the inflated zone.
        grazes = gap.amin(-1) < cfg.inflate - 0.02
        fits &= ~(grazes & free & free[rows, at][:, None])
        ahead = (order[None] > at[:, None]) & (order[None] <= last[:, None])
        # The next chain point always qualifies, so every round moves on.
        fits |= order[None] == at[:, None] + 1
        chosen = torch.where(fits & ahead, order[None], -1).amax(1)
        moving = at < last
        at = torch.where(moving, chosen, at)
        corners.append(points[rows, at])
        count += moving.long()
    return Plan(torch.stack(corners, 1), count.clamp_min(2), at >= last)


def plan_leg(
    field: Tensor,
    cost: Tensor,
    boxes: Tensor,
    start: Tensor,
    goal: Optional[Tensor],
    cfg: PlannerConfig,
) -> Plan:
    """The path from ``start`` ``[n, 2]`` down ``field``; ``goal`` None ends at
    the field's own goal cell (a direction goal)."""
    return shortcut(trace(field, cost, start, cfg), field, boxes, start, goal, cfg)


def join(first: Plan, second: Plan, use_second: Tensor) -> Plan:
    """``first`` followed by ``second`` (which starts where ``first`` ends).

    ``second`` is dropped where ``use_second`` is False or ``first`` is
    incomplete.
    """
    use = use_second & first.complete
    tail = second.points[:, 1:]
    size = first.points.shape[1] + tail.shape[1]
    index = torch.arange(size, device=tail.device).expand(len(tail), -1)
    total = first.count + torch.where(use, second.count - 1, 0)
    index = torch.minimum(index, total[:, None] - 1)
    # Position in cat(first, tail): past first.count, jump to the tail.
    skip = first.points.shape[1] - first.count
    index = torch.where(index >= first.count[:, None], index + skip[:, None], index)
    points = torch.cat((first.points, tail), 1)
    points = points.gather(1, index[..., None].expand(-1, -1, 2))
    complete = first.complete & (second.complete | ~use_second)
    return Plan(points, total, complete)


def polyline_length(points: Tensor) -> Tensor:
    return (points[:, 1:] - points[:, :-1]).norm(dim=-1).sum(-1)
