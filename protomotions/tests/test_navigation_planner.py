# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layouts, goals and the grid planner. ``scripts/check_teacher.py plan`` runs the
same properties over thousands of scenes."""

import math

import numpy as np
import pytest
import torch

from protomotions.envs.control.navigation import planner as grid
from protomotions.envs.control.navigation.goals import (
    NavigationGoalsConfig,
    sample_velocity,
    sample_waypoints,
)
from protomotions.envs.control.navigation.layouts import (
    PARKED_Z,
    LayoutConfig,
    NavigationSceneLibConfig,
    make_layouts,
)

CFG = grid.PlannerConfig()
BOX = (2.0, 0.0, 0.3, 0.6, 1.0, 1.5)


def _rows(layout):
    return torch.as_tensor(layout)[..., [0, 1, 2, 3, 4, 6]]


def _clearance(points, boxes):
    part = torch.linspace(0, 1, 100)[None, None, :, None]
    step = (points[:, 1:] - points[:, :-1])[:, :, None]
    return grid.clearance((points[:, :-1, None] + part * step).flatten(1, 2), boxes)


def test_layouts_depend_only_on_the_seed_and_the_number():
    whole = make_layouts(LayoutConfig(seed=3), 6)
    np.testing.assert_array_equal(make_layouts(LayoutConfig(seed=3, offset=2), 4), whole[2:])
    assert not np.array_equal(make_layouts(LayoutConfig(seed=4), 6), whole)
    valid = _rows(whole)
    centre = grid.clearance(torch.zeros(6, 1, 2), valid)
    assert (centre >= 1.0 - 1e-5).all()


def test_scenes_have_the_layouts_boxes_and_the_same_count_everywhere():
    layout = LayoutConfig(seed=1, boxes=(0, 8))
    scenes = NavigationSceneLibConfig(layout=layout).build_scenes(5)
    rows = make_layouts(layout, 5)
    assert {len(scene.objects) for scene in scenes} == {8}
    for scene, boxes in zip(scenes, rows):
        for obj, box in zip(scene.objects, boxes):
            position = [float(v) for v in obj.translation.reshape(-1)[:3]]
            if box[6]:
                assert position == pytest.approx([box[0], box[1], box[5] / 2])
                assert (obj.width, obj.depth, obj.height) == pytest.approx(tuple(box[3:6]))
            else:
                assert position[2] == PARKED_Z


def test_path_goes_round_a_box_and_ends_on_the_goal():
    boxes = _rows(make_layouts(LayoutConfig(fixed=(BOX,)), 1))
    cost = grid.cost_map(boxes, CFG)
    start, goal = torch.tensor([[0.0, 0.0]]), torch.tensor([[4.0, 0.0]])
    field = grid.distance_field(cost, grid.point_goal(goal, CFG), CFG)
    plan = grid.plan_leg(field, cost, boxes, start, goal, CFG)
    assert bool(plan.complete)
    torch.testing.assert_close(plan.points[:, 0], start)
    torch.testing.assert_close(plan.points[:, -1], goal)
    assert _clearance(plan.points, boxes).min() >= CFG.inflate - 0.05
    # The planner trades a little length for more room than the bare margin.
    assert 4.0 < float(grid.polyline_length(plan.points)) < 5.2


def test_a_robot_against_a_box_is_led_out():
    boxes = _rows(make_layouts(LayoutConfig(fixed=(BOX,)), 1))
    cost = grid.cost_map(boxes, CFG)
    start, goal = torch.tensor([[1.45, 0.0]]), torch.tensor([[4.0, 0.0]])
    assert 0 < float(grid.clearance(start[:, None], boxes)) < CFG.inflate
    field = grid.distance_field(cost, grid.point_goal(goal, CFG), CFG)
    plan = grid.plan_leg(field, cost, boxes, start, goal, CFG)
    assert bool(plan.complete) and _clearance(plan.points, boxes).min() > 0


def test_velocity_path_detours_and_carries_on():
    boxes = _rows(make_layouts(LayoutConfig(fixed=(BOX,)), 1))
    cost = grid.cost_map(boxes, CFG)
    start, way = torch.zeros(1, 2), torch.tensor([[1.0, 0.0]])
    field = grid.distance_field(cost, grid.direction_goal(start, way, CFG), CFG)
    chain = grid.trace(field, cost, start, CFG)
    end = grid.cell_centers(CFG, "cpu").view(-1, 2)[chain[:, -1]]
    plan = grid.shortcut(chain, field, boxes, start, end, CFG)
    assert _clearance(plan.points, boxes).min() >= CFG.inflate - 0.05
    assert float(end[0, 0]) > 4.8 and abs(float(end[0, 1])) < 1.5


def test_sampled_goals_are_free_inside_and_have_growing_deadlines():
    goals = NavigationGoalsConfig()
    generator = torch.Generator().manual_seed(0)
    boxes = _rows(make_layouts(LayoutConfig(seed=5), 16))
    drawn = sample_waypoints(torch.zeros(16, 2), boxes, CFG.arena, goals, generator)
    for row in range(16):
        n = int(drawn.count[row])
        points = drawn.points[row : row + 1, :n]
        assert grid.clearance(points, boxes[row : row + 1]).min() >= goals.clearance - 1e-5
        assert points.abs().max() <= CFG.arena / 2 - goals.border + 1e-5
        assert (torch.diff(drawn.seconds[row, :n], prepend=torch.zeros(1)) > 0).all()
    command, seconds = sample_velocity(torch.zeros(200, 2), CFG.arena, goals, generator)
    speed = command.norm(dim=-1)
    assert ((speed < 1e-6) | ((speed > 0.39) & (speed < 2.01))).all()
    assert (seconds > 0).all()


def test_goal_config_refuses_two_goal_kinds():
    with pytest.raises(ValueError, match="not both"):
        NavigationGoalsConfig(
            fixed_waypoints=((1.0, 0.0, 2.0),), fixed_velocity=(1.0, 0.0)
        ).validate()
    assert math.isfinite(NavigationGoalsConfig().slack_seconds)
