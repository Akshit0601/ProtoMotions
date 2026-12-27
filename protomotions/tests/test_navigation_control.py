# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The navigator's control: the reused prompter is unchanged, the student sees only
raw goals and boxes, the teacher gets a path around them. Kinematic, no simulator."""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from examples.inference.metatron_navigator_control import (
    NavigatorTaskConfig,
    NavigatorTaskControl,
    NavigatorTeacherConfig,
    NavigatorTeacherControl,
)
from protomotions.envs.control.masked_mimic_tasks.controller import GetupRecoveryConfig
from protomotions.envs.control.mimic_control import MimicControl
from protomotions.envs.control.navigation import planner as grid
from protomotions.envs.control.navigation.goals import NavigationGoalsConfig
from protomotions.envs.control.navigation.layouts import LayoutConfig
from protomotions.tests.support.waypoint_prompts import (
    SlidingRobot,
    collect,
    g1_canvas,
    g1_inputs,
)

GOLDEN = Path(__file__).parent / "fixtures" / "waypoint_prompts.pt"
BOX = (2.0, 0.0, 0.0, 0.6, 1.0, 1.5)
WAYPOINTS = ((4.0, 0.0, 5.0), (4.0, 2.0, 8.0))


class _Reference:
    def __init__(self, count):
        self.origin = torch.zeros(count, 3)
        self.origin[:, 0] = 10.0 * torch.arange(count)

    def spawn_translation(self, env_ids):
        return self.origin[env_ids]


@pytest.fixture(autouse=True)
def no_reference_clip(monkeypatch):
    """The tracking reference the base control also publishes is not under test."""
    monkeypatch.setattr(MimicControl, "publish", lambda self, env_ids: {})


def _start(config_cls, control_cls, count=2, **settings):
    reference = _Reference(count)
    inputs = dataclasses.replace(
        g1_inputs(count, generator=torch.Generator().manual_seed(0)), reference=reference
    )
    settings.setdefault("goals", NavigationGoalsConfig(fixed_waypoints=WAYPOINTS))
    config = config_cls(
        canvas=g1_canvas(inputs.robot),
        getup=GetupRecoveryConfig(),
        status_print_interval_seconds=0.0,
        layout=LayoutConfig(fixed=(BOX,)),
        **settings,
    )
    control, rows = control_cls(config, inputs), torch.arange(count)
    robot = SlidingRobot(inputs, control)
    offset, yaw = control.start_pose(rows)
    robot.xy, robot.yaw = reference.origin[:, :2] + offset, yaw
    control.reset_rows(rows, robot.state())
    return control, robot, inputs


@pytest.mark.parametrize("kind", ["line", "random"])
def test_the_controllers_prompts_are_unchanged_by_the_refactor(kind):
    golden = torch.load(GOLDEN, weights_only=True)[kind]
    fresh = collect(kind)
    assert len(fresh) == len(golden)
    for new, old in zip(fresh, golden):
        assert new.keys() == old.keys()
        for key in old:
            torch.testing.assert_close(new[key], old[key], rtol=0, atol=1e-5, msg=key)


def test_student_sees_the_raw_waypoints_and_the_teacher_a_path_around_the_box():
    control, robot, _ = _start(NavigatorTeacherConfig, NavigatorTeacherControl)
    published = control.publish(None)
    student = published["masked_mimic.ref_pos"][:, :, robot.anchor, :2]
    origin = control.nav_origin[:, None, :2]
    expected = torch.tensor([[4.0, 0.0], [4.0, 2.0]]) + origin
    torch.testing.assert_close(student[:, :2], expected)
    seconds = published["masked_mimic.time_offsets"][:, :2]
    torch.testing.assert_close(seconds, torch.tensor([[5.0, 8.0]] * 2), atol=0.05, rtol=0)
    assert not published["masked_mimic.velocity_command_mask"].any()

    path = control.path - origin
    part = torch.linspace(0, 1, 50)[None, None, :, None]
    line = path[:, :-1, None] + part * (path[:, 1:] - path[:, :-1])[:, :, None]
    gap = grid.clearance(line.flatten(1, 2), control.nav_boxes)
    assert gap.min() >= control.config.planner.inflate - 0.05
    assert published["teacher_prompt.velocity_command_mask"].all()
    names = {k.split(".", 1)[1] for k in published if k.startswith("masked_mimic.")}
    assert names == {k.split(".", 1)[1] for k in published if k.startswith("teacher_prompt.")}


def test_publishing_some_rows_equals_those_rows_of_all():
    control, _, _ = _start(NavigatorTeacherConfig, NavigatorTeacherControl, count=3)
    rows = torch.tensor([2, 0])
    whole, part = control.publish(None), control.publish(rows)
    assert whole.keys() == part.keys()
    for key, value in whole.items():
        torch.testing.assert_close(part[key], value[rows], msg=key)


def test_student_side_needs_no_teacher_and_hides_boxes_on_request():
    control, _, _ = _start(
        NavigatorTaskConfig,
        NavigatorTaskControl,
        goals=NavigationGoalsConfig(fixed_velocity=(1.0, 0.5)),
    )
    published = control.publish(None)
    assert not any(key.startswith("teacher_prompt.") for key in published)
    assert published["masked_mimic.velocity_command_mask"].all()
    torch.testing.assert_close(
        published["masked_mimic.average_velocity"][0, :2], torch.tensor([1.0, 0.5])
    )
    assert int(published["scene_boxes.valid"][0].sum()) == 1
    hidden, _, _ = _start(NavigatorTaskConfig, NavigatorTaskControl, hide_boxes=True)
    assert not hidden.publish(None)["scene_boxes.valid"].any()


def test_teacher_walks_to_the_goals_without_touching_the_box():
    control, robot, inputs = _start(NavigatorTeacherConfig, NavigatorTeacherControl)
    nearest = torch.full((2,), 9.0)
    for _ in range(600):
        robot.move(control._pack_prompt(None).average_velocity)
        control.advance(robot.state())
        gap = grid.clearance(control._xy()[:, None], control.nav_boxes)[:, 0]
        nearest = torch.minimum(nearest, gap)
        if control.nav_done.all():
            break
    assert control.nav_done.all()
    assert nearest.min() > 0.25


def test_down_and_stuck_time_ends_the_episode():
    control, robot, _ = _start(NavigatorTeacherConfig, NavigatorTeacherControl)
    for _ in range(20):
        control.advance(robot.state())  # stands still although it has a goal
    torch.testing.assert_close(control.nav_stuck, torch.full((2,), 0.4), atol=0.05, rtol=0)
    rules = NavigatorTaskControl.terminations(control.config, control.inputs.robot)
    assert set(rules) == {"down", "stuck"}
    off = dataclasses.replace(control.config, max_down_seconds=None, max_stuck_seconds=None)
    assert NavigatorTaskControl.terminations(off, control.inputs.robot) == {}


def test_a_saved_navigator_config_loads_as_the_launch_scripts_load_it(tmp_path):
    """They have ``protomotions/`` on the path, not the repository root, and the
    saved config names a class under ``examples/``."""
    code = (
        "import importlib, sys\n"
        "from protomotions.utils.experiment_configs import load_experiment_configs\n"
        "try:\n    load_experiment_configs(sys.argv[1])\n"
        "except ValueError:\n    pass  # an empty bundle; only the path matters\n"
        "importlib.import_module(sys.argv[2])\n"
    )
    bundle, name = tmp_path / "resolved_configs.json", NavigatorTaskConfig.__module__
    bundle.write_text('{"format_version": -1}')
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])  # protomotions/
    result = subprocess.run(
        [sys.executable, "-c", code, str(bundle), name],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
