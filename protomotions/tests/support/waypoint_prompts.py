# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive the waypoint controllers on a kinematic G1 and collect their prompts.

No simulator: the "robot" slides along the commanded velocity and turns toward
it. ``python -m protomotions.tests.support.waypoint_prompts OUT.pt`` records the
golden file ``test_navigation_prompter.py`` compares against.
"""

from __future__ import annotations

import sys

import torch

from protomotions.envs.control.masked_mimic_prompt import GoalCanvas
from protomotions.envs.control.masked_mimic_tasks.controller import GetupRecoveryConfig
from protomotions.tests.support.task_inputs import make_robot_state, make_task_inputs

BODIES = (
    "torso_link",
    "right_ankle_roll_link",
    "left_ankle_roll_link",
    "left_rubber_hand",
    "right_rubber_hand",
)
# Every packed field but the style arrays, which are sampled down.
STYLE = ("style_pose_samples", "style_velocity_samples")


def g1_inputs(num_envs: int, **kwargs):
    from protomotions.robot_configs.factory import robot_config

    robot = robot_config("g1")
    robot.trackable_bodies_subset = list(BODIES)
    return make_task_inputs(num_envs, robot=robot, **kwargs)


def g1_canvas(robot) -> GoalCanvas:
    names = robot.kinematic_info.body_names
    return GoalCanvas(
        future_steps=(1, 2, 5, 7, 12, 18, 25),
        num_masked_future_steps=5,
        conditionable_bodies=BODIES,
        anchor_body=names[robot.anchor_body_index],
        anchor_pose_submasking=True,
        has_local_stream=True,
        style_frames=5,
        has_velocity_command=True,
    )


class SlidingRobot:
    """Default standing pose, moved and turned as commanded."""

    def __init__(self, inputs, control):
        count, robot = inputs.num_envs, inputs.robot
        self.inputs = inputs
        self.xy = torch.zeros(count, 2)
        self.yaw = torch.zeros(count)
        bodies = robot.kinematic_info.num_bodies
        generator = torch.Generator().manual_seed(1)
        self.offsets = 0.2 * torch.rand(bodies, 3, generator=generator) - 0.1
        self.offsets[control.anchor] = 0.0
        self.heights = torch.linspace(0.0, 1.0, bodies)
        self.heights[control.anchor] = control.upright_height
        self.anchor = control.anchor
        self.fallen = torch.zeros(count, dtype=torch.bool)

    def state(self):
        count, bodies = len(self.xy), len(self.heights)
        position = torch.zeros(count, bodies, 3)
        position[..., :2] = self.xy[:, None] + self.offsets[None, :, :2]
        position[..., 2] = self.heights
        position[self.fallen, :, 2] *= 0.3
        rotation = torch.zeros(count, bodies, 4)
        rotation[..., 2] = (self.yaw / 2).sin()[:, None]
        rotation[..., 3] = (self.yaw / 2).cos()[:, None]
        return make_robot_state(position, rotations=rotation)

    def move(self, velocity):
        dt = self.inputs.dt
        self.xy = self.xy + dt * velocity
        moving = velocity.norm(dim=-1) > 1e-3
        error = torch.atan2(velocity[:, 1], velocity[:, 0]) - self.yaw
        error = torch.atan2(error.sin(), error.cos()).clamp(-3 * dt, 3 * dt)
        self.yaw = self.yaw + torch.where(moving, error, 0.0)
        self.inputs.clock.progress_buf[:] += 1


def collect(kind: str, steps: int = 240, every: int = 12):
    from examples.inference import metatron_line_follower as line
    from examples.inference import metatron_random_waypoints as random_waypoints

    module, name = {
        "line": (line, "LineFollowerControl"),
        "random": (random_waypoints, "RandomWaypointControl"),
    }[kind]
    inputs = g1_inputs(4)
    config = getattr(module, name + "Config")(
        canvas=g1_canvas(inputs.robot),
        getup=GetupRecoveryConfig(),
        status_print_interval_seconds=0.0,
    )
    config.parts.path.waypoints = random_waypoints.sample_trial(0)[1]
    config.parts.velocity.speed = None
    config.parts.trace.output = None
    control = getattr(module, name)(config, inputs)
    control.__dict__["_written"] = True  # no result files
    robot = SlidingRobot(inputs, control)
    control.reset_rows(torch.arange(4), robot.state())
    records = []
    for step in range(steps):
        robot.fallen[1] = 60 <= step < 80
        packed = control._pack_prompt(None)
        if step % every == 0:
            record = {
                key.split(".")[1]: value.clone() for key, value in packed.names().items()
            }
            for key in STYLE:
                record[key] = record[key][:, ::17].clone()
            for key in ("ref_pos", "ref_rot", "local_ref_pos", "local_ref_rot"):
                record[key] = record[key][:, :, robot.anchor].clone()
            record["path_speed"] = control.path_speed.clone()
            records.append(record)
        robot.move(packed.average_velocity)
        control.advance(robot.state())
    # One subset, as a reset publishes it.
    rows = torch.tensor([2, 0])
    records.append(
        {"average_velocity": control._pack_prompt(rows).average_velocity.clone()}
    )
    return records


if __name__ == "__main__":
    torch.save({kind: collect(kind) for kind in ("line", "random")}, sys.argv[1])
