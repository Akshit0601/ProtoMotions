# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Navigation goals for the Metatron navigator, and the teacher that labels them.

``NavigatorTaskControl`` is the student's side and all that inference needs. It
owns the goals (1-5 waypoints with deadlines, or a steering velocity) and
publishes exactly what the student may see: the raw goals as ``masked_mimic.*``
and the obstacle boxes as ``scene_boxes.*``.

``NavigatorTeacherControl`` adds the teacher. A grid planner turns the same goals
into a path around the boxes, and the existing controller prompter
(``examples/inference/metatron_path_prompter.py`` on ``MaskedWaypointControl``)
turns the path into the dense prompt frozen Metatron follows, published as
``teacher_prompt.*``. The planner only supplies the path and the speed.

The teacher replans from the robot's position whenever the goal changes, the
robot strays, or the way ahead is blocked, so it labels any state the student
gets itself into.
"""

import logging
import math
from dataclasses import dataclass, field

import torch

from examples.inference.metatron_path_prompter import LinePromptMixin, TurnSpeedMixin
from examples.inference.metatron_waypoints_masked import (
    MaskedWaypointControl,
    MaskedWaypointControlConfig,
)
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.masked_mimic_tasks.controller import (
    MaskedMimicTaskControl,
    MaskedMimicTaskControlConfig,
)
from protomotions.envs.control.masked_mimic_tasks.goals import BodyGoal, pack_goals
from protomotions.envs.control.mimic_control import MimicControl
from protomotions.envs.control.navigation import planner as grid
from protomotions.envs.control.navigation.goals import (
    NavigationGoalsConfig,
    sample_velocity,
    sample_waypoints,
)
from protomotions.envs.control.navigation.kernels import (
    navigation_down_seconds,
    navigation_stuck_seconds,
)
from protomotions.envs.control.navigation.layouts import LayoutConfig, make_layouts
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.terminations.rule import TerminationRule
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.utils.robot_heading import semantic_forward_xy

HIDDEN_Z = -1000.0  # marker height that hides it


@dataclass
class NavigatorTaskConfig(MaskedMimicTaskControlConfig):
    _target_: str = (
        "examples.inference.metatron_navigator_control.NavigatorTaskControl"
    )
    goals: NavigationGoalsConfig = field(default_factory=NavigationGoalsConfig)
    # Must be the scene library's: both generate the same boxes from it.
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    goal_radius: float = 0.4  # m: a waypoint this close is reached
    hide_boxes: bool = False  # publish an empty scene (the boxes still stand)
    start_offset: float = 0.5  # m: random start position around the centre
    start_yaw: float = math.pi  # rad: random start heading, +/- this
    # Episode ends; None switches one off.
    max_down_seconds: float | None = 3.0
    max_stuck_seconds: float | None = 5.0
    stuck_radius: float = 0.3
    touch_margin: float = 0.1  # m: a body origin this close to a box is a touch

    def validate(self):
        super().validate()
        self.goals.validate()
        if self.start_offset > self.layout.start_clearance - self.layout.inflate:
            raise ValueError("start_offset would place the robot too close to a box")


class NavigatorTaskControl(MaskedMimicTaskControl):
    """The goals, what the student sees of them, and the episode's bookkeeping."""

    namespaces = ("mimic", "masked_mimic", "scene_boxes", "navigation")

    @classmethod
    def check_bindings(cls, config, robot_config, bound_paths):
        # The teacher's prompt has the student's layout: check them as one.
        paths = {p.replace("teacher_prompt.", "masked_mimic.", 1) for p in bound_paths}
        super().check_bindings(config, robot_config, frozenset(paths))

    @classmethod
    def terminations(cls, config, robot_config):
        rules = {}
        if config.max_down_seconds is not None:
            rules["down"] = TerminationRule(
                MdpComponent.from_kernel(navigation_down_seconds), config.max_down_seconds
            )
        if config.max_stuck_seconds is not None:
            rules["stuck"] = TerminationRule(
                MdpComponent.from_kernel(navigation_stuck_seconds),
                config.max_stuck_seconds,
            )
        return rules

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        count, device = inputs.num_envs, inputs.device
        self.dt = float(inputs.dt)
        self.nav_rows = self.state.constant("nav_rows", torch.arange(count, device=device))
        layout = torch.as_tensor(make_layouts(config.layout, count), device=device)
        self.nav_layout = self.state.constant("nav_layout", layout)
        # The planner's rows: x, y, yaw, width, depth, valid.
        self.nav_boxes = self.state.constant("nav_boxes", layout[..., [0, 1, 2, 3, 4, 6]])
        waypoints = max(config.goals.max_waypoints, len(config.goals.fixed_waypoints))
        add = self.state.add
        self.nav_origin = add("nav_origin", (3,), torch.float, 0.0)
        self.nav_steering = add("nav_steering", (), torch.bool, False)  # velocity mode
        self.nav_goals = add("nav_goals", (waypoints, 2), torch.float, 0.0)
        self.nav_deadlines = add("nav_deadlines", (waypoints,), torch.float, 0.0)
        self.nav_count = add("nav_count", (), torch.long, 1)
        self.nav_index = add("nav_index", (), torch.long, 0)
        self.nav_done = add("nav_done", (), torch.bool, False)  # last waypoint reached
        self.nav_command = add("nav_command", (2,), torch.float, 0.0)
        self.nav_timer = add("nav_timer", (), torch.float, 0.0)
        self.nav_velocity = add("nav_velocity", (2,), torch.float, 0.0)
        self.nav_down = add("nav_down", (), torch.float, 0.0)
        self.nav_stuck = add("nav_stuck", (), torch.float, 0.0)
        self.nav_still_xy = add("nav_still_xy", (2,), torch.float, 0.0)

    # ------------------------------------------------------------- helpers

    def _uniform(self, shape, low, high):
        draw = torch.rand(
            shape, device=self.inputs.device, generator=self.inputs.generator
        )
        return low + (high - low) * draw

    def _xy(self):
        """Torso XY in the env's own frame [E, 2]."""
        return self.body_pos[:, self.anchor, :2] - self.nav_origin[:, :2]

    def _forward(self, rows=slice(None)):
        return semantic_forward_xy(
            self.body_rot[rows, self.anchor], self.forward_axis, w_last=True
        )

    def start_pose(self, env_ids):
        """Where the robot starts, for ``NavigationEnv``: (XY offset, yaw)."""
        n, goals = len(env_ids), self.config.goals
        if goals.fixed:
            zero = torch.zeros(n, device=self.inputs.device)
            return torch.stack((zero, zero), -1), zero
        angle = self._uniform((n,), -math.pi, math.pi)
        radius = self.config.start_offset * self._uniform((n,), 0.0, 1.0).sqrt()
        yaw = self._uniform((n,), -self.config.start_yaw, self.config.start_yaw)
        return radius[:, None] * torch.stack((angle.cos(), angle.sin()), -1), yaw

    # --------------------------------------------------------------- goals

    def _begin_task(self, env_ids):
        """The goals of a fresh episode."""
        goals = self.config.goals
        n = len(env_ids)
        if not goals.fixed:
            self.nav_steering[env_ids] = self._uniform((n,), 0, 1) < goals.velocity_share
            self._new_goals(env_ids)
            return
        forward = self._forward(env_ids)
        left = torch.stack((-forward[:, 1], forward[:, 0]), -1)
        self.nav_steering[env_ids] = goals.fixed_velocity is not None
        if goals.fixed_velocity is not None:
            ahead, side = goals.fixed_velocity
            self.nav_command[env_ids] = ahead * forward + side * left
            return
        points = torch.tensor(goals.fixed_waypoints, device=self.inputs.device)
        world = points[None, :, 0:1] * forward[:, None] + points[None, :, 1:2] * left[:, None]
        world = self._xy()[env_ids][:, None] + world
        self._set_waypoints(
            env_ids,
            world,
            points[:, 2].expand(n, -1),
            torch.full((n,), len(points), device=self.inputs.device),
        )

    def _set_waypoints(self, env_ids, points, seconds, count):
        """``points`` [n, W, 2] in the env's frame, ``seconds`` from now."""
        width = points.shape[1]
        self.nav_goals[env_ids] = points[:, -1:].expand(-1, self.nav_goals.shape[1], -1)
        self.nav_goals[env_ids, :width] = points
        now = self._clock()[env_ids]
        self.nav_deadlines[env_ids] = (now + seconds[:, -1])[:, None].expand(
            -1, self.nav_deadlines.shape[1]
        )
        self.nav_deadlines[env_ids, :width] = now[:, None] + seconds
        self.nav_count[env_ids] = count
        self.nav_index[env_ids] = 0
        self.nav_done[env_ids] = False

    def _new_goals(self, env_ids):
        """Draw goals for rows whose mode (waypoints or velocity) is set."""
        goals, arena = self.config.goals, self.config.layout.arena
        generator = self.inputs.generator
        steering = self.nav_steering[env_ids]
        ids = env_ids[~steering]
        if len(ids):
            drawn = sample_waypoints(
                self._xy()[ids], self.nav_boxes[ids], arena, goals, generator
            )
            self._set_waypoints(ids, drawn.points, drawn.seconds, drawn.count)
        ids = env_ids[steering]
        if len(ids):
            command, seconds = sample_velocity(self._xy()[ids], arena, goals, generator)
            self.nav_command[ids] = command
            self.nav_timer[ids] = seconds

    def _goals_changed(self, env_ids):
        """Hook: these rows have a new current goal."""

    def _renew(self, xy):
        """Rows whose task is over and that need new goals [E] bool."""
        goals = self.config.goals
        if goals.fixed:
            return torch.zeros_like(self.nav_done)
        expired = self.nav_timer <= 0
        edge = self.config.layout.arena / 2 - goals.border
        leaving = (xy.abs().amax(-1) > edge) & ((self.nav_command * xy).sum(-1) > 0)
        change = self._uniform((len(xy),), 0, 1) < goals.change_per_second * self.dt
        return torch.where(
            self.nav_steering, expired | leaving, torch.where(self.nav_done, expired, change)
        )

    # ----------------------------------------------------------- lifecycle

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self.nav_origin[env_ids] = self.inputs.reference.spawn_translation(env_ids)
        self.nav_velocity[env_ids] = state.rigid_body_vel[:, self.anchor, :2]
        self.nav_still_xy[env_ids] = self._xy()[env_ids]
        self._begin_task(env_ids)
        self._goals_changed(env_ids)

    def advance(self, state):
        logging_out = super().advance(state)
        self.nav_velocity.copy_(state.rigid_body_vel[:, self.anchor, :2])
        xy, walking = self._xy(), ~self.recovering
        goal = self.nav_goals[self.nav_rows, self.nav_index]
        distance = (goal - xy).norm(dim=-1)
        near = (distance < self.config.goal_radius) & walking & ~self.nav_steering
        last = self.nav_index >= self.nav_count - 1
        passed, arrived = near & ~last, near & last & ~self.nav_done
        late = self._clock() > self.nav_deadlines[self.nav_rows, self.nav_index]
        late &= ~self.nav_steering & ~self.nav_done
        self.nav_index += passed.long()
        self.nav_done |= arrived
        hold = self._uniform((len(xy),), *self.config.goals.hold_seconds)
        self.nav_timer.copy_(torch.where(arrived, hold, self.nav_timer - self.dt))
        fresh = self._renew(xy)
        ids = fresh.nonzero(as_tuple=True)[0]
        if len(ids):
            self._new_goals(ids)
        ids = (fresh | passed).nonzero(as_tuple=True)[0]
        if len(ids):
            self._goals_changed(ids)
        self._watch(xy)

        speed_error = (self.nav_velocity - self.nav_command).norm(dim=-1)
        logging_out.update(
            {
                "nav/waypoints_per_minute": (passed | arrived).float() * (60 / self.dt),
                "nav/late": late.float(),
                "nav/velocity_error": torch.where(self.nav_steering, speed_error, 0.0),
                "nav/down": self.recovering.float(),
                "nav/touching_box": (self._box_clearance() < self.config.touch_margin).float(),
            }
        )
        return logging_out

    def _watch(self, xy):
        """How long the robot has been down, or in place with somewhere to go."""
        down = self.recovering
        self.nav_down.copy_(torch.where(down, self.nav_down + self.dt, 0.0))
        wants = torch.where(
            self.nav_steering, self.nav_command.norm(dim=-1) > 0.1, ~self.nav_done
        )
        moved = (xy - self.nav_still_xy).norm(dim=-1) > self.config.stuck_radius
        restart = moved | ~wants | down
        self.nav_still_xy[restart] = xy[restart]
        self.nav_stuck.copy_(torch.where(restart, 0.0, self.nav_stuck + self.dt))

    def _box_clearance(self):
        """Smallest 3D distance from a body origin to a box surface [E]. Body
        origins sit inside the limbs, so contact shows as a small positive value."""
        local = self.body_pos - self.nav_origin[:, None]
        flat = grid.box_distance(local[..., :2], self.nav_boxes)
        above = local[..., 2:3] - self.nav_layout[:, None, :, 5]
        outside = torch.hypot(flat.clamp_min(0), above.clamp_min(0))
        return (outside + torch.maximum(flat, above).clamp_max(0)).flatten(1).amin(-1)

    # ------------------------------------------------------------- publish

    def _pack_task(self, env_ids=None):
        """The student's prompt: the raw goals and nothing about how to get there."""
        rows = self.nav_rows if env_ids is None else env_ids
        canvas = self.config.canvas
        clock = self._clock()[rows]
        steering = self.nav_steering[rows]
        origin = self.nav_origin[rows, :2]
        goals = []
        for slot in range(canvas.num_masked_future_steps):
            index = self.nav_index[rows] + slot
            visible = (index < self.nav_count[rows]) & ~steering
            index = torch.minimum(index, self.nav_count[rows] - 1)
            position = torch.cat(
                (
                    self.nav_goals[rows, index] + origin,
                    torch.full_like(origin[:, :1], self.inputs.robot.default_root_height),
                ),
                -1,
            )
            left = self.nav_deadlines[rows, index] - clock
            goals.append(
                BodyGoal(
                    self.anchor,
                    slot,
                    clock + left.clamp_min(self.config.min_target_time_seconds),
                    visible,
                    position=self._world(position),
                    translation=(True, False),  # XY only
                )
            )
        return pack_goals(
            goals,
            clock=clock,
            body_count=len(self.inputs.robot.kinematic_info.body_names),
            conditionable_ids=self.body_ids,
            anchor_id=self.anchor,
            frames=canvas.num_masked_future_steps,
            style_frames=canvas.style_frames or 0,
            ground_height=self.inputs.ground_height(self.body_pos[rows, self.anchor]),
            velocity=self.nav_command[rows],
            velocity_mask=steering[:, None],
        )

    def _publish_boxes(self, rows):
        boxes = self.nav_layout[rows]  # [n, O, 7]: one box per object
        n, slots = boxes.shape[:2]
        valid = boxes[..., 6:] > 0  # [n, O, 1]
        if self.config.hide_boxes:
            valid = torch.zeros_like(valid)
        yaw = boxes[..., 2] / 2
        zero = torch.zeros_like(yaw)
        centre = torch.stack((boxes[..., 0], boxes[..., 1], boxes[..., 5] / 2), -1)
        names = EnvContext.scene_boxes
        return {
            names.centers.path: boxes.new_zeros(n, slots, 1, 3),
            names.extents.path: boxes[..., 3:6].unsqueeze(2),
            names.valid.path: valid,
            names.visible.path: valid.clone(),
            names.object_pos.path: centre + self.nav_origin[rows][:, None],
            names.object_rot.path: torch.stack((zero, zero, yaw.sin(), yaw.cos()), -1),
            names.position_offset.path: boxes.new_zeros(n, 3),
            names.yaw_offset.path: boxes.new_zeros(n),
        }

    def publish(self, env_ids):
        rows = slice(None) if env_ids is None else env_ids
        published = MimicControl.publish(self, env_ids)
        published.update(self._pack_task(env_ids).names())
        published.update(self._publish_boxes(rows))
        published["navigation.down_seconds"] = self.nav_down[rows]
        published["navigation.stuck_seconds"] = self.nav_stuck[rows]
        return published

    # ------------------------------------------------------------- markers

    def create_visualization_markers(self, headless):
        if headless:
            return {}
        return {
            "nav_goals": VisualizationMarkerConfig(
                type="sphere",
                color=(0.9, 0.1, 0.1),
                markers=[MarkerConfig(size="regular")] * self.nav_goals.shape[1],
            )
        }

    def get_markers_state(self, state):
        if self.inputs.headless:
            return {}
        count, width = self.nav_goals.shape[:2]
        points = torch.zeros(count, width, 3, device=self.inputs.device)
        points[..., :2] = self.nav_goals + self.nav_origin[:, None, :2]
        order = torch.arange(width, device=self.inputs.device)
        hidden = (order < self.nav_index[:, None]) | (order >= self.nav_count[:, None])
        points[..., 2] = torch.where(hidden | self.nav_steering[:, None], HIDDEN_Z, 0.1)
        identity = points.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(count, width, 4)
        return {"nav_goals": MarkerState(translation=points, orientation=identity)}


# ------------------------------------------------------------------ teacher


@dataclass
class NavigatorTeacherConfig(NavigatorTaskConfig, MaskedWaypointControlConfig):
    _target_: str = (
        "examples.inference.metatron_navigator_control.NavigatorTeacherControl"
    )
    planner: grid.PlannerConfig = field(default_factory=grid.PlannerConfig)
    arrive_radius: float = 0.25  # m, for the points of the planned path
    off_path: float = 0.5  # m from the path that forces a replan
    replan_seconds: float = 0.5  # shortest time between two such replans
    steering_replan_seconds: float = 1.0  # a velocity path is re-anchored this often
    max_speed: float = 3.0  # m/s asked of Metatron to meet a deadline
    slow_speed: float = 0.4
    end_speed: float = 1.0  # m/s when arriving at the end of a path
    # Speed allowed at a turn, (degrees, m/s): metatron_random_waypoints.CORNER_SPEEDS.
    corner_speeds: tuple[tuple[float, float], ...] = (
        (0.0, 3.0),
        (30.0, 3.0),
        (90.0, 1.5),
        (180.0, 1.0),
    )

    def sync_parts(self):
        """Fix what the planned path decides, then let the parent copy it over."""
        points = 2 * self.planner.max_segments  # two legs; the start is extra
        self.parts.path.waypoints = ((1.0, 0.0),) * points
        self.parts.path.frame = "world"
        self.parts.path.speed = self.max_speed
        # "No limit" as a number: the saved config cannot hold an infinity.
        self.parts.path.lookahead_seconds = 3600.0
        self.parts.velocity.speed = None  # follow the speed profile
        self.parts.trace.output = None
        super().sync_parts()

    def validate(self):
        super().validate()
        if (self.planner.arena, self.planner.inflate) != (
            self.layout.arena,
            self.layout.inflate,
        ):
            raise ValueError("planner and layout must share arena and inflate")
        if self.parts.scene.enabled:
            raise ValueError("The navigator has its own boxes; switch parts.scene off")


class NavigatorTeacherControl(
    TurnSpeedMixin, LinePromptMixin, NavigatorTaskControl, MaskedWaypointControl
):
    """The student's task plus the teacher's planned path and dense prompt."""

    namespaces = (*NavigatorTaskControl.namespaces, "teacher_prompt")

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        # The waypoint scripts report every waypoint reached; not here.
        logging.getLogger("metatron_waypoints").setLevel(logging.ERROR)
        self.nav_cost = self.state.constant(
            "nav_cost", grid.cost_map(self.nav_boxes, config.planner)
        )
        self.style_sets = None
        if config.parts.style.preset == "auto":
            self._load_style_sets()
        turns, speeds = zip(*config.corner_speeds)
        self.corner_turns = [math.radians(t) for t in turns]
        self.corner_caps = list(speeds)
        add = self.state.add
        points = self.num_points
        self.path_count = add("path_count", (), torch.long, 2)
        self.path_complete = add("path_complete", (), torch.bool, True)
        self.leg_arc = add("leg_arc", (), torch.float, 0.0)  # path length to the goal
        self.replan_due = add("replan_due", (), torch.bool, True)
        self.replan_age = add("replan_age", (), torch.float, 0.0)
        self.was_recovering = add("was_recovering", (), torch.bool, False)
        self.lf_arc = add("lf_arc", (points,), torch.float, 0.0)
        self.lf_dir = add("lf_dir", (2,), torch.float, 0.0)
        self.trial_speed = add("trial_speed", (), torch.float, 1.0)
        self.corner_speed = add("corner_speed", (points,), torch.float, config.max_speed)
        self.rw_ramp = add("rw_ramp", (), torch.float, config.max_speed)
        self.rw_last_index = add("rw_last_index", (), torch.long, 1)
        self.style_run = add("style_run", (), torch.bool, False)

    # ---------------------------------------------------------------- path

    def _set_path(self, env_ids):
        """The parent's hook at reset; the planner sets the path instead."""

    def _goals_changed(self, env_ids):
        self.replan_due[env_ids] = True

    def _wrap(self, index):
        return torch.minimum(index, self.path_count - 1), index < self.path_count

    def _finished(self, selected):
        rows = self._row_ids(selected)
        end = self.path[rows, -1]  # padding repeats the last point
        near = (end - self.body_pos[rows, self.anchor, :2]).norm(dim=-1)
        last = self.path_index[rows] >= self.path_count[rows] - 1
        return last & (near < self.config.arrive_radius)

    def _slot_plan(self, selected):
        """The line prompt, without the repeats of the path's padded end."""
        plan = super()._slot_plan(selected)
        kept = [plan[0]]
        for before, (point, heading, seconds, visible) in zip(plan, plan[1:]):
            repeat = (point - before[0]).norm(dim=-1) < 1e-4
            kept.append((point, heading, seconds, visible & ~repeat))
        return kept

    def _replan(self, env_ids):
        """Plan from where the robots are to their current goal and the next one."""
        cfg = self.config.planner
        xy, boxes = self._xy()[env_ids], self.nav_boxes[env_ids]
        cost, steering = self.nav_cost[env_ids], self.nav_steering[env_ids]
        index = self.nav_index[env_ids]
        goal = self.nav_goals[env_ids, index]
        command = self.nav_command[env_ids]
        speed = command.norm(dim=-1, keepdim=True)
        ahead = grid.direction_goal(xy, command / speed.clamp_min(1e-6), cfg)
        initial = torch.where(steering[:, None, None], ahead, grid.point_goal(goal, cfg))
        field_ = grid.distance_field(cost, initial, cfg)
        chain = grid.trace(field_, cost, xy, cfg)
        exit_ = grid.cell_centers(cfg, xy.device).view(-1, 2)[chain[:, -1]]
        end = torch.where(steering[:, None], exit_, goal)
        first = grid.shortcut(chain, field_, boxes, xy, end, cfg)

        # The second leg, for the prompt to look past the current waypoint.
        both = ~steering & (index + 1 < self.nav_count[env_ids])
        points = first.points[:, -1:].expand(-1, cfg.max_segments + 1, -1).clone()
        second = grid.Plan(
            points,
            torch.full_like(first.count, 2),
            torch.ones_like(first.complete),
        )
        rows = both.nonzero(as_tuple=True)[0]
        if len(rows):
            after = self.nav_goals[env_ids[rows], index[rows] + 1]
            value = grid.distance_field(cost[rows], grid.point_goal(after, cfg), cfg)
            leg = grid.plan_leg(value, cost[rows], boxes[rows], goal[rows], after, cfg)
            for whole, part in zip(second, leg):
                whole[rows] = part
        plan = grid.join(first, second, both)

        # Told to stop: a point just ahead of the robot, approached as it faces.
        stop = steering & (speed[:, 0] < 0.05)
        forward = self._forward(env_ids)
        rest = xy + 0.25 * self.nav_velocity[env_ids]
        held = rest[:, None].expand_as(plan.points).clone()
        held[:, 0] = rest - 0.5 * forward
        points = torch.where(stop[:, None, None], held, plan.points)

        self.path[env_ids] = points + self.nav_origin[env_ids, None, :2]
        self.path_count[env_ids] = torch.where(stop, 2, plan.count)
        self.path_complete[env_ids] = plan.complete | stop
        self.path_index[env_ids] = 1
        self.rw_last_index[env_ids] = 1
        self._set_arc(env_ids)
        leg_end = torch.where(stop, 1, first.count - 1)
        self.leg_arc[env_ids] = self.lf_arc[env_ids, leg_end]
        self._set_corner_speeds(env_ids, points, forward)
        self.rw_ramp[env_ids] = torch.minimum(
            self.rw_ramp[env_ids], self.corner_speed[env_ids, 0]
        )
        self.replan_due[env_ids] = False
        self.replan_age[env_ids] = 0.0

    def _set_corner_speeds(self, env_ids, points, forward):
        """The benchmark's corner speeds for a planned path [n, P, 2]: the turn at
        each point (the start: from the robot's facing), mapped to a speed."""
        segment = points[:, 1:] - points[:, :-1]
        segment = torch.cat((forward[:, None], segment), 1)  # [n, P, 2]
        after = torch.cat((segment[:, 1:], segment[:, -1:]), 1)
        cross = segment[..., 0] * after[..., 1] - segment[..., 1] * after[..., 0]
        turn = torch.atan2(cross, (segment * after).sum(-1)).abs()
        caps = torch.full_like(turn, self.corner_caps[-1])
        for k in reversed(range(len(self.corner_turns) - 1)):
            low, high = self.corner_turns[k], self.corner_turns[k + 1]
            part = ((turn - low) / (high - low)).clamp(0, 1)
            value = self.corner_caps[k] + part * (self.corner_caps[k + 1] - self.corner_caps[k])
            caps = torch.where(turn <= high, value, caps)
        order = torch.arange(points.shape[1], device=points.device)
        end = order >= self.path_count[env_ids, None] - 1
        self.corner_speed[env_ids] = torch.where(end, self.config.end_speed, caps)

    def _needs_replan(self, s_p, offset):
        """[E] bool: the rows whose path no longer serves."""
        cfg, rows = self.config, self.nav_rows
        xy = self.body_pos[:, self.anchor, :2]
        end = self.lf_arc[rows, self.path_index]
        look = (self.lookahead_s * self.path_speed).clamp_min(self.lookahead_min_m)
        carrot, _ = self._point_at(rows, torch.minimum(s_p + look, end)[:, None])
        part = torch.linspace(0, 1, 9, device=xy.device)[None, :, None]
        ahead = xy[:, None] + part * (carrot - xy[:, None]) - self.nav_origin[:, None, :2]
        gap = grid.clearance(ahead, self.nav_boxes)
        inflate = cfg.planner.inflate
        blocked = (gap[:, 0] >= inflate) & (gap.amin(-1) < inflate - 0.1)
        short = ~self.path_complete & self._finished(slice(None))
        broken = (offset > cfg.off_path) | blocked | short
        old = self.replan_age >= cfg.replan_seconds
        anchor = self.nav_steering & (self.replan_age >= cfg.steering_replan_seconds)
        stood_up = self.was_recovering & ~self.recovering
        return self.replan_due | stood_up | (~self.recovering & ((broken & old) | anchor))

    def _set_trial_speed(self, s_p, offset):
        """The speed that meets the deadline, or the commanded one."""
        cfg, rows = self.config, self.nav_rows
        length = (self.leg_arc - s_p).clamp_min(0) + offset
        left = self.nav_deadlines[rows, self.nav_index] - self._clock()
        needed = length / left.clamp_min(0.5)
        speed = torch.where(self.nav_steering, self.nav_command.norm(dim=-1), needed)
        speed = speed.clamp(cfg.slow_speed, cfg.max_speed)
        self.trial_speed.copy_(speed)
        # Walk or run clip, with a gap so it does not flicker at one speed.
        self.style_run.copy_(torch.where(self.style_run, speed > 1.4, speed > 1.7))

    # ----------------------------------------------------------- lifecycle

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self._replan(env_ids)
        # Not _update_speed: it would advance every other env's ramp as well.
        self._set_trial_speed(*self._projection(self.nav_rows))
        speed = torch.minimum(self.trial_speed, self.rw_ramp).clamp_min(self.min_speed)
        self.path_speed[env_ids] = speed[env_ids]

    def advance(self, state):
        logging_out = super().advance(state)  # goals, path index, get-up latch
        self.replan_age += self.dt
        s_p, offset = self._projection(self.nav_rows)
        tracking = ~self.recovering & ~self._finished(slice(None))
        logging_out["nav/teacher_cross_track"] = torch.where(tracking, offset, 0.0)
        ids = self._needs_replan(s_p, offset).nonzero(as_tuple=True)[0]
        if len(ids):
            self._replan(ids)
        self.was_recovering.copy_(self.recovering)
        self._set_trial_speed(*self._projection(self.nav_rows))
        self._update_speed()
        return logging_out

    def publish(self, env_ids):
        published = super().publish(env_ids)
        for name, value in self._pack_prompt(env_ids).names().items():
            published["teacher_prompt." + name.split(".", 1)[1]] = value
        return published

    def create_visualization_markers(self, headless):
        markers = MaskedWaypointControl.create_visualization_markers(self, headless)
        markers.update(NavigatorTaskControl.create_visualization_markers(self, headless))
        return markers

    def get_markers_state(self, state):
        markers = MaskedWaypointControl.get_markers_state(self, state)
        markers.update(NavigatorTaskControl.get_markers_state(self, state))
        return markers
