# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seeded navigation trials: the same tasks for every policy, one per env.

A trial depends only on its set and number, never on who drives or how many run
at once. ``NavigatorTrialControl`` gives each env its trial, records what the
robot does, and when all have ended writes ``trials_<offset>.csv`` (one row per
trial) and ``paths_<offset>.npz`` (what the plots need), then exits.

Sets: ``mixed`` (even numbers waypoints, odd numbers a velocity, 3-8 boxes),
``recovery`` (the same with any start heading and pushes, installed by
metatron_navigator.py) and ``headon`` (one box right in the way, where averaging
"left" and "right" would show).
"""

import csv
import logging
import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from examples.inference.metatron_navigator_control import (
    NavigatorTeacherConfig,
    NavigatorTeacherControl,
)
from protomotions.envs.control.navigation import planner as grid
from protomotions.envs.control.navigation.goals import sample_velocity, sample_waypoints
from protomotions.envs.control.navigation.layouts import LayoutConfig

log = logging.getLogger("navigator_trials")

SETS = ("mixed", "recovery", "headon")
TRIAL_SEED = 77_000  # layouts and goals never seen in training (--layout-seed)
HEAD_ON_BOX = (2.5, 0.0, 0.0, 0.6, 1.0, 1.5)
OUTCOMES = ("running", "goal", "missed", "stuck", "down", "timeout")
OVERTIME_SECONDS = 10.0  # past the last deadline
MAX_DOWN_SECONDS = 6.0
MAX_STUCK_SECONDS = 5.0
VELOCITY_SECONDS = 6.0
VELOCITY_PROGRESS = 0.6  # share of the commanded distance that counts as success


def trial_layout(trial_set: str, offset: int) -> LayoutConfig:
    if trial_set == "headon":
        return LayoutConfig(fixed=(HEAD_ON_BOX,))
    return LayoutConfig(seed=TRIAL_SEED, boxes=(3, 8), offset=offset)


@dataclass
class NavigatorTrialConfig(NavigatorTeacherConfig):
    _target_: str = "examples.inference.metatron_navigator_trials.NavigatorTrialControl"
    trial_set: str = "mixed"
    trial_offset: int = 0
    policy: str = "teacher"  # a label for the results
    output: str = "output/navigator"


class NavigatorTrialControl(NavigatorTeacherControl):
    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        self.exit_when_done = True
        self._sample_trials()
        count, device = inputs.num_envs, inputs.device
        self.limit = int(
            (float(self.t_seconds.max()) + OVERTIME_SECONDS) / self.dt
        ) + 2
        add = self.state.add
        self.t_outcome = add("t_outcome", (), torch.long, 0)
        self.t_step = add("t_step", (), torch.long, 0)
        self.t_falls = add("t_falls", (), torch.long, 0)
        self.t_was_down = add("t_was_down", (), torch.bool, False)
        self.t_replans = add("t_replans", (), torch.long, 0)
        self.t_touch = add("t_touch", (), torch.long, 0)
        self.t_clearance = add("t_clearance", (), torch.float, math.inf)
        self.t_reached = add("t_reached", (), torch.long, 0)
        width = self.nav_goals.shape[1]
        self.t_arrival = add("t_arrival", (width,), torch.float, math.nan)
        # Per step: x, y, distance to the planned path, touching, down, speed error.
        self.t_log = self.state.constant(
            "t_log", torch.full((count, self.limit, 6), math.nan, device=device)
        )
        self._written = False

    # ------------------------------------------------------------- the tasks

    def _sample_trials(self):
        """Every env's task, drawn on the CPU one trial at a time."""
        cfg, count = self.config, self.inputs.num_envs
        goals, width = cfg.goals, self.nav_goals.shape[1]
        rows = []
        for env in range(count):
            number = cfg.trial_offset + env
            generator = torch.Generator().manual_seed(TRIAL_SEED + number)
            boxes = self.nav_boxes[env : env + 1].cpu()
            draw = torch.rand(4, generator=generator)
            radius, angle = 0.3 * draw[0].sqrt(), 2 * math.pi * draw[1]
            start = radius * torch.stack((angle.cos(), angle.sin()))
            row = dict(
                steering=False,
                points=torch.zeros(width, 2),
                seconds=torch.zeros(width),
                count=1,
                command=torch.zeros(2),
            )
            if cfg.trial_set == "headon":
                start = torch.tensor([0.0, 0.2 * float(draw[1]) - 0.1])
                speed = 0.6 + 1.4 * float(draw[2])
                row["points"][:] = torch.tensor([5.0 - 0.6, 0.0])
                row["seconds"][:] = 1.15 * 4.4 / speed + 0.5
                first = torch.tensor([1.0, 0.0])
            elif number % 2 == 0:
                drawn = sample_waypoints(
                    start[None], boxes, cfg.layout.arena, goals, generator
                )
                row.update(points=drawn.points[0], seconds=drawn.seconds[0])
                row["count"] = int(drawn.count[0])
                first = row["points"][0] - start
            else:
                still = goals.stop_share
                goals.stop_share = 0.0
                command = sample_velocity(start[None], cfg.layout.arena, goals, generator)
                goals.stop_share = still
                row.update(steering=True, command=command[0][0])
                first = row["command"]
                # Stop short of the arena's edge, where the planner's map ends.
                edge = cfg.layout.arena / 2 - 0.8
                speeds = row["command"].abs().clamp_min(1e-6)
                room = ((edge - start * row["command"].sign()) / speeds).min()
                row["seconds"][:] = min(VELOCITY_SECONDS, float(room))
            spread = math.pi if cfg.trial_set == "recovery" else math.radians(30)
            turn = spread * (2 * float(draw[3]) - 1)
            row.update(start=start, yaw=float(torch.atan2(first[1], first[0])) + turn)
            rows.append(row)
        for name, dtype in (
            ("steering", torch.bool),
            ("points", torch.float),
            ("seconds", torch.float),
            ("count", torch.long),
            ("command", torch.float),
            ("start", torch.float),
            ("yaw", torch.float),
        ):
            values = [row[name] for row in rows]
            values = torch.stack(values) if torch.is_tensor(values[0]) else torch.tensor(values)
            values = values.to(self.inputs.device, dtype)
            setattr(self, f"t_{name}", self.state.constant(f"t_{name}", values))

    def start_pose(self, env_ids):
        return self.t_start[env_ids], self.t_yaw[env_ids]

    def _begin_task(self, env_ids):
        self.nav_steering[env_ids] = self.t_steering[env_ids]
        self.nav_command[env_ids] = self.t_command[env_ids]
        self._set_waypoints(
            env_ids, self.t_points[env_ids], self.t_seconds[env_ids], self.t_count[env_ids]
        )

    def _renew(self, xy):
        return torch.zeros_like(self.nav_done)

    def planned_route(self):
        """The whole route from the start, through every waypoint: [E, P, 2] and
        its length [E]. Velocity trials: to the arena's edge."""
        cfg, start = self.config.planner, self.t_start
        speed = self.t_command.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        ahead = grid.direction_goal(start, self.t_command / speed, cfg)
        parts, at = [], start
        for leg in range(self.t_points.shape[1]):
            goal = self.t_points[:, leg]
            initial = grid.point_goal(goal, cfg)
            if leg == 0:
                initial = torch.where(self.t_steering[:, None, None], ahead, initial)
            value = grid.distance_field(self.nav_cost, initial, cfg)
            chain = grid.trace(value, self.nav_cost, at, cfg)
            exit_ = grid.cell_centers(cfg, at.device).view(-1, 2)[chain[:, -1]]
            end = torch.where(self.t_steering[:, None], exit_, goal)
            plan = grid.shortcut(chain, value, self.nav_boxes, at, end, cfg)
            used = (leg < self.t_count) & ((leg == 0) | ~self.t_steering)
            parts.append(torch.where(used[:, None, None], plan.points, at[:, None]))
            at = torch.where(used[:, None], end, at)
        points = torch.cat(parts, 1)
        return points, grid.polyline_length(points)

    # ------------------------------------------------------------- recording

    def advance(self, state):
        index = self.nav_index.clone()
        was_done = self.nav_done.clone()
        logging_out = super().advance(state)
        live, rows = self.t_outcome == 0, self.nav_rows
        now = self._clock()
        passed = live & ((self.nav_index > index) | (self.nav_done & ~was_done))
        self.t_arrival[rows[passed], index[passed]] = now[passed]
        self.t_reached += passed.long()
        self.t_replans += (live & (self.replan_age == 0)).long()
        self.t_falls += (live & self.recovering & ~self.t_was_down).long()
        self.t_was_down.copy_(self.recovering)
        clearance = self._box_clearance()
        touching = clearance < self.config.touch_margin
        self.t_touch += (live & touching).long()
        self.t_clearance.copy_(
            torch.where(live, torch.minimum(self.t_clearance, clearance), self.t_clearance)
        )
        xy = self._xy()
        error = (self.nav_velocity - self.nav_command).norm(dim=-1)
        entry = torch.stack(
            (
                xy[:, 0],
                xy[:, 1],
                logging_out["nav/teacher_cross_track"],
                touching.float(),
                self.recovering.float(),
                torch.where(self.t_steering, error, math.nan),
            ),
            -1,
        )
        step = self.t_step.clamp_max(self.limit - 1)
        self.t_log[rows[live], step[live]] = entry[live]
        self.t_step += live.long()

        end = self.t_seconds[rows, self.t_count - 1]
        over = self.t_steering & (now >= end)
        way = self.t_command / self.t_command.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        progress = ((xy - self.t_start) * way).sum(-1)
        asked = self.t_command.norm(dim=-1) * end
        enough = progress >= VELOCITY_PROGRESS * asked
        for name, ended in (
            ("goal", (self.nav_done & ~self.t_steering) | (over & enough)),
            ("missed", over & ~enough),
            ("down", self.nav_down > MAX_DOWN_SECONDS),
            ("stuck", self.nav_stuck > MAX_STUCK_SECONDS),
            ("timeout", now >= end + OVERTIME_SECONDS),
        ):
            self.t_outcome[ended & (self.t_outcome == 0)] = OUTCOMES.index(name)
        if not self._written and not bool((self.t_outcome == 0).any()):
            self.write()
            if self.exit_when_done:
                logging.shutdown()
                os._exit(0)
        return logging_out

    def write(self):
        """One CSV row per trial, and the arrays the plots draw."""
        self._written = True
        cfg = self.config
        os.makedirs(cfg.output, exist_ok=True)
        route, planned = self.planned_route()
        data = {
            name: getattr(self, f"t_{name}").cpu().numpy()
            for name in (
                "outcome", "step", "falls", "replans", "touch", "clearance", "reached",
                "arrival", "log", "steering", "points", "seconds", "count", "command", "yaw",
            )
        }
        planned, route = planned.cpu().numpy(), route.cpu().numpy()
        boxes = self.nav_layout.cpu().numpy()
        table = []
        for env in range(len(route)):
            steps = min(int(data["step"][env]), self.limit)
            walk, count = data["log"][env, :steps], int(data["count"][env])
            steering = bool(data["steering"][env])
            seconds, arrival = data["seconds"][env, :count], data["arrival"][env, :count]
            late = np.abs(arrival - seconds)[np.isfinite(arrival)]
            track = walk[:, 2][walk[:, 2] > 0]
            asked = float(np.linalg.norm(data["command"][env]))
            if not steering:
                asked = float(planned[env] / seconds[-1])
            table.append(
                {
                    "trial": cfg.trial_offset + env,
                    "policy": cfg.policy,
                    "set": cfg.trial_set,
                    "mode": "velocity" if steering else "waypoints",
                    "boxes": int(boxes[env, :, 6].sum()),
                    "outcome": OUTCOMES[int(data["outcome"][env])],
                    "touched": int(data["touch"][env] > 0),
                    "touch_seconds": round(float(data["touch"][env]) * self.dt, 3),
                    "min_clearance_m": round(float(data["clearance"][env]), 4),
                    "falls": int(data["falls"][env]),
                    "duration_s": round(steps * self.dt, 3),
                    "waypoints": 0 if steering else count,
                    "reached": 0 if steering else int(data["reached"][env]),
                    "asked_speed": round(asked, 3),
                    "deadline_error_s": round(float(late.mean()), 3)
                    if len(late) and not steering
                    else "",
                    "velocity_error": round(float(np.nanmean(walk[25:, 5])), 3)
                    if steering and steps > 26
                    else "",
                    "planned_m": round(float(planned[env]), 3),
                    "walked_m": round(
                        float(np.linalg.norm(np.diff(walk[:, :2], axis=0), axis=1).sum()), 3
                    ),
                    "track_mean_m": round(float(track.mean()), 4) if len(track) else 0.0,
                    "track_p95_m": round(float(np.quantile(track, 0.95)), 4)
                    if len(track)
                    else 0.0,
                    "track_max_m": round(float(track.max()), 4) if len(track) else 0.0,
                    "replans": int(data["replans"][env]),
                }
            )
        tag = f"{cfg.trial_offset:05d}"
        with open(os.path.join(cfg.output, f"trials_{tag}.csv"), "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        np.savez_compressed(
            os.path.join(cfg.output, f"paths_{tag}.npz"),
            trial=np.arange(len(route)) + cfg.trial_offset,
            walk=data["log"][:, :, :5],
            route=route,
            boxes=boxes,
            waypoints=data["points"],
            count=np.where(data["steering"], 0, data["count"]),
            command=data["command"],
            inflate=cfg.planner.inflate,
        )
        log.warning("[trials] wrote %d trials to %s", len(table), cfg.output)
