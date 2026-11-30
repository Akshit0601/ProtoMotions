"""Metatron waypoint following from target streams, optional style and velocity.

Uses the same path logic as metatron_waypoints.py: waypoints, deadlines, arrival,
looping, keys, markers and recording. The prompt carries only two streams.
Which parts of each are switched on, and their offsets, come from
metatron_waypoints_masked_config.py (``GoalParts``). The defaults are:

  World (global) stream: where to be, which way to face, by when.
    One torso goal per visible waypoint slot:
      - translation: XY only. Height is left to the local stream below.
      - rotation:    heading only, along the path segment ending at that waypoint.
      - deadline:    now + (path distance to the waypoint) / parts.path.speed.

  Local stream: what posture to be in at those same moments.
    One torso goal per slot, at the same deadline as that slot's waypoint, and
    shown only where the waypoint is shown:
      - translation: torso height above the lowest body = the default standing
        height (the get-up reference, ``upright_height``).
      - rotation:    torso level (identity once the stream strips heading).
    The local stream drops world XY and heading (compute_local_pose_samples),
    so it cannot contradict the world goals.

  Style token: masked by default; parts.style.preset = walk | run | auto shows
  5 frames of that clip, sliding with the clock.
  Velocity command: masked by default; parts.velocity.enabled steers toward the
  current waypoint at parts.velocity.speed (default: parts.path.speed).
  Scene: parts.scene.enabled adds static boxes of different sizes and feeds the
  nearest ones to the scene-box tokens (metatron_scene_clutter.py).
  Trace: parts.trace.output saves a top-down PNG of the walked path
  (path_tracer.py).
  Get-up recovery: unchanged. While fallen, world goals are hidden and the
  local stream carries the built-in get-up torso-height goals instead.

Run:
  python protomotions/inference_agent.py --simulator mujoco --num-envs 1 \\
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \\
      --inference-config examples/inference/metatron_waypoints_masked.py

Env vars: ARRIVE_RADIUS, VISIBLE_WAYPOINTS, LOOP, STAND_START,
LOCK_CAMERA and RECORD_S work as in metatron_waypoints.py. WAYPOINTS, PATH_FRAME,
PATH_SPEED, PATH_VELOCITY, LOOKAHEAD_S, STYLE, STYLE_VELOCITY, UPRIGHT and
FACE_PATH are replaced by the goal-parts config.
"""

from dataclasses import dataclass, field

import logging
import os

import torch

from examples.inference import metatron_grid_probe as grid_probe
from examples.inference import metatron_scene_clutter as scene_clutter
from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_waypoints import (
    WaypointPathControl,
    WaypointPathControlConfig,
)
from examples.inference.metatron_waypoints_masked_config import GoalParts
from examples.inference.path_tracer import PathTracer
from protomotions.envs.control.masked_mimic_tasks.goals import BodyGoal, pack_goals
from protomotions.utils.robot_heading import (
    heading_to_quat_for_forward_axis,
    semantic_forward_xy,
)

log = logging.getLogger("metatron_waypoints")


@dataclass
class MaskedWaypointControlConfig(WaypointPathControlConfig):
    _target_: str = "examples.inference.metatron_waypoints_masked.MaskedWaypointControl"
    style: str = "off"
    use_velocity: bool = False
    parts: GoalParts = field(default_factory=GoalParts)

    def sync_parts(self):
        """The goal-parts config owns the path and the style
        (WAYPOINTS, PATH_FRAME, PATH_SPEED, PATH_VELOCITY, LOOKAHEAD_S, STYLE and
        STYLE_VELOCITY are ignored)."""
        self.waypoints = tuple(tuple(float(v) for v in p) for p in self.parts.path.waypoints)
        self.path_frame = self.parts.path.frame
        self.path_speed = float(self.parts.path.speed)
        lookahead = self.parts.path.lookahead_seconds
        self.max_lookahead_seconds = float("inf") if lookahead is None else lookahead
        self.style = self.parts.style.preset
        self.style_velocity = self.parts.style.velocity
        self.use_velocity = self.parts.velocity.enabled

    def validate(self):
        self.sync_parts()
        super().validate()
        self.parts.validate()
        if not self.canvas.has_local_stream:
            raise ValueError("Needs a model trained with the local target stream")
        if self.getup is None:
            raise ValueError("Needs get-up recovery (it defines the upright height)")


class MaskedWaypointControl(WaypointPathControl):
    """World waypoint goals plus a matching posture local goal per slot."""

    def __init__(self, config, inputs):
        config.sync_parts()  # before the parent builds the path and loads the style clip
        super().__init__(config, inputs)
        local = config.parts.local
        num_bodies = inputs.robot.kinematic_info.num_bodies
        # One local target pose, reused for every slot. Only the anchor is
        # unmasked. Every other body sits at z=0 so the lowest-body reference
        # is 0 and the anchor's local height is exactly its z.
        pos = torch.zeros(num_bodies, 3, device=inputs.device)
        pos[self.anchor, 2] = self.upright_height + local.height_offset
        rot = torch.zeros(num_bodies, 4, device=inputs.device)
        rot[:, 3] = 1  # identity: level torso (heading is stripped anyway)
        self.posture_pos = self.state.constant("posture_pos", pos)
        self.posture_rot = self.state.constant("posture_rot", rot)
        self.anchor_slot = self.body_ids.index(self.anchor)
        # Local torso [position, rotation] switches.
        self.local_parts = self.state.constant(
            "local_parts",
            torch.tensor((local.torso_height, local.torso_rotation), device=inputs.device),
        )
        trace = config.parts.trace
        self.tracer = None
        if trace.output is not None:
            scene = config.parts.scene
            boxes = (
                scene_clutter.build_boxes(scene, config.parts.path.waypoints)
                if scene.enabled
                else ()
            )
            self.tracer = PathTracer(
                trace.output,
                inputs.dt,
                trace.save_every_seconds,
                trace.arrow_every_seconds,
                boxes,
            )
        self.probe = None
        if inputs.headless and os.environ.get("GRID_RESULT"):
            self.probe = grid_probe.GridProbe(self)

    # ------------------------------------------------------------- trace

    def _set_path(self, env_ids):
        super()._set_path(env_ids)
        active = self._active_env()
        if self.tracer is None or not bool((env_ids == active).any()):
            return
        ids = torch.tensor([active], device=self.inputs.device)
        origin = self.inputs.reference.spawn_translation(ids)[0, :2]
        self.tracer.start(origin.tolist(), self.path[active, 1:].tolist(), self.config.arrive_radius)

    def advance(self, state):
        logging_out = super().advance(state)
        if self.probe is not None:
            self.probe.step()
        if self.tracer is not None:
            active = self._active_env()
            forward = semantic_forward_xy(
                self.body_rot[active : active + 1, self.anchor], self.forward_axis, w_last=True
            )[0]
            ids = torch.tensor([active], device=self.inputs.device)
            finished = bool(self._finished(ids)[0])
            self.tracer.add(
                self.body_pos[active, self.anchor, :2].tolist(),
                float(torch.atan2(forward[1], forward[0])),
                bool(self.recovering[active]),
                int(self.path_index[active]) - 1 + int(finished),
                finished,
            )
        return logging_out

    def close(self):
        if self.tracer is not None:
            self.tracer.save()
            log.warning("[trace] path plot saved to %s", self.tracer.output)
        super().close()

    def _world_goal(self, slot, xy, heading, deadline, visible):
        parts = self.config.parts.world
        position = rotation = None
        if parts.torso_xy or parts.torso_height:
            position = self._goal_positions(xy)
            position[:, 2] += parts.height_offset
        if parts.torso_heading or parts.torso_full_rotation:
            # Facing along the segment, level: full rotation uses all of it,
            # heading-only keeps just the yaw.
            rotation = heading_to_quat_for_forward_axis(
                heading, self.forward_axis, w_last=True
            )
        return BodyGoal(
            self.anchor,
            slot,
            deadline,
            visible,
            position=position,
            rotation=rotation,
            translation=(parts.torso_xy, parts.torso_height),
            orientation=(parts.torso_full_rotation, parts.torso_heading),
        )

    def _pack_prompt(self, env_ids=None):
        selected = slice(None) if env_ids is None else env_ids
        world = self.config.parts.world
        canvas = self.config.canvas
        clock = self._clock()[selected]
        recovering = self.recovering[selected]
        standing = ~recovering
        body_pos, body_rot = self.body_pos[selected], self.body_rot[selected]
        min_time = self.config.min_target_time_seconds
        plan = self._slot_plan(selected)

        goals = []
        if world.enabled:
            for slot, (xy, heading, seconds, visible) in enumerate(plan):
                ahead = (seconds + world.time_shift).clamp_min(min_time)
                goals.append(
                    self._world_goal(slot, xy, heading, clock + ahead, visible & standing)
                )
        packed = pack_goals(
            goals,
            clock=clock,
            body_count=len(self.inputs.robot.kinematic_info.body_names),
            conditionable_ids=self.body_ids,
            anchor_id=self.anchor,
            frames=canvas.num_masked_future_steps,
            style_frames=canvas.style_frames or 0,
            ground_height=self.inputs.ground_height(body_pos[:, self.anchor]),
            **self._velocity(plan, selected, body_pos, standing),
        )
        if not world.time_offset:
            packed.time_offsets = torch.zeros_like(packed.time_offsets)
        if self.config.parts.local.enabled:
            self._pack_posture(packed, plan, clock, standing)
        if self.style_name != "off":
            self._pack_style(packed, clock, recovering)
        if recovering.any():
            self._pack_getup(packed, recovering, clock, body_pos, body_rot)
        return packed

    def _velocity(self, plan, selected, body_pos, standing):
        """Steering command: world XY toward the current waypoint (pack_goals kwargs)."""
        parts = self.config.parts.velocity
        if not parts.enabled:
            return {}
        direction = plan[0][0] - body_pos[:, self.anchor, :2]
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        speed = self.path_speed[selected] if parts.speed is None else parts.speed
        velocity = direction * torch.as_tensor(speed, device=direction.device).reshape(-1, 1)
        mask = (standing & ~self._finished(selected))[:, None]
        return dict(velocity=velocity, velocity_mask=mask)

    def _pack_posture(self, packed, plan, clock, standing):
        """Local slots: the posture goal at each visible waypoint's deadline."""
        local = self.config.parts.local
        _, _, seconds, visible = zip(*plan)
        shown = torch.stack(visible, dim=1) & standing[:, None]  # [E, S]
        ahead = (torch.stack(seconds, dim=1) + local.time_shift).clamp_min(
            self.config.min_target_time_seconds
        )
        count, frames = packed.local_time_offsets.shape
        slots = shown.shape[1]  # num_slots <= frames
        frame_masks = torch.zeros(count, frames, dtype=torch.bool, device=shown.device)
        frame_masks[:, :slots] = shown
        offsets = torch.zeros(count, frames, device=shown.device)
        offsets[:, :slots] = ahead
        body_masks = torch.zeros(
            count, frames, len(self.body_ids), 2, dtype=torch.bool, device=shown.device
        )
        body_masks[:, :, self.anchor_slot] = frame_masks[..., None] & self.local_parts

        # Write new tensors (local_ref_pos aliases the world ref_pos). Fallen
        # rows are left for the get-up goals.
        row = standing[:, None]
        pose_row = standing[:, None, None, None]
        packed.local_ref_pos = torch.where(pose_row, self.posture_pos, packed.local_ref_pos)
        packed.local_ref_rot = torch.where(pose_row, self.posture_rot, packed.local_ref_rot)
        packed.local_target_poses_masks = torch.where(
            row, frame_masks, packed.local_target_poses_masks
        )
        packed.local_target_bodies_masks = torch.where(
            row, body_masks.flatten(1), packed.local_target_bodies_masks
        )
        packed.local_target_times = torch.where(
            row, clock[:, None] + offsets, packed.local_target_times
        )
        shown_offsets = offsets if local.time_offset else torch.zeros_like(offsets)
        packed.local_time_offsets = torch.where(
            row, shown_offsets, packed.local_time_offsets
        )


def apply_inference_overrides(configs, args) -> None:
    waypoints.apply_inference_overrides(configs, args, config_cls=MaskedWaypointControlConfig)
    parts = configs.env.control_components["masked_mimic"].parts
    grid_probe.apply_overrides(parts)
    parts.validate()
    scene_clutter.install(configs, parts.scene, parts.path.waypoints, args.num_envs)
