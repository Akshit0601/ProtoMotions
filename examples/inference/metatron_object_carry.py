"""Metatron object carry: walk a fixed curved path with an object in a Dex3 hand.

Driven by scripts/eval_metatron_object_carry.py (see the experiment config in
metatron_object_carry_config.py). This module provides:

1. ``load_grasps``: the per-shape grasps found by scripts/search_dex3_grasp.py
   (object size, right-arm configuration, finger targets, object-in-palm pose),
   and ``hand_target``: the right hand's pose relative to the torso in that arm
   configuration (forward kinematics on the robot asset).

2. ``sample_objects`` / ``make_scenes``: one dynamic primitive per env (shape
   round-robin, fixed size, sampled mass) in the scene library. Newton builds
   it as a free rigid body in that env's world (plus two small parked decoys,
   so every world has the same shape types; see make_scenes). At reset it rests
   on the ground 1 m to the robot's left; the eval script puts it in the hand.

3. ``CarryControl``: metatron_waypoints_masked.py's control with
     - world stream:  torso XY + heading goals at the path waypoints (hidden
                      until release), deadlines from the env's speed
     - local stream:  one constant posture goal per slot, at fixed seconds
                      ahead: torso at standing height and level, the right
                      hand at its shape's grasp pose (position + orientation;
                      the left arm is free)
     - velocity:      the env's speed toward the current waypoint (zero, but
                      shown, before release: stand still)
   Style and scene-box tokens stay masked; the object is never shown.

4. ``install``: the inference hook. Besides the control and the scenes, it
   swaps the simulated robot for G1 + Dex3 (``mjcf/g1_dex3_markers.xml``: the
   G1 body the policy knows, its rubber-hand marker bodies kept, Dex3 hands in
   place of the rubber hands). The policy still sees and drives the 29 G1
   joints; the finger joints are Newton hidden joints, PD-held at targets the
   eval script sets.
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_object_carry_config import SHAPES, CarryExperiment
from examples.inference.metatron_waypoints_masked import (
    MaskedWaypointControl,
    MaskedWaypointControlConfig,
)
from protomotions.components.scene_lib import (
    BoxSceneObject,
    CylinderSceneObject,
    ObjectOptions,
    Scene,
    SphereSceneObject,
)
from protomotions.envs.control.base import ControlComponent
from protomotions.envs.control.scene_boxes_control import (
    SceneBoxesControl,
    SceneBoxesControlConfig,
)

log = logging.getLogger("metatron_object_carry")

HAND = "right_rubber_hand"  # the policy's right-hand body (a marker on the wrist)
TORSO = "torso_link"
PHYSICS_ASSET = "mjcf/g1_dex3_markers.xml"
# right_hand_palm_link in the right_rubber_hand frame (both are fixed children
# of right_wrist_yaw_link, unrotated: palm at x 0.0415 y -0.003, marker at x 0.12).
PALM_IN_HAND = (0.0415 - 0.12, -0.003, 0.0)
PARK_XY = (0.0, 1.0)  # object rest spot at reset, scene frame (robot frame at spawn)
DECOY_X = -30.0  # m behind the start: where the inactive shapes rest
DECOY_SIZE = 0.03  # m
DECOY_MASS = 0.05  # kg
SHAPE_COLORS = {
    "cube": (0.85, 0.45, 0.15),
    "sphere": (0.2, 0.55, 0.85),
    "cylinder": (0.35, 0.7, 0.3),
}


# ---------------------------------------------------------------- grasps


@dataclass
class Grasp:
    shape: str
    size_a: float  # cube edge | sphere radius | cylinder radius (m)
    size_b: float  # cylinder height (m); 0 otherwise
    arm: Dict[str, float]  # right arm joints the grasp held in (settled)
    fingers: Dict[str, float]  # right-hand finger joint targets
    object_in_hand: Tuple[float, float, float]  # object centre, HAND frame
    holds_masses_kg: Tuple[float, ...]
    hand_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # HAND rel. torso
    hand_rot: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # xyzw


def load_grasps(path: str, shapes) -> Dict[str, Grasp]:
    data = json.loads(Path(path).read_text())
    if data.get("robot") != "g1_dex3" or data.get("hand") != "right":
        raise ValueError(f"{path}: expected a g1_dex3 right-hand grasp file")
    grasps = {}
    for shape in shapes:
        entry = data["shapes"].get(shape)
        if entry is None:
            raise ValueError(f"{path}: no grasp for {shape}")
        size = entry["size"]
        size_a = size["edge"] if shape == "cube" else size["radius"]
        joints = entry["joint_settled"]
        palm = entry["object_in_palm"]
        if palm["frame"] != "right_hand_palm_link":
            raise ValueError(f"{path}: {shape} object pose is not in the palm frame")
        grasps[shape] = Grasp(
            shape=shape,
            size_a=float(size_a),
            size_b=float(size.get("height", 0.0)),
            arm={k: v for k, v in joints.items() if "_hand_" not in k},
            fingers={k: v for k, v in entry["joint_targets"].items() if "_hand_" in k},
            object_in_hand=tuple(
                a + b for a, b in zip(PALM_IN_HAND, palm["position_m"])
            ),
            holds_masses_kg=tuple(entry["holds_masses_kg"]),
        )
    return grasps


def hand_target(asset_path: str, arm: Dict[str, float]):
    """HAND's pose relative to the torso (torso frame), with the arm joints
    ``arm`` and every other joint at zero: (pos [3], quat xyzw [4])."""
    import mujoco
    import numpy as np

    xml = Path(asset_path).read_text()
    xml = re.sub(r"<contact>.*?</contact>", "", xml, flags=re.S)  # names the floor
    asset_dir = str(Path(asset_path).resolve().parent)
    xml = re.sub(r'meshdir="([^"]*)"', lambda m: f'meshdir="{asset_dir}/{m.group(1)}"', xml)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for name, value in arm.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_kinematics(model, data)
    torso, hand = model.body(TORSO).id, model.body(HAND).id
    rot = data.xmat[torso].reshape(3, 3)
    pos = rot.T @ (data.xpos[hand] - data.xpos[torso])
    inverse, quat = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(inverse, data.xquat[torso])
    mujoco.mju_mulQuat(quat, inverse, data.xquat[hand])  # wxyz
    w, x, y, z = (float(v) for v in quat)
    return tuple(float(v) for v in pos), (x, y, z, w)


# ---------------------------------------------------------------- objects


@dataclass
class ObjectSpec:
    env_id: int
    shape: str
    size_a: float  # cube edge | sphere radius | cylinder radius (m)
    size_b: float  # cylinder height (m); 0 otherwise
    mass: float  # kg
    speed: float  # commanded m/s

    @property
    def object_index(self) -> int:
        """The active object's index in the env's scene (``SHAPES`` order)."""
        return SHAPES.index(self.shape)

    @property
    def half_height(self) -> float:
        if self.shape == "cube":
            return self.size_a / 2
        if self.shape == "sphere":
            return self.size_a
        return self.size_b / 2


def sample_objects(exp: CarryExperiment, grasps: Dict[str, Grasp]) -> List[ObjectSpec]:
    rng = random.Random(exp.seed)
    specs = []
    for env_id in range(exp.num_envs):
        shape = exp.shapes[env_id % len(exp.shapes)]
        grasp = grasps[shape]
        specs.append(
            ObjectSpec(
                env_id=env_id,
                shape=shape,
                size_a=grasp.size_a,
                size_b=grasp.size_b,
                mass=round(rng.uniform(*exp.mass_kg), 3),
                speed=round(rng.uniform(*exp.speed_mps), 3),
            )
        )
    return specs


def _primitive(shape, size_a, size_b, translation, options):
    pose = dict(translation=translation, rotation=(0.0, 0.0, 0.0, 1.0), options=options)
    if shape == "cube":
        return BoxSceneObject(width=size_a, depth=size_a, height=size_a, **pose)
    if shape == "sphere":
        return SphereSceneObject(radius=size_a, **pose)
    return CylinderSceneObject(radius=size_a, height=size_b, **pose)


def make_scenes(specs: List[ObjectSpec], friction: float) -> List[Scene]:
    """One scene per env: one object of every shape, in ``SHAPES`` order.

    Newton's MuJoCo solver needs the same shape types, in the same order, in
    every world, so each world holds all three. The env's sampled one is the
    active object (index ``SHAPES.index(spec.shape)``), resting on the ground
    beside the robot; the other two are tiny, light decoys parked far away and
    never touched. Sizes and masses may differ per world.
    """
    scenes = []
    for spec in specs:
        objects = []
        for index, shape in enumerate(SHAPES):
            active = shape == spec.shape
            options = ObjectOptions(
                fix_base_link=False,
                mass=spec.mass if active else DECOY_MASS,
                static_friction=friction,
                dynamic_friction=friction,
                color=SHAPE_COLORS[shape],
            )
            if active:
                size_a, size_b = spec.size_a, spec.size_b
                translation = (PARK_XY[0], PARK_XY[1], spec.half_height)
            else:
                size_a, size_b = DECOY_SIZE, 2 * DECOY_SIZE
                translation = (DECOY_X, 2.0 * index, 2 * DECOY_SIZE)
            objects.append(_primitive(shape, size_a, size_b, translation, options))
        scenes.append(Scene(objects=objects))
    return scenes


def hidden_joint_control() -> Dict[str, Dict[str, float]]:
    """The Dex3 finger gains (g1_dex3's), for Newton's hidden joints."""
    from protomotions.robot_configs import g1_dex3

    return {
        pattern: {k: v for k, v in asdict(info).items() if v is not None}
        for pattern, info in g1_dex3.control_overrides().items()
        if "_hand_" in pattern
    }


# ---------------------------------------------------------------- scene boxes


@dataclass
class HiddenObjectSceneBoxesConfig(SceneBoxesControlConfig):
    _target_: str = "examples.inference.metatron_object_carry.HiddenObjectSceneBoxes"


class HiddenObjectSceneBoxes(SceneBoxesControl):
    """The stock empty scene-box stream, allowed alongside the carried object.

    The stock control refuses a scene library with objects (the policy would
    be told there are none). Here that is the experiment: the carried object
    is deliberately not an input.
    """

    def __init__(self, config, inputs):
        ControlComponent.__init__(self, config, inputs)


# ---------------------------------------------------------------- control


@dataclass
class CarryControlConfig(MaskedWaypointControlConfig):
    _target_: str = "examples.inference.metatron_object_carry.CarryControl"
    env_speeds: Tuple[float, ...] = ()  # per env, m/s
    # Per env: the right hand's pose relative to a level torso (torso frame).
    env_hand_pos: Tuple[Tuple[float, float, float], ...] = ()
    env_hand_rot: Tuple[Tuple[float, float, float, float], ...] = ()  # xyzw
    hand_rotation: bool = True
    torso_height_offset: float = 0.0
    local_slot_seconds: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5)
    grasp_seconds: float = 2.0  # release: the path starts

    def validate(self):
        super().validate()
        if not self.parts.local.enabled:
            raise ValueError("object carry needs the local posture stream")
        if not self.parts.velocity.enabled or self.parts.velocity.speed is not None:
            raise ValueError("object carry needs velocity.enabled with speed=None (per env)")


class CarryControl(MaskedWaypointControl):
    """Waypoint goals + an upright, holding posture + per-env speed (module doc)."""

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        device = inputs.device
        num_envs = inputs.num_envs
        for name in ("env_speeds", "env_hand_pos", "env_hand_rot"):
            if len(getattr(config, name)) != num_envs:
                raise ValueError(f"{name} needs one value per env")
        if tuple(float(v) for v in self.forward_axis) != (1.0, 0.0):
            raise ValueError("the hand target assumes the robot faces +x")
        names = inputs.robot.kinematic_info.body_names
        self.hand = names.index(HAND)
        self.hand_slot = self.body_ids.index(self.hand)
        self.env_speeds = self.state.constant(
            "env_speeds", torch.tensor(config.env_speeds, dtype=torch.float, device=device)
        )
        self.released = self.state.add("released", (), torch.bool, False)

        # The posture, in the torso heading frame (the torso level, facing +x).
        # Every other body sits at z=0 (the feet), so heights read as heights
        # above the feet.
        torso_z = self.upright_height + config.torso_height_offset
        num_bodies = inputs.robot.kinematic_info.num_bodies
        pos = torch.zeros(num_envs, num_bodies, 3, device=device)
        pos[:, self.anchor, 2] = torso_z
        pos[:, self.hand] = torch.tensor(config.env_hand_pos, device=device)
        pos[:, self.hand, 2] += torso_z
        rot = torch.zeros(num_envs, num_bodies, 4, device=device)
        rot[..., 3] = 1
        rot[:, self.hand] = torch.tensor(config.env_hand_rot, device=device)
        self.carry_pos = self.state.constant("carry_pos", pos)
        self.carry_rot = self.state.constant("carry_rot", rot)
        self._prompt_rows = [slice(None)]  # rows of the prompt being packed

    # ---------------------------------------------------------- lifecycle

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self.path_speed[env_ids] = self.env_speeds[env_ids]

    def advance(self, state):
        logging_out = super().advance(state)
        due = ~self.released & (self._clock() >= self.config.grasp_seconds)
        if due.any():
            ids = due.nonzero().flatten()
            self._set_path(ids)  # the path starts where the robot stands now
            self.released[ids] = True
        return logging_out

    # ---------------------------------------------------------- prompt

    def _pack_prompt(self, env_ids=None):
        self._prompt_rows[0] = slice(None) if env_ids is None else env_ids
        return super()._pack_prompt(env_ids)

    def _slot_plan(self, selected):
        released = self.released[selected]
        return [
            (xy, heading, seconds, visible & released)
            for xy, heading, seconds, visible in super()._slot_plan(selected)
        ]

    def _velocity(self, plan, selected, body_pos, standing):
        out = super()._velocity(plan, selected, body_pos, standing)
        if out:
            # Zero (but shown) before release: stand still.
            out["velocity"] = out["velocity"] * self.released[selected, None]
        return out

    def _pack_posture(self, packed, plan, clock, standing):
        """Every local slot: torso upright and level, right hand at the grasp pose."""
        local = self.config.parts.local
        rows = self._prompt_rows[0]
        count, frames = packed.local_time_offsets.shape
        device = clock.device
        seconds = torch.tensor(self.config.local_slot_seconds[:frames], device=device)
        slots = seconds.numel()
        frame_masks = torch.zeros(count, frames, dtype=torch.bool, device=device)
        frame_masks[:, :slots] = standing[:, None]
        offsets = torch.zeros(count, frames, device=device)
        offsets[:, :slots] = seconds
        body_masks = torch.zeros(
            count, frames, len(self.body_ids), 2, dtype=torch.bool, device=device
        )
        body_masks[:, :, self.anchor_slot] = frame_masks[..., None] & self.local_parts
        body_masks[:, :, self.hand_slot, 0] = frame_masks
        if self.config.hand_rotation:
            body_masks[:, :, self.hand_slot, 1] = frame_masks

        row = standing[:, None]
        pose_row = standing[:, None, None, None]
        packed.local_ref_pos = torch.where(
            pose_row, self.carry_pos[rows][:, None], packed.local_ref_pos
        )
        packed.local_ref_rot = torch.where(
            pose_row, self.carry_rot[rows][:, None], packed.local_ref_rot
        )
        packed.local_target_poses_masks = torch.where(
            row, frame_masks, packed.local_target_poses_masks
        )
        packed.local_target_bodies_masks = torch.where(
            row, body_masks.flatten(1), packed.local_target_bodies_masks
        )
        packed.local_target_times = torch.where(
            row, clock[:, None] + offsets, packed.local_target_times
        )
        shown = offsets if local.time_offset else torch.zeros_like(offsets)
        packed.local_time_offsets = torch.where(row, shown, packed.local_time_offsets)


# ---------------------------------------------------------------- install


def install(
    configs, args, exp: CarryExperiment, specs: List[ObjectSpec], grasps: Dict[str, Grasp]
) -> None:
    """Inference hook body: carry control, object scenes, the Dex3 physics robot."""
    if args.simulator != "newton":
        raise ValueError("object carry needs --simulator newton (dynamic objects, fingers)")
    waypoints.apply_inference_overrides(configs, args, config_cls=CarryControlConfig)
    control = configs.env.control_components["masked_mimic"]
    parts = control.parts
    parts.path.waypoints = tuple(tuple(map(float, p)) for p in exp.waypoints)
    parts.path.frame = "robot"
    parts.path.speed = float(sum(exp.speed_mps) / 2)  # replaced per env at reset
    parts.path.lookahead_seconds = None
    parts.world.enabled = True
    parts.world.torso_xy = True
    parts.world.torso_height = False
    parts.world.torso_heading = True
    parts.world.torso_full_rotation = False
    parts.local.enabled = True
    parts.local.torso_height = True
    parts.local.torso_rotation = True
    parts.style.preset = "off"
    parts.velocity.enabled = True
    parts.velocity.speed = None  # per-env path_speed
    parts.scene.enabled = False
    parts.trace.output = None
    parts.validate()

    # The hand pose of each shape's grasp, from the physics asset.
    from protomotions.assets import resolve_asset_root

    asset = resolve_asset_root(configs.robot.asset.asset_root) / PHYSICS_ASSET
    for grasp in grasps.values():
        grasp.hand_pos, grasp.hand_rot = hand_target(str(asset), grasp.arm)

    carry = exp.carry
    control.arrive_radius = exp.arrive_radius
    control.status_print_interval_seconds = 0.0
    control.env_speeds = tuple(s.speed for s in specs)
    control.env_hand_pos = tuple(grasps[s.shape].hand_pos for s in specs)
    control.env_hand_rot = tuple(grasps[s.shape].hand_rot for s in specs)
    control.hand_rotation = carry.hand_rotation
    control.torso_height_offset = carry.torso_height_offset
    control.local_slot_seconds = tuple(carry.slot_seconds)
    control.grasp_seconds = exp.grasp.release_seconds

    configs.scene_lib.scene_file = None
    configs.scene_lib.inline_scenes = make_scenes(specs, exp.friction)
    configs.simulator.asset_override = PHYSICS_ASSET
    configs.simulator.hidden_joint_control = hidden_joint_control()
    base = configs.env.control_components["scene_boxes"]
    configs.env.control_components["scene_boxes"] = HiddenObjectSceneBoxesConfig(
        max_objects=base.max_objects, max_boxes_per_object=base.max_boxes_per_object
    )
    log.warning(
        "[carry] %d envs, Dex3 right hand: %s; mass %.2f-%.2f kg; speed %.2f-%.2f m/s",
        len(specs),
        ", ".join(f"{n} {sum(s.shape == n for s in specs)}" for n in exp.shapes),
        exp.mass_kg[0], exp.mass_kg[1], exp.speed_mps[0], exp.speed_mps[1],
    )
    for shape, grasp in grasps.items():
        log.warning(
            "[carry] %s grasp: hand at %s (torso frame), held %s kg in the search",
            shape, tuple(round(v, 3) for v in grasp.hand_pos), grasp.holds_masses_kg,
        )
