"""Keyboard velocity steering for the PPO-fine-tuned MaskedMimic decoder
(examples/experiments/masked_mimic/g1_steering_decoder_ppo.py).

The recipe's ``SteeringControl`` draws random commands; this swaps it for a
keyboard-driven subclass that publishes the same ``steering.*`` names, so the
prior's velocity token, the decoder's command and the arrows all follow the keys.
Keys act on the robot the camera follows (O switches robot).

Run (visible window):
  python protomotions/inference_agent.py \
      --checkpoint results/g1_steer_decoder_ppo_strict/last.ckpt --simulator newton \
      --num-envs 4 --inference-config examples/inference/steering_ppo_keyboard.py

Every reset (start, R, after a fall) puts the robot in the G1's default standing
pose (``robot.default_dof_pos``, root at ``default_root_height``), not a pose
from the motion clip, so ``--motion-file`` is not needed. The env still loads a
motion library, so if the checkpoint's clip is missing a local one is loaded
(unused). STAND_START=0 restores clip-pose resets.

Keys:
  C / Z   speed +/- 0.1 m/s (0 - 2.0)        X   stop / resume
  W / S   turn movement (and facing) +/- 15 deg
  A / D   turn facing only +/- 15 deg (strafing; NOT trained in phase 1)
  G       toggle random training-style commands for this robot
  O       switch robot    Q quit    (camera locked; LOCK_CAMERA=0 frees it)

Red arrow = movement direction, blue arrow = facing. Status prints every 2 s.
"""

import logging
import math
import os

import torch

from protomotions.envs.control.steering_control import (
    SteeringControl,
    SteeringControlConfig,
)

if os.environ.get("LOCK_CAMERA", "1") == "1":
    from examples.inference.locked_camera import install as _lock_camera

    _lock_camera()

STAND_START = os.environ.get("STAND_START", "1") == "1"
FALLBACK_MOTION_FILE = "data/motion_for_trackers/g1_bones_seed_mini.pt"


def _install_stand_start():
    """Route every env reset to the default standing pose (force_default_mask)."""
    from protomotions.envs.base_env.env import BaseEnv

    orig_reset = BaseEnv.reset

    def reset(self, env_ids=None, sample_flat=False, force_default_mask=None,
              disable_motion_resample=False):
        if env_ids is None:
            env_ids = self._all_env_ids()
        n = len(env_ids)
        if n > 0:
            force_default_mask = torch.ones(n, dtype=torch.bool, device=self.device)
        return orig_reset(self, env_ids, sample_flat, force_default_mask,
                          disable_motion_resample)

    BaseEnv.reset = reset


if STAND_START:
    _install_stand_start()

log = logging.getLogger(__name__)
NEVER = 10**9
START_SPEED = float(os.environ.get("START_SPEED", 0.5))


class KeyboardSteeringControl(SteeringControl):
    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        add = self.state.add
        self.kb_theta = add("kb_theta", (), torch.float, 0.0)
        self.kb_face = add("kb_face", (), torch.float, 0.0)
        self.kb_speed = add("kb_speed", (), torch.float, START_SPEED)
        self.kb_stopped = add("kb_stopped", (), torch.bool, False)
        self.kb_random = add("kb_random", (), torch.bool, False)
        self._initialised = add("kb_initialised", (), torch.bool, False)
        self._status_every = 100
        self._steps = 0
        self._keys = {}
        if not inputs.headless:
            scope = inputs.ui.scope("ppo_steering")
            for key, label in (
                ("C", "Speed +0.1"), ("Z", "Speed -0.1"), ("X", "Stop / resume"),
                ("W", "Turn movement +15 deg"), ("S", "Turn movement -15 deg"),
                ("A", "Turn facing +15 deg"), ("D", "Turn facing -15 deg"),
                ("G", "Toggle random commands"),
            ):
                self._keys[key] = scope.register(key, key, label)

    # Commands for keyboard-driven envs come from the kb_* state.
    def _sample_commands(self, env_ids):
        rand = env_ids[self.kb_random[env_ids]]
        kb = env_ids[~self.kb_random[env_ids]]
        if len(rand) > 0:
            super()._sample_commands(rand)
        if len(kb) > 0:
            self._write_keyboard(kb)

    def reset_rows(self, env_ids, state):
        if len(env_ids) > 0:
            # First reset: start each robot heading where it already faces.
            fresh = env_ids[~self._initialised[env_ids]]
            if len(fresh) > 0:
                rot = state.rigid_body_rot[fresh, self.inputs.robot.anchor_body_index]
                fwd = torch.zeros(len(fresh), 3, device=rot.device)
                fwd[:, 0] = 1.0
                from protomotions.utils import rotations

                f = rotations.quat_rotate(rot, fwd, True)
                yaw = torch.atan2(f[:, 1], f[:, 0])
                self.kb_theta[fresh] = yaw
                self.kb_face[fresh] = yaw
                self._initialised[fresh] = True
        super().reset_rows(env_ids, state)

    def _write_keyboard(self, ids):
        th, fa = self.kb_theta[ids], self.kb_face[ids]
        speed = self.kb_speed[ids] * (~self.kb_stopped[ids]).float()
        self.tar_dir_theta[ids] = th
        self.tar_dir[ids] = torch.stack([th.cos(), th.sin()], -1)
        self.tar_face_dir[ids] = torch.stack([fa.cos(), fa.sin()], -1)
        self.tar_speed[ids] = speed
        self.heading_change_steps[ids] = NEVER

    def advance(self, state):
        out = super().advance(state)
        index = int(self.inputs.ui.active_env_id) if self._keys else 0
        ids = torch.tensor([index], device=self.inputs.device)
        changed = False
        for key, handle in self._keys.items():
            if not handle.consume():
                continue
            changed = True
            if key == "G":
                self.kb_random[index] = ~self.kb_random[index]
                log.info("Robot %d: %s commands", index,
                         "random" if self.kb_random[index] else "keyboard")
                if self.kb_random[index]:
                    super()._sample_commands(ids)
                    changed = False
                else:
                    self.kb_theta[index] = self.tar_dir_theta[index]
                    self.kb_face[index] = torch.atan2(
                        self.tar_face_dir[index, 1], self.tar_face_dir[index, 0])
                continue
            if self.kb_random[index]:
                continue
            step = math.radians(15)
            if key in ("C", "Z"):
                self.kb_speed[index] = (self.kb_speed[index] + (0.1 if key == "C" else -0.1)).clamp(0.0, 2.0)
            elif key == "X":
                self.kb_stopped[index] = ~self.kb_stopped[index]
            elif key in ("W", "S"):
                d = step if key == "W" else -step
                self.kb_theta[index] += d
                self.kb_face[index] += d
            elif key in ("A", "D"):
                self.kb_face[index] += step if key == "A" else -step
        if changed and not self.kb_random[index]:
            self._write_keyboard(ids)
        self._steps += 1
        if self._steps % self._status_every == 0:
            self._print_status(state, index)
        return out

    def _print_status(self, state, i):
        from protomotions.utils import rotations

        a = self.inputs.robot.anchor_body_index
        v = state.rigid_body_vel[i, a, :2]
        along = float((v * self.tar_dir[i]).sum())
        rot = state.rigid_body_rot[i:i + 1, a]
        fwd = torch.zeros(1, 3, device=rot.device)
        fwd[:, 0] = 1.0
        f = rotations.quat_rotate(rot, fwd, True)[0]
        yaw = math.degrees(math.atan2(float(f[1]), float(f[0])))
        face = math.degrees(math.atan2(float(self.tar_face_dir[i, 1]), float(self.tar_face_dir[i, 0])))
        err = (yaw - face + 180) % 360 - 180
        log.info(
            "robot %d [%s] cmd %.2f m/s @ %+.0f deg | actual along cmd %.2f m/s (|v| %.2f) | facing err %+.0f deg",
            i, "random" if self.kb_random[i] else "keys", float(self.tar_speed[i]),
            math.degrees(float(self.tar_dir_theta[i])), along, float(v.norm()), err,
        )


def apply_inference_overrides(configs, args) -> None:
    if args.full_eval:
        raise ValueError("Interactive steering cannot run full evaluation")
    env = configs.env
    (name, cfg), = [(n, c) for n, c in env.control_components.items()
                    if isinstance(c, SteeringControlConfig)]
    cfg._target_ = "examples.inference.steering_ppo_keyboard.KeyboardSteeringControl"
    logging.basicConfig(level=logging.INFO)
    # Reset poses no longer come from the clip, but the env still loads one.
    if not os.path.exists(configs.motion_lib.motion_file):
        log.info("motion file %s not found; loading %s (unused with STAND_START)",
                 configs.motion_lib.motion_file, FALLBACK_MOTION_FILE)
        configs.motion_lib.motion_file = FALLBACK_MOTION_FILE
        configs.motion_lib.motion_file_shard_indices = None
