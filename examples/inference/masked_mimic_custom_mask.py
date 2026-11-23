"""Masked motion tracking with user-controlled masks (MaskedMimic inference).

Replaces the training mask sampler with a mask you choose: which conditionable
bodies are visible (position / rotation / both / off), how many keyframes, how
far apart, whether the velocity command is shown, and which goal stream(s) carry
the targets. The mask is the same for every robot and every episode, and every
key press re-applies it to all robots immediately.

Run (visible window; ``--headless`` disables the keys but the spec still applies):

  python protomotions/inference_agent.py \
      --checkpoint results/g1_mm_bones_steer/score_based.ckpt --simulator newton \
      --motion-file data/motion_for_trackers/g1_bones_seed_mini.pt --num-envs 4 \
      --inference-config examples/inference/masked_mimic_custom_mask.py

  # start from a JSON spec instead of the defaults below
  MASK_SPEC=/path/to/spec.json python protomotions/inference_agent.py ...

  # works with --full-eval too: score a fixed mask over the whole motion set
  MASK_SPEC=hands_only.json python protomotions/inference_agent.py ... --headless --full-eval

Spec (JSON, every key optional; missing keys keep the defaults in DEFAULT_SPEC):

  {
    "mode": "custom",            # "custom" or "random" (the training sampler)
    "bodies": {                  # per conditionable body: off | pos | rot | both
      "torso_link": "both", "left_wrist_yaw_link": "pos", ...
    },
    "frames": 5,                 # first N of the keyframe slots visible, or a list
                                 # of slot indices, e.g. [4] = one far keyframe
    "gap_seconds": 0.4,          # slot spacing; slot i is at (i+1)*gap s (trained up to 2.0 s)
    "velocity": true,            # show the velocity command (if the model has one)
    "streams": "auto",           # auto | local | global | both
    "anchor_translation": "xyz", # xyz | xy | z   (only if anchor_pose_submasking)
    "anchor_rotation": "full"    # full | heading (only if anchor_pose_submasking)
  }

"auto" streams = the stream(s) the trained config enables (a local-goals-only
student gets the local stream; a stock student gets the global one). The global
stream holds world-frame goals; the local stream holds each target pose relative
to its own anchor (no world position).

Keys (the window must have focus):
  1-5  cycle body i: off -> pos -> rot -> both   (order printed at start)
  F/G  fewer / more visible keyframes
  T/Y  keyframe gap -/+ 0.1 s
  V    toggle velocity command
  B    cycle goal stream: auto -> local -> global -> both
  K    cycle anchor translation submode (xyz -> xy -> z)
  H    toggle anchor rotation submode (full <-> heading)
  N    toggle custom mask <-> training sampler (random per episode)
  P    print the current spec (as JSON you can save for MASK_SPEC)
  plus the simulator keys (R reset, M markers, O switch robot, L record, Q quit)

Camera: locked chase camera, O is the only camera control (LOCK_CAMERA=0 for
the free camera; see examples/inference/locked_camera.py).

Markers: spheres at the reference positions of the bodies whose POSITION is
visible in the first visible keyframe (blue > 1 s away, yellow < 1 s, red
< 0.1 s). Rotation-only goals have no marker.
"""

import json
import logging
import os
from copy import deepcopy

import torch

from protomotions.envs.control.masked_mimic_control import (
    MaskedMimicControl,
    MaskedMimicControlConfig,
)
from protomotions.utils.experiment_configs import ExperimentConfigs

log = logging.getLogger("masked_mimic_custom_mask")

if os.environ.get("LOCK_CAMERA", "1") == "1":
    from examples.inference.locked_camera import install as _lock_camera

    _lock_camera()  # chase camera; O switches robot (examples/inference/locked_camera.py)

STATES = ("off", "pos", "rot", "both")
STREAMS = ("auto", "local", "global", "both")
ANCHOR_TRANSLATION = {"xyz": (True, True), "xy": (True, False), "z": (False, True)}
ANCHOR_ROTATION = {"full": (True, False), "heading": (False, True)}

DEFAULT_SPEC = {
    "mode": "custom",
    "bodies": {},  # empty = every conditionable body "both"
    "frames": 5,
    "gap_seconds": 0.4,
    "velocity": True,
    "streams": "auto",
    "anchor_translation": "xyz",
    "anchor_rotation": "full",
}


def load_spec():
    spec = deepcopy(DEFAULT_SPEC)
    path = os.environ.get("MASK_SPEC")
    if path:
        with open(path) as f:
            user = json.load(f)
        unknown = set(user) - set(DEFAULT_SPEC)
        if unknown:
            raise ValueError(f"MASK_SPEC: unknown keys {sorted(unknown)}")
        spec.update(user)
    return spec


class CustomMaskControl(MaskedMimicControl):
    """MaskedMimicControl whose per-episode plan comes from a user spec."""

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        self.body_names = list(inputs.robot.trackable_bodies_subset)
        self.spec = load_spec()
        self._validate_spec()
        self._keys = {}
        self._bindings = None
        if not inputs.headless and getattr(inputs, "ui", None) is not None:
            self._bindings = inputs.ui.scope("custom_mask")
            keys = [(str(i + 1), f"Cycle {n}: off/pos/rot/both")
                    for i, n in enumerate(self.body_names[:9])]
            keys += [
                ("F", "Fewer visible keyframes"), ("G", "More visible keyframes"),
                ("T", "Keyframe gap -0.1 s"), ("Y", "Keyframe gap +0.1 s"),
                ("V", "Toggle velocity command"), ("B", "Cycle goal stream"),
                ("K", "Cycle anchor translation submode"),
                ("H", "Toggle anchor rotation submode"),
                ("N", "Toggle custom mask / training sampler"),
                ("P", "Print mask spec"),
            ]
            for key, label in keys:
                self._keys[key] = self._bindings.register(key, f"k_{key}", label)
        log.info("Conditionable bodies (keys 1-%d): %s", len(self.body_names),
                 ", ".join(f"{i + 1}={n}" for i, n in enumerate(self.body_names)))
        log.info("Model: local stream=%s, global stream=%s, velocity=%s, "
                 "anchor submasking=%s", self.local_stream is not None,
                 self.config.sparse_target_condition_probability > 0,
                 self.velocity_command_mask is not None,
                 self.anchor_translation_mask is not None)
        self._report()

    # ---- spec helpers ----------------------------------------------------
    def _validate_spec(self):
        s = self.spec
        for name, state in s["bodies"].items():
            if name not in self.body_names:
                raise ValueError(f"Unknown body {name!r}; choose from {self.body_names}")
            if state not in STATES:
                raise ValueError(f"Body state {state!r} not in {STATES}")
        for name in self.body_names:
            s["bodies"].setdefault(name, "both")
        n = self.config.num_masked_future_steps
        frames = s["frames"]
        if isinstance(frames, int):
            s["frames"] = max(0, min(n, frames))
        elif not all(isinstance(i, int) and 0 <= i < n for i in frames):
            raise ValueError(f"frames list must hold slot indices in [0, {n})")
        s["gap_seconds"] = max(self.inputs.dt, float(s["gap_seconds"]))
        if s["streams"] not in STREAMS or s["mode"] not in ("custom", "random"):
            raise ValueError("streams must be auto|local|global|both, mode custom|random")
        if s["anchor_translation"] not in ANCHOR_TRANSLATION:
            raise ValueError("anchor_translation must be xyz|xy|z")
        if s["anchor_rotation"] not in ANCHOR_ROTATION:
            raise ValueError("anchor_rotation must be full|heading")

    @property
    def custom(self):
        return self.spec["mode"] == "custom"

    def _visible_slots(self):
        n = self.config.num_masked_future_steps
        frames = self.spec["frames"]
        slots = range(frames) if isinstance(frames, int) else frames
        visible = torch.zeros(n, dtype=torch.bool, device=self.inputs.device)
        visible[list(slots)] = True
        return visible

    def _stream_enabled(self, stream):
        choice = self.spec["streams"]
        if choice == "auto":
            return stream.probability > 0
        if stream is self.local_stream:
            return choice in ("local", "both")
        return choice in ("global", "both")

    def _report(self):
        s = self.spec
        if not self.custom:
            log.info("[mask] mode=random (training sampler, resampled each episode)")
            return
        bodies = " ".join(f"{i + 1}:{n.replace('_link', '')}={s['bodies'][n]}"
                          for i, n in enumerate(self.body_names))
        streams = [name for name, st in (("global", self.global_stream),
                                         ("local", self.local_stream))
                   if st is not None and self._stream_enabled(st)]
        slots = self._visible_slots().nonzero().flatten().tolist()
        times = [round((i + 1) * s["gap_seconds"], 2) for i in slots]
        extra = ""
        if self.anchor_translation_mask is not None:
            extra = f" anchor={s['anchor_translation']}/{s['anchor_rotation']}"
        vel = s["velocity"] if self.velocity_command_mask is not None else "n/a"
        log.info("[mask] %s | slots %s (t+%s s) | gap %.1f s | velocity=%s | "
                 "streams=%s%s", bodies, slots, times, s["gap_seconds"], vel,
                 streams or "NONE (model sees no goals)", extra)

    # ---- plan ------------------------------------------------------------
    def _custom_plan(self, num_envs):
        n = self.config.num_masked_future_steps
        device = self.inputs.device
        offsets = (self.spec["gap_seconds"] * self._future_step_indices.float()
                   ).expand(num_envs, n).clone()
        body = torch.tensor(
            [[self.spec["bodies"][b] in ("pos", "both"),
              self.spec["bodies"][b] in ("rot", "both")] for b in self.body_names],
            dtype=torch.bool, device=device)
        masks = body[None, None] & self._visible_slots()[None, :, None, None]
        return offsets, masks.expand(num_envs, -1, -1, -1).clone()

    def _reset_stream(self, stream, env_ids):
        if not self.custom:
            return super()._reset_stream(stream, env_ids)
        offsets, masks = self._custom_plan(len(env_ids))
        if not self._stream_enabled(stream):
            masks.zero_()
        stream.write_plan(env_ids, offsets, masks)
        self._rebase_stream_times(stream, env_ids)
        # Profile 1 (intermediate) keeps the stock anchor-submask path happy.
        return masks, torch.ones(len(env_ids), dtype=torch.long, device=self.inputs.device)

    def _sample_anchor_masks(self, body_masks, profiles):
        if not self.custom:
            return super()._sample_anchor_masks(body_masks, profiles)
        device = body_masks.device
        t = torch.tensor(ANCHOR_TRANSLATION[self.spec["anchor_translation"]], device=device)
        r = torch.tensor(ANCHOR_ROTATION[self.spec["anchor_rotation"]], device=device)
        active = body_masks[:, :, self._conditionable_anchor_index]
        return t & active[..., 0:1], r & active[..., 1:2]

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        if self.custom and len(env_ids) and self.velocity_command_mask is not None:
            self.velocity_command_mask[env_ids] = bool(self.spec["velocity"])

    def resample(self, env_ids, state):
        """Re-plan ``env_ids`` mid-episode, keeping their motion and time."""
        ids = env_ids
        body_masks, profiles = self._reset_stream(self.global_stream, ids)
        if self.anchor_translation_mask is not None:
            t, r = self._sample_anchor_masks(body_masks, profiles)
            self.anchor_translation_mask[ids] = t
            self.anchor_rotation_mask[ids] = r
        if self.local_stream is not None:
            self._reset_stream(self.local_stream, ids)
        if self.velocity_command_mask is not None:
            if self.custom:
                self.velocity_command_mask[ids] = bool(self.spec["velocity"])
            else:
                p = self.config.velocity_command.probability
                self.velocity_command_mask[ids] = torch.rand(
                    len(ids), 1, device=self.inputs.device) < p
        self._report()

    # ---- keyboard --------------------------------------------------------
    def _on_key(self, key):
        s = self.spec
        if key == "P":
            print("[mask spec] " + json.dumps(s))
            return False
        if key == "N":
            s["mode"] = "random" if self.custom else "custom"
            return True
        if not self.custom:
            log.info("[mask] press N to return to the custom mask first")
            return False
        n = self.config.num_masked_future_steps
        if key.isdigit():
            i = int(key) - 1
            if i < len(self.body_names):
                name = self.body_names[i]
                s["bodies"][name] = STATES[(STATES.index(s["bodies"][name]) + 1) % 4]
        elif key in "FG":
            count = int(self._visible_slots().sum())
            s["frames"] = max(0, min(n, count + (1 if key == "G" else -1)))
        elif key in "TY":
            s["gap_seconds"] = round(max(0.1, min(
                3.0, s["gap_seconds"] + (0.1 if key == "Y" else -0.1))), 2)
        elif key == "V":
            s["velocity"] = not s["velocity"]
        elif key == "B":
            s["streams"] = STREAMS[(STREAMS.index(s["streams"]) + 1) % len(STREAMS)]
        elif key == "K":
            order = list(ANCHOR_TRANSLATION)
            s["anchor_translation"] = order[(order.index(s["anchor_translation"]) + 1) % 3]
        elif key == "H":
            s["anchor_rotation"] = "heading" if s["anchor_rotation"] == "full" else "full"
        return True

    def advance(self, state):
        logging_out = super().advance(state)
        changed = False
        for key, handle in self._keys.items():
            if handle.consume():
                changed |= self._on_key(key)
        if changed:
            self.resample(torch.arange(self.inputs.num_envs, device=self.inputs.device), state)
        return logging_out

    def close(self):
        if self._bindings is not None:
            self._bindings.unregister_all()
        parent = getattr(super(), "close", None)
        if parent is not None:
            parent()

    # ---- markers: show whichever stream carries goals --------------------
    def get_markers_state(self, state):
        if (self.local_stream is not None and self._stream_enabled(self.local_stream)
                and not (self.custom and self._stream_enabled(self.global_stream))):
            original = self.global_stream
            self.global_stream = self.local_stream
            try:
                return super().get_markers_state(state)
            finally:
                self.global_stream = original
        return super().get_markers_state(state)


def apply_inference_overrides(configs: ExperimentConfigs, args) -> None:
    """Runs after the recipe's own hook: swap the sampler for CustomMaskControl."""
    controls = [c for c in configs.env.control_components.values()
                if isinstance(c, MaskedMimicControlConfig)]
    if len(controls) != 1:
        raise ValueError("Expected exactly one MaskedMimicControlConfig")
    controls[0]._target_ = "examples.inference.masked_mimic_custom_mask.CustomMaskControl"
