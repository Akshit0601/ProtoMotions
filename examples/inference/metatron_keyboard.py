"""Keyboard teleop for Metatron v1, MaskedMimic-style: starts in steering mode.

Same stock task controller as ``examples/inference/metatron.py`` (idle /
location / steering / reaching, cycled with X), but the robot starts in
steering at 0 m/s so W/S/A/D and C/Z act immediately.

Run (visible window):
  python protomotions/inference_agent.py --simulator mujoco --num-envs 1 \
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \
      --inference-config examples/inference/metatron_keyboard.py

With ``--simulator newton`` the locked chase camera from
``examples/inference/locked_camera.py`` is installed (LOCK_CAMERA=0 disables it).

Keys (steering mode):
  C / Z   speed +/- 0.1 m/s (max 5.0)
  W / S   turn movement heading +/- 10 deg
  A / D   turn facing only +/- 10 deg (strafe / walk backwards)
  X       next mode (cycle: idle -> location -> steering -> reaching -> idle)
Location mode: W/S/A/D move the target 0.2 m in world X/Y; C/Z arrival speed.
Reaching mode: W/S/A/D/U/I move the right-hand target 0.2 m (U/I = up/down 0.1 m).
Falls trigger the built-in get-up recovery; goals resume once upright.

Env vars: STAND_START (1 = reset standing, default; 0 = motion-clip pose),
START_MODE (steering|idle|location|reaching, default steering),
START_HEADING_DEG (world heading of the initial steering command, default 0),
START_SPEED (initial steering speed in m/s, default 0; e.g. 3.0 to start running).
"""

import math
import os
import sys

from examples.inference.metatron import apply_inference_overrides as _metatron_overrides
from examples.inference.stand_start import install as _stand_start

_stand_start()  # reset into the default standing pose (STAND_START=0: clip pose)

if "newton" in sys.argv and os.environ.get("LOCK_CAMERA", "1") == "1":
    from examples.inference.locked_camera import install as _lock_camera

    _lock_camera()


def apply_inference_overrides(configs, args) -> None:
    _metatron_overrides(configs, args)
    task = configs.env.control_components["masked_mimic"]
    task.task = os.environ.get("START_MODE", "steering")
    task.speed = float(os.environ.get("START_SPEED", "0"))
    task.heading = math.radians(float(os.environ.get("START_HEADING_DEG", "0")))
