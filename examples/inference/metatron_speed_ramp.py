"""Metatron v1 speed ramp: walk -> run in steering mode, recorded to video.

The robot stands for WARMUP_S seconds, then steers straight ahead (along the way
it is facing when the ramp starts) at RAMP_START m/s, raising the commanded
speed by RAMP_STEP every STEP_S seconds up to RAMP_MAX, holds the top speed for
HOLD_S seconds, then stops recording and exits. The video and a .motion file of
the robot are written to output/renderings/<experiment>-<timestamp>.mp4/.motion.

Headless (e.g. Newton on the GPU): the robot state is logged every control step to
output/renderings/metatron_speed_ramp-<timestamp>.npz and the run exits at the
end; render it offscreen with scripts/render_state_log_mujoco.py <file.npz>.

Run with a window (the viewer itself is recorded):
  python protomotions/inference_agent.py --simulator mujoco --num-envs 1 \
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \
      --inference-config examples/inference/metatron_speed_ramp.py

Env vars (defaults): RAMP_START=0.5, RAMP_STEP=0.25, STEP_S=2.0, RAMP_MAX=4.0,
WARMUP_S=1.5, HOLD_S=3.0, RECORD=1 (0 = just run the ramp, no video),
STAND_START=1 (0 = start from the motion-clip pose).
Status lines (commanded vs actual speed) print every second.
Falls trigger the built-in get-up recovery; the ramp keeps counting meanwhile.
"""

import logging
import math
import os

import torch

from examples.inference.metatron import apply_inference_overrides as _metatron_overrides
from examples.inference.stand_start import install as _stand_start

_stand_start()  # reset into the default standing pose (STAND_START=0: clip pose)
from protomotions.envs.control.masked_mimic_tasks import controller as C
from protomotions.simulator.base_simulator.simulator import Simulator

log = logging.getLogger("metatron_speed_ramp")


def _env(name, default):
    return float(os.environ.get(name, default))


START, STEP, STEP_S = _env("RAMP_START", 0.5), _env("RAMP_STEP", 0.25), _env("STEP_S", 2.0)
TOP, WARMUP_S, HOLD_S = _env("RAMP_MAX", 4.0), _env("WARMUP_S", 1.5), _env("HOLD_S", 3.0)
RECORD = os.environ.get("RECORD", "1") == "1"
NUM_LEVELS = int(math.floor((TOP - START) / STEP + 1e-6)) + 1
END_S = WARMUP_S + NUM_LEVELS * STEP_S + HOLD_S

_state = {"ctrl": None, "step": 0, "speed": None, "heading": None, "done": False}


def _commanded_speed(t):
    if t < WARMUP_S:
        return 0.0
    level = min(int((t - WARMUP_S) // STEP_S), NUM_LEVELS - 1)
    return min(START + level * STEP, TOP)


_orig_init = C.MaskedMimicTaskControl.__init__
_orig_advance = C.MaskedMimicTaskControl.advance


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    _state["ctrl"] = self


def _advance(self, state):
    out = _orig_advance(self, state)
    t = _state["step"] * float(self.inputs.dt)
    _state["step"] += 1
    speed = _commanded_speed(t)
    if speed != _state["speed"]:
        ids = torch.arange(self.inputs.num_envs, device=self.inputs.device)
        if _state["heading"] is None and speed > 0:
            # Run along the facing the robot has been holding during warm-up.
            _state["heading"] = self.facing[ids].clone()
        heading = _state["heading"] if _state["heading"] is not None else self.heading[ids]
        self.set_steering(ids, speed, heading)
        _state["speed"] = speed
        log.warning("t=%.1fs  commanded speed -> %.2f m/s", t, speed)
    return out


_orig_render = Simulator.render
_log = {"root_pos": [], "root_rot_xyzw": [], "dof_pos": [], "body_pos": [], "cmd_speed": []}


def _save_headless_log(self, dt):
    import numpy as np
    from datetime import datetime

    os.makedirs("output/renderings", exist_ok=True)
    path = os.environ.get(
        "RAMP_LOG",
        f"output/renderings/metatron_speed_ramp-{datetime.now():%Y-%m-%d-%H-%M-%S}.npz",
    )
    np.savez(path, fps=round(1 / dt), **{k: np.stack(v) for k, v in _log.items()})
    log.warning("Ramp finished (%.1fs); state log written to %s", END_S, path)
    log.warning("Render it: python scripts/render_state_log_mujoco.py %s", path)


def _render(self):
    ctrl = _state["ctrl"]
    if RECORD and ctrl is not None and self.headless and _state["step"] > 0:
        # No viewer to capture: log env 0 every control step for offline rendering.
        st = self.get_robot_state()
        _log["root_pos"].append(st.rigid_body_pos[0, 0].cpu().numpy())
        _log["root_rot_xyzw"].append(st.rigid_body_rot[0, 0].cpu().numpy())
        _log["dof_pos"].append(st.dof_pos[0].cpu().numpy())
        _log["body_pos"].append(st.rigid_body_pos[0].cpu().numpy())
        _log["cmd_speed"].append(_state["speed"] or 0.0)
        if _state["step"] * float(ctrl.inputs.dt) >= END_S:
            _save_headless_log(self, float(ctrl.inputs.dt))
            os._exit(0)
    if RECORD and ctrl is not None and not self.headless:
        t = _state["step"] * float(ctrl.inputs.dt)
        if not self._user_is_recording and not _state["done"] and _state["step"] > 0:
            self._camera_target["env"] = 0
            self._toggle_video_record()
        elif self._user_is_recording and t >= END_S:
            self._toggle_video_record()
            _state["done"] = True
    _orig_render(self)
    if _state["done"] and not self._user_is_recording:
        log.warning("Ramp finished (%.1fs); video written, exiting.", END_S)
        os._exit(0)


C.MaskedMimicTaskControl.__init__ = _init
C.MaskedMimicTaskControl.advance = _advance
Simulator.render = _render


def apply_inference_overrides(configs, args) -> None:
    _metatron_overrides(configs, args)
    task = configs.env.control_components["masked_mimic"]
    task.task = "steering"
    task.speed = 0.0
    task.status_print_interval_seconds = 1.0
