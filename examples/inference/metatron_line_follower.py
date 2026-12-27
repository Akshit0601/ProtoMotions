"""Line-following waypoint controller for Metatron, on the random-waypoint benchmark.

Same trials, termination and CSV outputs as metatron_random_waypoints.py
(trial speed ~ U(0.5, 3) m/s, 10 waypoints r ~ U(2, 3) m apart), but the
goals are built to keep the robot on the straight line between waypoints
and to move smoothly:

  STEER="pursuit"   the velocity token points at a carrot on the current
                    segment, LOOKAHEAD ahead of the torso's projection onto
                    it (clamped at the waypoint), instead of straight at the
                    waypoint. Off the line, it steers back onto it.
  DENSE_S           world slots are points along the path every DENSE_S *
                    speed metres (plus the waypoints themselves), so the
                    model's 5 timed torso goals trace the line, not just
                    the corners.
  SMOOTH_S          low-pass time constant of the commanded direction.
  SPEED_PROFILE     slow for turns, speed back up once facing the new
                    segment (metatron_random_waypoints.py CORNER_SPEEDS);
                    never faster than the trial speed.

A waypoint still counts as reached only within ARRIVE_RADIUS, as in the
benchmark. Every knob has an LF_* environment override (see _env below) so
scripts/line_follower_sweep.sh can compare variants on the same trials.

  RW_OUT=output/line_follower/best python protomotions/inference_agent.py \\
      --simulator newton --num-envs 250 --headless \\
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \\
      --inference-config examples/inference/metatron_line_follower.py
  python scripts/line_follow_metrics.py output/line_follower/best
"""

import logging
import math
import os
from dataclasses import dataclass

import torch

from examples.inference import metatron_random_waypoints as rw
from examples.inference import metatron_waypoints as waypoints
from examples.inference.metatron_path_prompter import LinePromptMixin
from examples.inference.metatron_random_waypoints import (
    RandomWaypointControl,
    RandomWaypointControlConfig,
)

# ------------------------------------------------------------ follower
STEER = "pursuit"  # waypoint | pursuit
LOOKAHEAD_S = 0.4  # s: carrot distance = max(LOOKAHEAD_MIN_M, LOOKAHEAD_S * speed)
LOOKAHEAD_MIN_M = 0.5  # m
DENSE_S = 0.2  # s between dense world slots (0 = slots at the waypoints only)
SMOOTH_S = 0.0  # s: commanded-direction low-pass (0 = off)
SPEED_PROFILE = True
WORLD_HEADING = True  # world slots also ask to face along the segment
OUTPUT_DIR = "output/line_follower"


def _env(name, default, parse=float):
    text = os.environ.get(f"LF_{name}")
    return default if text in (None, "") else parse(text)


STEER = _env("STEER", STEER, str)
LOOKAHEAD_S = _env("LOOKAHEAD_S", LOOKAHEAD_S)
LOOKAHEAD_MIN_M = _env("LOOKAHEAD_MIN_M", LOOKAHEAD_MIN_M)
DENSE_S = _env("DENSE_S", DENSE_S)
SMOOTH_S = _env("SMOOTH_S", SMOOTH_S)
WORLD_HEADING = _env("WORLD_HEADING", WORLD_HEADING, lambda v: v == "1")
if STEER not in ("waypoint", "pursuit"):
    raise ValueError("LF_STEER must be waypoint or pursuit")
# The benchmark module owns the speed profile and the output folder.
if not os.environ.get("RW_SPEED_PROFILE"):
    rw.SPEED_PROFILE = SPEED_PROFILE
rw.OUTPUT_DIR = OUTPUT_DIR
# -----------------------------------------------------------------------

log = logging.getLogger("metatron_line_follower")


@dataclass
class LineFollowerControlConfig(RandomWaypointControlConfig):
    _target_: str = "examples.inference.metatron_line_follower.LineFollowerControl"


class LineFollowerControl(LinePromptMixin, RandomWaypointControl):
    """The benchmark's trials, prompted along the line (LinePromptMixin)."""

    steer = STEER
    lookahead_s = LOOKAHEAD_S
    lookahead_min_m = LOOKAHEAD_MIN_M
    dense_s = DENSE_S
    smooth_s = SMOOTH_S

    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        # Cumulative path length at each path point [E, N+1], set in _set_path.
        self.lf_arc = self.state.add("lf_arc", (self.num_points,), torch.float, 0.0)
        self.lf_dir = self.state.add("lf_dir", (2,), torch.float, 0.0)
        log.warning(
            "[line] steer %s (lookahead %.2f s, min %.2f m), dense %.2f s, smooth %.2f s, "
            "speed profile %s, world heading %s", STEER, LOOKAHEAD_S, LOOKAHEAD_MIN_M,
            DENSE_S, SMOOTH_S, rw.SPEED_PROFILE, WORLD_HEADING,
        )

    def _set_path(self, env_ids):
        super()._set_path(env_ids)
        self._set_arc(env_ids)
        forward = self.rw_frame[env_ids, 2:]
        self.lf_dir[env_ids] = forward


def apply_inference_overrides(configs, args) -> None:
    """metatron_random_waypoints.apply_inference_overrides with this config class."""
    waypoints.apply_inference_overrides(configs, args, config_cls=LineFollowerControlConfig)
    parts = configs.env.control_components["masked_mimic"].parts
    if parts.scene.enabled:
        raise ValueError("line follower: scene boxes are not supported (scene.enabled)")
    offset = int(os.environ.get("RW_TRIAL_OFFSET", 0))
    parts.path.waypoints = rw.sample_trial(offset)[1]  # placeholder, replaced per env
    parts.path.frame = "robot"
    parts.path.speed = rw.SPEED_RANGE[1]
    if parts.velocity.enabled:
        parts.velocity.speed = None  # follow each env's path speed
    parts.trace.output = None
    parts.world.torso_heading = WORLD_HEADING and not parts.world.torso_full_rotation
    parts.validate()
