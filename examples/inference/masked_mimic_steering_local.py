"""Keyboard velocity steering for a local-goals-only MaskedMimic student
(e.g. examples/experiments/masked_mimic/transformer_steering.py: no world stream,
anchor_pose_submasking=False, velocity command).

The stock ``configure_masked_mimic_task`` refuses such checkpoints (it requires
anchor sub-masking); the task controller packs every modality anyway, so this
skips only that guard. World-stream goals (facing, torso height) are unobserved
by this model. With LOCAL_UPRIGHT=1 (default) the steering task's anchor-only
goals are mirrored into the local stream, so the prompt has one visible local
goal (torso upright at standing height), as in training. LOCAL_UPRIGHT=0 sends
the velocity command alone.

Run (visible window):
  python protomotions/inference_agent.py \
      --checkpoint results/g1_mm_bones_steer/score_based.ckpt --simulator newton \
      --motion-file data/motion_for_trackers/g1_bones_seed_mini.pt --num-envs 1 \
      --inference-config examples/inference/masked_mimic_steering_local.py

Keys: C/Z speed +/-0.1 m/s, W/S rotate movement heading +/-10 deg,
A/D rotate facing +/-10 deg (facing is not observed by this model),
X cycle mode, R reset, Q quit.
"""

import os

from protomotions.envs.control.masked_mimic_control import MaskedMimicControlConfig
from protomotions.envs.control.masked_mimic_prompt import GoalCanvas
from protomotions.envs.control.masked_mimic_tasks import controller as C
from protomotions.utils.experiment_configs import ExperimentConfigs

if os.environ.get("LOCK_CAMERA", "1") == "1":
    from examples.inference.locked_camera import install as _lock_camera

    _lock_camera()  # chase camera; O switches robot (examples/inference/locked_camera.py)

if os.environ.get("LOCAL_UPRIGHT", "1") == "1":
    _orig_pack = C.MaskedMimicTaskControl._pack_prompt

    def _pack_with_local(self, env_ids=None):
        p = _orig_pack(self, env_ids)
        p.local_target_poses_masks = p.target_poses_masks.clone()
        p.local_target_bodies_masks = p.target_bodies_masks.clone()
        p.local_target_times = p.target_times.clone()
        p.local_time_offsets = p.time_offsets.clone()
        return p

    C.MaskedMimicTaskControl._pack_prompt = _pack_with_local


def apply_inference_overrides(configs: ExperimentConfigs, args) -> None:
    if args.full_eval:
        raise ValueError("Interactive steering cannot run motion-tracking full evaluation")
    env = configs.env
    (name, previous), = [
        (n, c) for n, c in env.control_components.items()
        if isinstance(c, MaskedMimicControlConfig)
    ]
    canvas = GoalCanvas.derive(previous, configs.robot)
    canvas.validate(C.bound_paths(env.observation_components), False)
    env.control_components[name] = C.MaskedMimicTaskControlConfig(
        task="steering",
        future_steps=canvas.future_steps,
        reference_height_smoothing_seconds=0.0,
        canvas=canvas,
        getup=None,
        command_source="keyboard",
    )
    env.termination_components = {}
