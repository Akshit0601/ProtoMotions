# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPO fine-tune of a G1 MaskedMimic student's decoder for velocity steering.

No expert and no motion-tracking reward. The student's prior (transformer) is
frozen; its decoder (trunk MLP) is trained by PPO on reference-free locomotion
rewards, with the steering command appended to its input (zero-initialised).
Design and results: ``/home/byx/akshit_ws/fine_tune.md``.

Everything the student's inputs depend on (robot control, sensors and noise,
domain randomisation, action config, terrain) is copied from the student's
training bundle, so its observations stay in distribution. The motion file only
supplies reset poses.

Train::

    python protomotions/train_agent.py \\
        --experiment-path examples/experiments/masked_mimic/g1_steering_decoder_ppo.py \\
        --robot-name g1 --simulator newton \\
        --motion-file data/motion_for_trackers/g1_walk_mini.pt \\
        --student-checkpoint results/g1_mm_bones_steer/score_based.ckpt \\
        --num-envs 1024 --batch-size 8192 --headless \\
        --experiment-name g1_steer_decoder_ppo
"""

import argparse
import functools
from copy import deepcopy

import torch

from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.utils.experiment_configs import ExperimentConfigs

STUDENT_CHECKPOINT = "results/g1_mm_bones_steer/score_based.ckpt"
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
# Student observations kept as-is (sensor state + history; privileged state for the critic).
KEPT_OBS = (
    "max_coords_obs",
    "fk_max_coords_obs",
    "reduced_coords_obs",
    "last_action",
    "historical_proprioception",
)
LOCAL_GOAL_KEYS = (
    "masked_mimic_local_target_poses",
    "masked_mimic_local_target_masks",
    "masked_mimic_local_target_times",
    "masked_mimic_local_target_poses_masks",
)


def additional_experiment_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--student-checkpoint", default=STUDENT_CHECKPOINT)
    parser.add_argument("--max-speed", type=float, default=1.2)
    parser.add_argument(
        "--rand-facing", action="store_true",
        help="Phase 2: facing independent of movement (strafe / backwards).",
    )
    parser.add_argument("--policy-logstd", type=float, default=-2.3)
    parser.add_argument("--critic-warmup-epochs", type=int, default=100)
    parser.add_argument("--actor-lr", type=float, default=2e-6)
    parser.add_argument("--natural-coef-start", type=float, default=0.05)
    parser.add_argument("--natural-coef-end", type=float, default=0.005)
    parser.add_argument("--natural-decay-epochs", type=int, default=2000)
    parser.add_argument(
        "--vel-sigma", type=float, default=0.25,
        help="Width of the exp velocity kernel (smaller = stricter).",
    )
    parser.add_argument(
        "--progress-weight", type=float, default=0.0,
        help="Weight of the along-command progress reward (0 = off).",
    )


@functools.lru_cache(maxsize=None)
def _student_bundle(path: str) -> ExperimentConfigs:
    from protomotions.utils.experiment_configs import (
        load_experiment_configs_from_checkpoint,
    )

    return load_experiment_configs_from_checkpoint(path)


def _student(args) -> ExperimentConfigs:
    return _student_bundle(str(args.student_checkpoint))


def terrain_config(args: argparse.Namespace):
    return deepcopy(_student(args).terrain)


def scene_lib_config(args: argparse.Namespace):
    from protomotions.components.scene_lib import SceneLibConfig

    return SceneLibConfig(scene_file=args.scenes_file)


def motion_lib_config(args: argparse.Namespace):
    from protomotions.components.motion_lib import MotionLibConfig

    return MotionLibConfig(motion_file=args.motion_file)


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    """The student's robot and simulator settings (its inputs stay in distribution)."""
    student = _student(args)
    for field in ("dof_names", "body_names"):
        if getattr(robot_cfg.kinematic_info, field) != getattr(
            student.robot.kinematic_info, field
        ):
            raise ValueError(f"Robot {field} differ from the student's")
    robot_cfg.trackable_bodies_subset = list(student.robot.trackable_bodies_subset)
    robot_cfg.control = deepcopy(student.robot.control)
    robot_cfg.reset_noise = deepcopy(student.robot.reset_noise)
    robot_cfg.asset.self_collisions = student.robot.asset.self_collisions
    robot_cfg.update_fields(
        contact_bodies=deepcopy(student.robot.contact_bodies),
        contact_partners=deepcopy(student.robot.contact_partners),
    )
    for field in ("domain_randomization", "default_robot_friction", "pd_target_max_accel"):
        setattr(simulator_cfg, field, deepcopy(getattr(student.simulator, field)))
    if type(simulator_cfg.sim) is type(student.simulator.sim):
        simulator_cfg.sim = deepcopy(student.simulator.sim)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    from protomotions.envs.context_sources import sensed
    from protomotions.envs.control.steering_control import SteeringControlConfig
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.obs.masked_mimic_steering_inputs import (
        broadcast_constant,
        compute_steering_velocity_command,
        upright_local_goal,
    )
    from protomotions.envs.obs.steering import compute_steering_obs
    from protomotions.envs.rewards.locomotion import (
        compute_ang_vel_xy_penalty,
        compute_foot_slip_penalty,
        compute_lin_vel_z_penalty,
        compute_stand_still_penalty,
        compute_track_heading_rew,
        compute_track_lin_vel_xy_rew,
        compute_track_progress_rew,
        compute_upright_orientation_penalty,
    )
    from protomotions.envs.rewards.meta import RewardMeta
    from protomotions.envs.rewards.regularization import (
        compute_action_rate_l2,
        compute_pow_rew,
        compute_soft_pos_limit_rew,
    )
    from protomotions.envs.terminations.locomotion import torso_fall
    from protomotions.envs.terminations.rule import TerminationRule

    student = _student(args)
    env = deepcopy(student.env)

    # Observations: the student's sensor state + history, then the prior's goal
    # and velocity inputs rebuilt from the steering command.
    obs = {k: env.observation_components[k] for k in KEPT_OBS}
    bodies = robot_cfg.body_indices(*robot_cfg.trackable_bodies_subset)
    goal = upright_local_goal(
        num_bodies=len(robot_cfg.kinematic_info.body_names),
        conditionable_body_ids=bodies,
        anchor_body_index=robot_cfg.anchor_body_index,
        standing_height=float(robot_cfg.default_root_height),
    )
    for key, part in zip(LOCAL_GOAL_KEYS, ("poses", "masks", "times", "frame_masks")):
        obs[key] = MdpComponent.from_kernel(broadcast_constant, value=goal[part])
    obs["masked_mimic_velocity_command_mask"] = MdpComponent.from_kernel(
        broadcast_constant, value=torch.ones(1, 1)
    )
    obs.update(
        sensed(
            {
                "masked_mimic_velocity_command": MdpComponent.from_kernel(
                    compute_steering_velocity_command
                ),
                # Decoder command: local dir (2), speed, local facing (2).
                "steering_cmd": MdpComponent.from_kernel(compute_steering_obs),
            },
            "noisy",
        )
    )
    # Critic: privileged command in the true heading frame.
    obs["steering_obs"] = MdpComponent.from_kernel(compute_steering_obs)

    feet = torch.tensor(robot_cfg.body_indices(*FOOT_BODIES))
    limits = robot_cfg.kinematic_info
    soft = robot_cfg.control.soft_pos_limit if hasattr(robot_cfg.control, "soft_pos_limit") else 0.95
    rewards = {
        "track_lin_vel": MdpComponent.from_kernel(
            compute_track_lin_vel_xy_rew, meta=RewardMeta(weight=1.0), sigma=args.vel_sigma
        ),
        "track_heading": MdpComponent.from_kernel(
            compute_track_heading_rew, meta=RewardMeta(weight=0.5), sigma=0.25
        ),
        "orientation": MdpComponent.from_kernel(
            compute_upright_orientation_penalty, meta=RewardMeta(weight=-1.0)
        ),
        "lin_vel_z": MdpComponent.from_kernel(
            compute_lin_vel_z_penalty, meta=RewardMeta(weight=-1.0)
        ),
        "ang_vel_xy": MdpComponent.from_kernel(
            compute_ang_vel_xy_penalty, meta=RewardMeta(weight=-0.05)
        ),
        "foot_slip": MdpComponent.from_kernel(
            compute_foot_slip_penalty, meta=RewardMeta(weight=-0.1), foot_ids=feet
        ),
        "stand_still": MdpComponent.from_kernel(
            compute_stand_still_penalty, meta=RewardMeta(weight=-0.01)
        ),
        "action_rate": MdpComponent.from_kernel(
            compute_action_rate_l2, meta=RewardMeta(weight=-0.01)
        ),
        "power": MdpComponent.from_kernel(
            compute_pow_rew, meta=RewardMeta(weight=-1e-5, min_value=-0.5)
        ),
        "dof_limits": MdpComponent(
            compute_func=compute_soft_pos_limit_rew,
            dynamic_vars={"dof_pos": EnvContext.current.dof_pos},
            meta=RewardMeta(weight=-1.0, min_value=-5.0),
            static_params={
                "dof_limits_lower": limits.dof_limits_lower * soft,
                "dof_limits_upper": limits.dof_limits_upper * soft,
                "max_violation": 5.0,
            },
        ),
    }

    if args.progress_weight > 0:
        rewards["track_progress"] = MdpComponent.from_kernel(
            compute_track_progress_rew, meta=RewardMeta(weight=args.progress_weight)
        )

    env.control_components = {
        "steering": SteeringControlConfig(
            tar_speed_min=0.0,
            tar_speed_max=args.max_speed,
            heading_change_steps_min=100,
            heading_change_steps_max=300,
            random_heading_probability=0.2,
            standard_heading_change=0.8,
            standard_speed_change=0.3,
            stop_probability=0.1,
            enable_rand_facing=args.rand_facing,
        )
    }
    env.observation_components = obs
    env.reward_components = rewards
    env.termination_components = {
        "fall": TerminationRule(
            MdpComponent.from_kernel(torso_fall, min_height=0.45, max_tilt_deg=60.0)
        )
    }
    env.max_episode_length = 1000
    return env


def agent_config(robot_cfg: RobotConfig, env_cfg: EnvConfig, args: argparse.Namespace):
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
    from protomotions.agents.evaluators.config import EvaluatorConfig
    from protomotions.agents.fine_tuning.masked_mimic_decoder.config import (
        MaskedMimicDecoderPPOAgentConfig,
        MaskedMimicSteeringMuConfig,
    )
    from protomotions.agents.ppo.config import PPOActorConfig, PPOModelConfig
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.terminations.rule import TerminationRule
    from protomotions.envs.terminations.task import (
        steering_direction_alignment,
        steering_speed_error,
    )

    student = _student(args).agent.model
    command_keys = ["steering_cmd"]
    actor_keys = list(
        dict.fromkeys(
            list(student.prior.in_keys)
            + [k for k in student.trunk.in_keys if k != "vae_latent"]
            + command_keys
        )
    )
    missing = [k for k in actor_keys if k not in env_cfg.observation_components]
    if missing:
        raise ValueError(f"Env does not produce actor inputs {missing}")

    mu = MaskedMimicSteeringMuConfig(
        student_checkpoint=str(args.student_checkpoint),
        command_keys=command_keys,
        command_dim=5,
        natural_coef_start=args.natural_coef_start,
        natural_coef_end=args.natural_coef_end,
        natural_decay_epochs=args.natural_decay_epochs,
        policy_logstd=args.policy_logstd,
        in_keys=actor_keys,
        out_keys=["actor_trunk_out", "mm_latent"],
    )
    actor = PPOActorConfig(
        mu_key="actor_trunk_out",
        in_keys=actor_keys,
        out_keys=["action", "mean_action", "neglogp", "mm_latent"],
        mu_model=mu,
        num_out=robot_cfg.number_of_actions,
        actor_logstd=args.policy_logstd,
    )
    critic = MLPWithConcatConfig(
        in_keys=["max_coords_obs", "steering_obs"],
        out_keys=["value"],
        normalize_obs=True,
        norm_clamp_value=5,
        num_out=1,
        layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(3)],
    )
    checks = {
        "steering_speed_error": MdpComponent.from_kernel(steering_speed_error),
        "steering_direction_alignment": MdpComponent.from_kernel(
            steering_direction_alignment
        ),
    }
    return MaskedMimicDecoderPPOAgentConfig(
        model=PPOModelConfig(
            actor=actor,
            critic=critic,
            actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=args.actor_lr),
            critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4),
        ),
        critic_warmup_epochs=args.critic_warmup_epochs,
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        num_steps=32,
        num_mini_epochs=2,
        e_clip=0.2,
        tau=0.95,
        normalize_rewards=True,
        clip_critic_loss=True,
        gradient_clip_val=25.0,
        bounds_loss_coef=0.0,
        save_last_checkpoint_every=10,
        evaluator=EvaluatorConfig(
            eval_metrics_every=200,
            metric_components=checks,
            failure_components={
                "steering_speed_error": TerminationRule(checks["steering_speed_error"], 0.5),
                "steering_direction_alignment": TerminationRule(
                    checks["steering_direction_alignment"], 0.7, fail_above=False
                ),
            },
            score_key="eval/success_rate",
            max_eval_steps=300,
        ),
    )


def apply_inference_overrides(configs: ExperimentConfigs, args: argparse.Namespace) -> None:
    """Inference keeps the steering control and the fall termination."""
