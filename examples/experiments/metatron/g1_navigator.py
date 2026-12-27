# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distil planner + controller + Metatron into one navigation policy for G1.

Every step, a frozen Metatron following a planned, obstacle-free path
(``metatron_navigator_control.NavigatorTeacherControl``) labels the action. The student, a
copy of Metatron, sees only the raw goal (1-5 waypoints with deadlines, or a
steering velocity) and the nearest 8 obstacle boxes, and learns that action. It
drives most episodes itself, so it is labelled where its own mistakes lead.

``--checkpoint`` (the warm start) and ``--expert-model-path`` (the labels) are
both the released Metatron. See the runbook in this folder's README.
"""

import argparse
import functools
from copy import deepcopy
from dataclasses import fields

from protomotions.utils.experiment_configs import (
    ExperimentConfigs,
    load_experiment_configs_from_checkpoint,
)

METATRON = "data/pretrained_models/metatron/G1/inference_last.ckpt"


def additional_experiment_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--expert-model-path", default=METATRON)
    parser.add_argument("--layout-seed", type=int, default=0)
    parser.add_argument("--max-boxes", type=int, default=8, help="Per env, 0 to 8.")
    parser.add_argument(
        "--velocity-share", type=float, default=0.5,
        help="Share of episodes steered by velocity; the rest get waypoints.",
    )
    parser.add_argument("--teacher-share", type=float, default=0.1,
                        help="Share of episodes the teacher drives.")
    parser.add_argument("--learning-rate", type=float, default=2e-5)


@functools.lru_cache(maxsize=None)
def _bundle(path: str) -> ExperimentConfigs:
    return load_experiment_configs_from_checkpoint(path)


def _metatron(args) -> ExperimentConfigs:
    if not args.expert_model_path:
        raise ValueError("g1_navigator needs --expert-model-path: Metatron's checkpoint")
    return _bundle(str(args.expert_model_path))


def _layout(args):
    from protomotions.envs.control.navigation.layouts import LayoutConfig

    return LayoutConfig(seed=args.layout_seed, boxes=(0, args.max_boxes))


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    """Metatron's robot settings: its labels are only right for them."""
    source = _metatron(args)
    for name in ("dof_names", "body_names"):
        if getattr(robot_cfg.kinematic_info, name) != getattr(
            source.robot.kinematic_info, name
        ):
            raise ValueError(f"Robot {name} differ from Metatron's")
    robot_cfg.trackable_bodies_subset = list(source.robot.trackable_bodies_subset)
    robot_cfg.control = deepcopy(source.robot.control)
    robot_cfg.reset_noise = deepcopy(source.robot.reset_noise)
    robot_cfg.asset.self_collisions = source.robot.asset.self_collisions
    robot_cfg.update_fields(
        contact_bodies=deepcopy(source.robot.contact_bodies),
        contact_partners=deepcopy(source.robot.contact_partners),
    )
    for name in ("domain_randomization", "default_robot_friction", "pd_target_max_accel"):
        setattr(simulator_cfg, name, deepcopy(getattr(source.simulator, name)))


def terrain_config(args):
    return deepcopy(_metatron(args).terrain)


def scene_lib_config(args):
    from protomotions.envs.control.navigation.layouts import NavigationSceneLibConfig

    return NavigationSceneLibConfig(layout=_layout(args))


def motion_lib_config(args):
    """Not imitated: Metatron's reference control only needs a clip to read."""
    from protomotions.components.motion_lib import MotionLibConfig

    return MotionLibConfig(motion_file=args.motion_file)


# ------------------------------------------------------------- environment


def teacher_observations(components):
    """Metatron's observations rebound to the teacher's prompt, without boxes."""
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.control.navigation.kernels import (
        hidden_scene_box_corners,
        hidden_scene_box_mask,
    )
    from protomotions.envs.mdp_component import MdpComponent

    components = deepcopy(components)
    for component in components.values():
        for name, path in component.dynamic_vars.items():
            namespace, _, field = path.path.partition(".")
            if namespace == "masked_mimic":
                component.dynamic_vars[name] = getattr(EnvContext.teacher_prompt, field)
    hidden = {
        "scene_box_corners": hidden_scene_box_corners,
        "scene_box_mask": hidden_scene_box_mask,
    }
    for name, kernel in hidden.items():
        if name in components:
            components[name] = MdpComponent.from_kernel(kernel)
    return components


def navigator_control(env, robot, config_cls, **settings):
    """``config_cls`` over the goal canvas ``env`` was trained with."""
    from protomotions.envs.control.masked_mimic_control import MaskedMimicControlConfig
    from protomotions.envs.control.masked_mimic_tasks.controller import (
        GetupRecoveryConfig,
        configure_masked_mimic_task,
    )

    current = env.control_components["masked_mimic"]
    if isinstance(current, MaskedMimicControlConfig):
        env = deepcopy(env)
        configure_masked_mimic_task(env, robot, "idle", getup=GetupRecoveryConfig())
        current = env.control_components["masked_mimic"]
    names = {f.name for f in fields(config_cls) if f.init} - {"_target_"}
    kept = {
        f.name: deepcopy(getattr(current, f.name))
        for f in fields(current)
        if f.name in names
    }
    kept["status_print_interval_seconds"] = 0.0
    return config_cls(**{**kept, **settings})


def use_navigation_env(env, control):
    """Put ``control`` in charge of goals, boxes, starts and episode ends."""
    env._target_ = "protomotions.envs.navigation_env.NavigationEnv"
    env.control_components = {"masked_mimic": control}
    env.termination_components = {}
    env.reward_components = {}


def env_config(robot_cfg, args):
    from examples.inference.metatron_navigator_control import NavigatorTeacherConfig
    from protomotions.agents.supervised.expert_utils import (
        get_expert_actor_in_keys,
        get_expert_observation_components,
        validate_expert_sensor_contract,
    )
    from protomotions.envs.control.navigation.goals import NavigationGoalsConfig

    metatron = _metatron(args)
    env = deepcopy(metatron.env)
    use_navigation_env(
        env,
        navigator_control(
            metatron.env,
            robot_cfg,
            NavigatorTeacherConfig,
            layout=_layout(args),
            goals=NavigationGoalsConfig(velocity_share=args.velocity_share),
        ),
    )
    env.max_episode_length = 1000
    needed = set(get_expert_actor_in_keys(metatron.agent))
    student = {k: v for k, v in env.observation_components.items() if k in needed}
    missing = needed - student.keys()
    if missing:
        raise ValueError(f"Metatron's bundle does not define observations {missing}")
    validate_expert_sensor_contract(metatron.env, metatron.agent, env.sensors)
    teacher = deepcopy(metatron.env)
    teacher.observation_components = teacher_observations(student)
    env.observation_components = {
        **student,
        **get_expert_observation_components(teacher, metatron.agent, list(student)),
    }
    return env


# ------------------------------------------------------------------- agent


def agent_config(robot_cfg, env_cfg, args):
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.evaluators.config import EvaluatorConfig
    from protomotions.agents.supervised.masked_mimic_config import (
        MaskedMimicVAEConfig,
        VAENoiseType,
    )
    from protomotions.agents.supervised.navigator_model import (
        NavigatorAgentConfig,
        NavigatorModelConfig,
    )

    source = _metatron(args).agent.model
    model = NavigatorModelConfig(
        prior=deepcopy(source.prior),
        trunk=deepcopy(source.trunk),
        vae=MaskedMimicVAEConfig(
            kld_schedule=None,
            vae_latent_dim=source.vae.vae_latent_dim,
            vae_noise_type=VAENoiseType.ZEROS,
            latent_geometry=source.vae.latent_geometry,
            prior_mean_unit_norm_coeff=source.vae.prior_mean_unit_norm_coeff,
        ),
        optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=args.learning_rate),
    )
    return NavigatorAgentConfig(
        model=model,
        expert_model_path=args.expert_model_path,
        expert_rollout_probability=args.teacher_share,
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        num_steps=32,
        num_mini_epochs=2,
        gradient_clip_val=50.0,
        normalize_rewards=False,  # there are none
        # Judged by scripts/eval_navigator.py on held-out layouts.
        evaluator=EvaluatorConfig(eval_metrics_every=None),
    )


def apply_inference_overrides(configs: ExperimentConfigs, args) -> None:
    """The student alone: no planner, no teacher prompt, no episode ends."""
    from examples.inference.metatron_navigator_control import NavigatorTaskConfig

    configs.env.control_components["masked_mimic"] = navigator_control(
        configs.env,
        configs.robot,
        NavigatorTaskConfig,
        max_down_seconds=None,
        max_stuck_seconds=None,
    )
    configs.simulator.domain_randomization = None
    configs.robot.reset_noise = None
