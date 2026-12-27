"""Run a navigation policy on the G1 among boxes, without a controller.

Interactive (the trained navigator; add nothing for random goals)::

    NAV_WAYPOINTS="2,0,3; 4,2,6" NAV_BOXES="1.5,0.4,0,0.5,0.5,1.0" \\
    python protomotions/inference_agent.py --simulator newton --num-envs 1 \\
        --checkpoint results/g1_navigator/last.ckpt \\
        --inference-config examples/inference/metatron_navigator.py

    NAV_WAYPOINTS  "x,y,deadline_seconds; ..." in the robot's frame at the start
    NAV_VELOCITY   "ahead,left" in m/s, same frame (instead of waypoints)
    NAV_BOXES      "x,y,yaw_deg,width,depth,height; ..." (default: random boxes)

Benchmark (scripts/eval_navigator.py and scripts/check_teacher.py set these)::

    NAV_TRIALS     mixed | recovery | headon: seeded trials, results to NAV_OUT
    NAV_OFFSET     number of the first trial
    NAV_POLICY     which network inputs to use, see POLICIES
"""

import math
import os

# policy: (the checkpoint is Metatron's, prompt it reads, boxes shown)
POLICIES = {
    "student": (False, "raw", True),
    "student_blind": (False, "raw", False),
    "teacher": (True, "teacher", False),
    "metatron": (True, "raw", False),
    "metatron_boxes": (True, "raw", True),
}


def _rows(name, width):
    text = os.environ.get(name, "").replace(" ", "").strip(";")
    rows = tuple(tuple(float(v) for v in r.split(",")) for r in text.split(";") if r)
    if any(len(row) != width for row in rows):
        raise ValueError(f"{name} needs {width} comma-separated values per entry")
    return rows


def apply_inference_overrides(configs, args) -> None:
    from examples.experiments.metatron.g1_navigator import (
        navigator_control,
        teacher_observations,
        use_navigation_env,
    )
    from examples.inference.metatron_navigator_control import (
        NavigatorTaskConfig,
        NavigatorTeacherConfig,
    )
    from examples.inference.metatron_navigator_trials import (
        NavigatorTrialConfig,
        trial_layout,
    )
    from protomotions.envs.control.navigation.goals import NavigationGoalsConfig
    from protomotions.envs.control.navigation.layouts import (
        LayoutConfig,
        NavigationSceneLibConfig,
    )
    from protomotions.simulator.base_simulator.config import (
        DomainRandomizationConfig,
        PushDomainRandomizationConfig,
    )

    if args.full_eval:
        raise ValueError("Use scripts/eval_navigator.py instead of --full-eval")
    env, robot = configs.env, configs.robot
    trained = env._target_.endswith("NavigationEnv")
    policy = os.environ.get("NAV_POLICY") or ("student" if trained else "teacher")
    if policy not in POLICIES:
        raise ValueError(f"NAV_POLICY must be one of {tuple(POLICIES)}")
    from_metatron, prompt, boxes_shown = POLICIES[policy]
    if from_metatron == trained:
        needed = "Metatron's checkpoint" if from_metatron else "a trained navigator"
        raise ValueError(f"NAV_POLICY={policy} needs {needed}")

    settings = dict(max_down_seconds=None, max_stuck_seconds=None)
    # The teacher's observations are rebound to never see the boxes; hide_boxes
    # is for the policies that read them.
    settings["hide_boxes"] = prompt == "raw" and not boxes_shown
    trials = os.environ.get("NAV_TRIALS")
    if trials:
        offset = int(os.environ.get("NAV_OFFSET", 0))
        layout = trial_layout(trials, offset)
        config_cls = NavigatorTrialConfig
        settings.update(
            goals=NavigationGoalsConfig(),
            trial_set=trials,
            trial_offset=offset,
            policy=policy,
            output=os.environ.get("NAV_OUT", f"output/navigator/{trials}/{policy}"),
        )
        if trials == "recovery":
            configs.simulator.domain_randomization = DomainRandomizationConfig(
                push=PushDomainRandomizationConfig(
                    push_interval_range=(2.0, 4.0), max_linear_velocity=(0.7, 0.7, 0.0)
                )
            )
    else:
        boxes = tuple(
            (x, y, math.radians(yaw), width, depth, height)
            for x, y, yaw, width, depth, height in _rows("NAV_BOXES", 6)
        )
        layout = LayoutConfig(seed=int(os.environ.get("NAV_SEED", 1)), fixed=boxes)
        config_cls = NavigatorTeacherConfig if prompt == "teacher" else NavigatorTaskConfig
        velocity = _rows("NAV_VELOCITY", 2)
        settings["goals"] = NavigationGoalsConfig(
            fixed_waypoints=_rows("NAV_WAYPOINTS", 3),
            fixed_velocity=velocity[0] if velocity else None,
        )
    control = navigator_control(env, robot, config_cls, layout=layout, **settings)
    use_navigation_env(env, control)
    configs.scene_lib = NavigationSceneLibConfig(layout=layout)
    if prompt == "teacher":
        env.observation_components = teacher_observations(env.observation_components)
    # Metatron's training-only inputs; its deployable path does not read them.
    for key in ("max_coords_obs", "mimic_target_poses", "masked_mimic_target_poses"):
        env.observation_components.pop(key, None)
