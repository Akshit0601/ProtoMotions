#!/usr/bin/env python3
"""Quantitative velocity-steering evaluation for a MaskedMimic student.

Runs many robots in parallel through the native ``steering`` task
(``MaskedMimicTaskControl``), each with a different scripted command, and reports
how well the deployable (prior) policy follows it.

Protocol (per robot):
  1. warm-up  : ``--warmup-s`` seconds of steering at speed 0 (stand still,
                keep the current facing). Robots whose torso is not upright at the
                end (e.g. reset into a crawl pose) are excluded and counted.
  2. phase A  : ``--phase-s`` seconds of a steady command: speed s, movement
                direction d relative to the robot's initial facing, and either
                facing kept fixed ("hold-facing": strafe / walk backwards) or facing
                the movement direction ("face-motion": turn, then walk).
  3. phase B  : ``--phase-s`` seconds after the movement heading turns by +90 deg
                (facing follows in "face-motion", stays fixed in "hold-facing").

Metrics (steady-state = skip the first ``--settle-s`` seconds after each command):
  - speed ratio      : displacement along the commanded direction / (speed * time)
  - lateral drift    : displacement perpendicular to the command, m/s
  - velocity error   : |commanded - actual| using velocity averaged over 1 s windows
  - heading error    : |facing command - torso yaw|, deg (mean over steady state)
  - fall rate        : torso height < ``--fall-ratio`` x standing height at any time
  - action delta     : mean |a_t - a_{t-1}|, deg (smoothness)

Usage (from the ProtoMotions root, Newton venv active):
  python scripts/eval_masked_mimic_steering.py \
      --checkpoint results/g1_mm_poc/epoch_2000.ckpt --simulator newton \
      --motion-file data/motion_for_trackers/g1_bones_seed_mini.pt --num-envs 240 --headless \
      --out results/g1_mm_poc/steering_eval_epoch_2000.json
"""

from __future__ import annotations

import sys


def _extra_args(parser):
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    parser.add_argument("--directions-deg", type=float, nargs="+", default=[0.0, 90.0, 180.0, -90.0],
                        help="movement direction relative to the robot's initial facing")
    parser.add_argument("--warmup-s", type=float, default=2.0)
    parser.add_argument("--phase-s", type=float, default=8.0)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--turn-deg", type=float, default=90.0, help="heading change for phase B")
    parser.add_argument("--fall-ratio", type=float, default=0.6)
    parser.add_argument("--out", type=str, default=None, help="write the full results as JSON")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", action="store_true",
                        help="record the viewer to output/renderings/<experiment>-<time>.mp4 "
                             "(needs a visible window, i.e. no --headless)")
    parser.add_argument("--record-env", type=int, default=0,
                        help="env id the camera follows while recording")


def main(argv=None):
    from protomotions.launch.startup import simulator_from_argv
    from protomotions.utils.simulator_imports import import_simulator_before_torch

    argv = list(sys.argv[1:] if argv is None else argv)
    import_simulator_before_torch(simulator_from_argv(argv))
    run(argv)


def run(argv):
    import itertools
    import json
    import math
    from pathlib import Path

    import torch
    from lightning.fabric import Fabric

    from protomotions.agents.base_agent.agent import BaseAgent
    from protomotions.envs.control.masked_mimic_tasks.controller import (
        MaskedMimicTaskControl,
        configure_masked_mimic_task,
    )
    from protomotions.launch.inference import create_inference_parser
    from protomotions.utils import rotations
    from protomotions.utils.component_builder import build_env_from_configs
    from protomotions.utils.config_utils import parse_cli_overrides
    from protomotions.utils.experiment_configs import load_experiment_configs_from_checkpoint
    from protomotions.utils.fabric_config import FabricConfig
    from protomotions.utils.hydra_replacement import get_class
    from protomotions.utils.inference_utils import derive_inference_configs, recipe_hooks
    from protomotions.utils.robot_heading import semantic_forward_xy

    parser = create_inference_parser()
    parser.description = "MaskedMimic velocity-steering evaluation"
    _extra_args(parser)
    args = parser.parse_args(argv)
    if args.full_eval:
        raise SystemExit("--full-eval does not apply to the steering evaluation")
    if args.record and args.headless:
        raise SystemExit("--record captures the viewer window; drop --headless")
    torch.manual_seed(args.seed)

    combos = list(itertools.product(args.speeds, args.directions_deg, ["hold-facing", "face-motion"]))
    reps = max(1, args.num_envs // len(combos))
    num_envs = reps * len(combos)
    if num_envs != args.num_envs:
        print(f"[steering-eval] using {num_envs} envs ({len(combos)} commands x {reps} robots)")

    checkpoint = Path(args.checkpoint)
    training = load_experiment_configs_from_checkpoint(checkpoint)
    current_sim = training.simulator._target_.split(".")[-3]
    if args.simulator != current_sim:
        from protomotions.simulator.factory import update_simulator_config_for_test

        training.simulator = update_simulator_config_for_test(
            current_simulator_config=training.simulator,
            new_simulator=args.simulator,
            robot_config=training.robot,
        )
    overrides = {"simulator.num_envs": num_envs, "simulator.headless": args.headless}
    if args.motion_file is not None:
        overrides["motion_lib.motion_file"] = args.motion_file
        overrides["motion_lib.motion_file_shard_indices"] = None
    if args.overrides:
        overrides.update(parse_cli_overrides(args.overrides))

    def steering_hook(configs, _args):
        configure_masked_mimic_task(configs.env, configs.robot, "steering", getup=None)
        for comp in configs.env.control_components.values():
            if hasattr(comp, "canvas") and getattr(comp, "task", None) == "steering":
                comp.speed = 0.0
                comp.status_print_interval_seconds = 0.0

    hooks = list(recipe_hooks(checkpoint.parent, None)) + [steering_hook]
    view = derive_inference_configs(training, args, overrides, hooks)

    fabric = Fabric(**FabricConfig(accelerator="gpu", devices=1, num_nodes=1, loggers=[], callbacks=[]).as_kwargs())
    fabric.launch()
    env = build_env_from_configs(view, fabric.device)
    agent: BaseAgent = get_class(view.agent._target_)(config=view.agent, env=env, fabric=fabric, root_dir=checkpoint.parent)
    agent.setup(training=False)
    agent.load(str(checkpoint), load_env=False, load_training_state=False, for_inference=True)
    agent.eval()
    evaluator = agent.evaluator
    print(f"[steering-eval] action source: {getattr(evaluator.config, 'action_source', 'n/a')}")

    ctrl = next(c for c in env.control_manager.components.values() if isinstance(c, MaskedMimicTaskControl))
    device = fabric.device
    dt = float(ctrl.inputs.dt)
    anchor = ctrl.anchor
    all_ids = torch.arange(num_envs, device=device)

    speed_cmd = torch.tensor([c[0] for c in combos], device=device).repeat_interleave(reps)
    dir_rel = torch.tensor([math.radians(c[1]) for c in combos], device=device).repeat_interleave(reps)
    face_motion = torch.tensor([c[2] == "face-motion" for c in combos], device=device).repeat_interleave(reps)

    def yaw_of(state):
        fwd = semantic_forward_xy(state.rigid_body_rot[:, anchor], ctrl.forward_axis, w_last=True)
        return torch.atan2(fwd[:, 1], fwd[:, 0])

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def torso_height(state):
        return state.rigid_body_pos[:, anchor, 2] - state.rigid_body_pos[:, :, 2].amin(dim=1)

    # ---- rollout helpers -------------------------------------------------
    obs, _ = env.reset(None)
    if args.record:
        if not 0 <= args.record_env < num_envs:
            raise SystemExit(f"--record-env must be in [0, {num_envs})")
        env.simulator._camera_target["env"] = args.record_env
        env.simulator._toggle_video_record()  # frames are captured on each render
    prev_action = None
    step_count = 0

    @torch.no_grad()
    def step_policy():
        nonlocal obs, prev_action, step_count
        agent.pre_collect_step(step_count)
        o = agent.add_agent_info_to_obs(obs)
        action = evaluator._policy_action(agent.obs_dict_to_tensordict(o))
        _, _, dones, _, _ = env.step(action)
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        obs, _ = env.reset(done_ids)
        delta = None if prev_action is None else (action - prev_action).abs().mean(dim=1)
        prev_action = action.clone()
        step_count += 1
        return env.simulator.get_robot_state(), delta, done_ids

    def n_steps(seconds):
        return max(1, round(seconds / dt))

    # ---- warm-up ---------------------------------------------------------
    state = env.simulator.get_robot_state()
    ctrl.set_steering(all_ids, torch.zeros(num_envs, device=device), yaw_of(state), yaw_of(state))
    for _ in range(n_steps(args.warmup_s)):
        state, _, done_ids = step_policy()
    stand_h = torso_height(state)
    ref_h = stand_h.median()
    valid = stand_h > args.fall_ratio * ref_h
    fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    print(f"[steering-eval] dt={dt:.4f}s, standing torso height median={ref_h:.3f} m, "
          f"excluded bad starts: {int((~valid).sum())}/{num_envs}")

    # ---- phases ----------------------------------------------------------
    def run_phase(move_heading, facing):
        nonlocal fallen
        ctrl.set_steering(all_ids, speed_cmd, move_heading, facing)
        cmd_dir = torch.stack((move_heading.cos(), move_heading.sin()), dim=-1)
        cmd_vel = speed_cmd[:, None] * cmd_dir
        settle, total = n_steps(args.settle_s), n_steps(args.phase_s)
        win = n_steps(1.0)
        pos_hist, head_err_sum, vel_err_sum, vel_err_n, act_sum, act_n = [], 0, 0, 0, 0, 0
        start_pos = None
        for i in range(total):
            st, delta, done_ids = step_policy()
            fallen |= torso_height(st) < args.fall_ratio * ref_h
            if len(done_ids):
                fallen[done_ids] = True  # an env reset mid-phase cannot be scored
            if i < settle:
                continue
            p = st.rigid_body_pos[:, anchor, :2].clone()
            if start_pos is None:
                start_pos = p
            pos_hist.append(p)
            head_err_sum = head_err_sum + wrap(facing - yaw_of(st)).abs()
            if delta is not None:
                act_sum, act_n = act_sum + delta, act_n + 1
            if len(pos_hist) > win:
                v = (pos_hist[-1] - pos_hist[-1 - win]) / (win * dt)
                vel_err_sum, vel_err_n = vel_err_sum + (v - cmd_vel).norm(dim=-1), vel_err_n + 1
        steady_t = len(pos_hist) * dt
        disp = pos_hist[-1] - start_pos
        along = (disp * cmd_dir).sum(-1) / steady_t
        perp = torch.stack((-cmd_dir[:, 1], cmd_dir[:, 0]), -1)
        lateral = (disp * perp).sum(-1).abs() / steady_t
        return {
            "along_speed": along,
            "lateral": lateral,
            "vel_err": vel_err_sum / max(vel_err_n, 1),
            "head_err_deg": torch.rad2deg(head_err_sum / len(pos_hist)),
            "act_delta_deg": torch.rad2deg(act_sum / max(act_n, 1)),
            "actual_speed": disp.norm(dim=-1) / steady_t,
        }

    yaw0 = yaw_of(env.simulator.get_robot_state())
    move_a = wrap(yaw0 + dir_rel)
    face_a = torch.where(face_motion, move_a, yaw0)
    res_a = run_phase(move_a, face_a)
    fallen_a = fallen.clone()
    move_b = wrap(move_a + math.radians(args.turn_deg))
    face_b = torch.where(face_motion, move_b, yaw0)
    res_b = run_phase(move_b, face_b)

    # ---- aggregate -------------------------------------------------------
    def summarize(mask, res, fallen_mask):
        scored = mask & ~fallen_mask
        out = {"n": int(mask.sum()), "fall_rate": float(fallen_mask[mask].float().mean()) if mask.any() else float("nan")}
        if scored.any():
            s = speed_cmd[scored]
            moving = s > 0
            out["speed_ratio"] = float((res["along_speed"][scored][moving] / s[moving]).mean()) if moving.any() else None
            out["actual_speed"] = float(res["actual_speed"][scored].mean())
            for k in ("lateral", "vel_err", "head_err_deg", "act_delta_deg"):
                out[k] = float(res[k][scored].mean())
        return out

    report = {"checkpoint": str(checkpoint), "num_envs": num_envs, "excluded_bad_starts": int((~valid).sum()),
              "settings": {k: getattr(args, k) for k in ("speeds", "directions_deg", "warmup_s", "phase_s",
                                                       "settle_s", "turn_deg", "fall_ratio")},
              "phase_A": {}, "phase_B": {}}
    # Phase B is scored only on robots still standing when it starts.
    for phase, res, fmask, base in (("phase_A", res_a, fallen_a, valid),
                                    ("phase_B", res_b, fallen, valid & ~fallen_a)):
        report[phase]["all"] = summarize(base, res, fmask)
        for s in args.speeds:
            report[phase][f"speed={s}"] = summarize(base & (speed_cmd == s), res, fmask)
        for d in args.directions_deg:
            report[phase][f"dir={d:+.0f}"] = summarize(base & (dir_rel == math.radians(d)) & (speed_cmd > 0), res, fmask)
        for m in ("hold-facing", "face-motion"):
            mm = face_motion if m == "face-motion" else ~face_motion
            report[phase][f"mode={m}"] = summarize(base & mm & (speed_cmd > 0), res, fmask)
            for s in args.speeds:
                report[phase][f"{m},speed={s}"] = summarize(base & mm & (speed_cmd == s), res, fmask)

    def fmt(v, p=3):
        return "  -  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{p}f}"

    for phase in ("phase_A", "phase_B"):
        title = "steady command" if phase == "phase_A" else f"after {args.turn_deg:+.0f} deg heading change"
        print(f"\n=== {phase}: {title} ===")
        print(f"{'group':22s} {'n':>4s} {'fall':>6s} {'ratio':>6s} {'speed':>6s} {'vel_err':>7s} {'lat':>6s} {'head°':>6s} {'Δa°':>5s}")
        for key, r in report[phase].items():
            print(f"{key:22s} {r['n']:4d} {fmt(r['fall_rate'],2):>6s} {fmt(r.get('speed_ratio'),2):>6s} "
                  f"{fmt(r.get('actual_speed'),2):>6s} {fmt(r.get('vel_err')):>7s} {fmt(r.get('lateral')):>6s} "
                  f"{fmt(r.get('head_err_deg'),1):>6s} {fmt(r.get('act_delta_deg'),2):>5s}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\n[steering-eval] wrote {args.out}")
    if args.record:
        env.simulator._toggle_video_record()
        env.simulator.render()  # the stop transition encodes the PNG frames into the .mp4
    if hasattr(env.simulator, "shutdown"):
        env.simulator.shutdown()


if __name__ == "__main__":
    main()
