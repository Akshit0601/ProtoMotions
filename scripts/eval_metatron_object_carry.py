#!/usr/bin/env python3
"""Metatron object-carry evaluation: many envs, one CSV row per env.

Each env carries one object (cube / sphere / cylinder at the grasp search's
fixed sizes, sampled mass) in a Dex3-1 right hand and walks a fixed, gently
curving path at its own commanded speed. The experiment (num envs, shapes,
mass / speed ranges, path, grasp protocol, thresholds) is
examples/inference/metatron_object_carry_config.py. The model's inputs are the
world waypoint goals, the local "upright, right hand at the grasp pose" goal,
the steering velocity, and proprioception with history; the object and the
fingers are never shown to it (examples/inference/metatron_object_carry.py).

The robot is G1 + Dex3 in physics, G1 to the policy: Metatron drives the 29
body joints; the 14 finger joints are Newton hidden joints. The right-hand
fingers are PD-held at the grasp found for the env's shape
(results/object_carry/dex3_grasp.json, scripts/search_dex3_grasp.py), the left
hand's stay open. Nothing holds the object but finger and palm contact.

Protocol per env (episode seconds; config ``grasp``):
  0 .. reach:           stand still, fingers open; the posture goal brings the
                        right hand to the grasp pose. The object rests on the
                        ground beside the robot.
  reach .. +close:      the object is pinned at its grasp position in the palm
                        (re-placed every step) while the fingers close.
  .. +settle:           released: held by the fingers alone, standing.
  release ..:           the path starts from the robot's pose and the velocity
                        command switches on. The run ends once every env could
                        have finished, plus ``hold_seconds`` at the last waypoint.

Metrics per env (times in seconds after release; negative = before it):
  tracking_error_*   torso XY distance to the path polyline (m), mean / max,
                     over steps not recovering from a fall, until the goal
  heading_error_*    |torso yaw - heading of the current path segment| (deg)
  speed_*            measured torso speed over ``velocity_window_s`` vs command
  fell / num_falls   get-up recovery triggered (or the env was reset)
  object_dropped     the object's centre left its grasp position in the hand
                     by more than drop_distance_m (from the unpin on)
  slip_max_m         largest such distance while still held
  palm_up_mean       mean world-z of the palm normal while carrying (1 = up)

Usage (Newton venv, from the ProtoMotions root):
  python scripts/eval_metatron_object_carry.py --simulator newton --headless \\
      --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt
  # override experiment fields:
  ... --set num_envs=1 shapes=sphere mass_kg=0.5,0.5 grasp.close_seconds=1.0
"""

from __future__ import annotations

import os
import sys

# The repo root, for the ``examples.inference`` modules.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _extra_args(parser):
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="experiment overrides (metatron_object_carry_config.CarryExperiment)",
    )
    parser.add_argument("--progress-s", type=float, default=5.0, help="print interval")
    parser.add_argument(
        "--debug-env", type=int, default=None,
        help="print this env's hand / object every 0.1 s",
    )


def main(argv=None):
    from protomotions.launch.startup import simulator_from_argv
    from protomotions.utils.simulator_imports import import_simulator_before_torch

    argv = list(sys.argv[1:] if argv is None else argv)
    import_simulator_before_torch(simulator_from_argv(argv))
    run(argv)


def _point_segment_distance(p, a, b):
    """p [E, 2], a/b [E, S, 2] -> [E, S] distance from p to each segment."""
    ab = b - a
    t = ((p[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)
    closest = a + t.clamp(0, 1)[..., None] * ab
    return (p[:, None] - closest).norm(dim=-1)


def run(argv):
    import csv
    import json
    import math
    from dataclasses import asdict
    from pathlib import Path

    import torch
    from lightning.fabric import Fabric

    from examples.inference import metatron_object_carry as carry
    from examples.inference.metatron_object_carry_config import (
        CarryExperiment,
        apply_cli,
    )
    from protomotions.launch.inference import create_inference_parser
    from protomotions.simulator.base_simulator.simulator_state import (
        ObjectState,
        StateConversion,
    )
    from protomotions.utils.component_builder import build_env_from_configs
    from protomotions.utils.config_utils import parse_cli_overrides
    from protomotions.utils.experiment_configs import load_experiment_configs_from_checkpoint
    from protomotions.utils.fabric_config import FabricConfig
    from protomotions.utils.hydra_replacement import get_class
    from protomotions.utils.inference_utils import derive_inference_configs, recipe_hooks
    from protomotions.utils.robot_heading import semantic_forward_xy
    from protomotions.utils.rotations import quat_rotate

    parser = create_inference_parser()
    parser.description = "Metatron object-carry evaluation"
    _extra_args(parser)
    args = parser.parse_args(argv)
    if args.full_eval:
        raise SystemExit("--full-eval does not apply to the object-carry evaluation")
    if args.simulator != "newton":
        raise SystemExit("object carry needs --simulator newton (dynamic objects, fingers)")

    exp = apply_cli(CarryExperiment(), args.set)
    protocol = exp.grasp
    grasps = carry.load_grasps(protocol.file, exp.shapes)
    specs = carry.sample_objects(exp, grasps)
    num_envs = exp.num_envs
    args.num_envs = num_envs
    torch.manual_seed(exp.seed)

    # ---- env + agent (as protomotions/launch/inference.py) ---------------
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
    if args.overrides:
        overrides.update(parse_cli_overrides(args.overrides))

    def carry_hook(configs, hook_args):
        carry.install(configs, hook_args, exp, specs, grasps)

    hooks = list(recipe_hooks(checkpoint.parent, None)) + [carry_hook]
    view = derive_inference_configs(training, args, overrides, hooks)

    fabric = Fabric(**FabricConfig(
        accelerator="gpu", devices=1, num_nodes=1, loggers=[], callbacks=[]
    ).as_kwargs())
    fabric.launch()
    env = build_env_from_configs(view, fabric.device)
    agent = get_class(view.agent._target_)(
        config=view.agent, env=env, fabric=fabric, root_dir=checkpoint.parent
    )
    agent.setup(training=False)
    agent.load(str(checkpoint), load_env=False, load_training_state=False, for_inference=True)
    agent.eval()
    evaluator = agent.evaluator

    ctrl = next(
        c for c in env.control_manager.components.values()
        if isinstance(c, carry.CarryControl)
    )
    sim = env.simulator
    device = fabric.device
    dt = float(ctrl.inputs.dt)
    anchor = ctrl.anchor
    hand = ctrl.hand
    all_ids = torch.arange(num_envs, device=device)

    speed_cmd = torch.tensor([s.speed for s in specs], device=device)
    obj_slot = torch.tensor([s.object_index for s in specs], device=device)
    in_hand = torch.tensor(
        [grasps[s.shape].object_in_hand for s in specs], device=device
    )  # [E, 3] object centre in the hand frame
    holds_in_search = [
        any(s.mass <= m + 1e-9 for m in grasps[s.shape].holds_masses_kg) for s in specs
    ]

    # Finger targets [E, H] in the simulator's hidden-joint order.
    finger_names = list(sim.hidden_joint_names)
    grasp_fingers = torch.zeros(num_envs, len(finger_names), device=device)
    for e, s in enumerate(specs):
        for name, value in grasps[s.shape].fingers.items():
            grasp_fingers[e, finger_names.index(name)] = value
    palm_normal = torch.tensor((0.0, 1.0, 0.0), device=device)  # fingers curl to +y

    # Path length (robot frame, from the release point) -> run duration.
    path_pts = [(0.0, 0.0)] + [tuple(p) for p in exp.waypoints]
    path_len = sum(math.dist(a, b) for a, b in zip(path_pts, path_pts[1:]))
    release_s = protocol.release_seconds
    carry_s = min(
        exp.max_seconds - release_s,
        path_len / float(speed_cmd.min()) * exp.time_slack + exp.hold_seconds,
    )
    pin_step = round(protocol.pin_seconds / dt)
    unpin_step = round(protocol.unpin_seconds / dt)
    release_step = round(release_s / dt)
    total_steps = release_step + round(carry_s / dt)
    window = max(1, round(exp.velocity_window_s / dt))
    print(
        f"[carry-eval] {num_envs} envs, dt={dt:.4f}s, path {path_len:.1f} m; pin at "
        f"{protocol.pin_seconds:.1f}s, unpin at {protocol.unpin_seconds:.1f}s, release "
        f"at {release_s:.1f}s, carry {carry_s:.1f}s ({total_steps} steps); "
        f"hidden finger joints {len(finger_names)}"
    )

    def yaw_of(rot):
        fwd = semantic_forward_xy(rot, ctrl.forward_axis, w_last=True)
        return torch.atan2(fwd[:, 1], fwd[:, 0])

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def objects(ids=None):
        state = sim.get_object_root_state(ids)
        rows = all_ids if ids is None else torch.arange(len(ids), device=device)
        slot = obj_slot if ids is None else obj_slot[ids]
        return state, state.root_pos[rows, slot], state.root_vel[rows, slot]

    def grasp_position(state):
        """[E, 3] where each object's centre belongs: hand pose x grasp offset."""
        hand_pos = state.rigid_body_pos[:, hand]
        hand_rot = state.rigid_body_rot[:, hand]
        return hand_pos + quat_rotate(hand_rot, in_hand, True)

    def pin(state, ids):
        """Place the objects of ``ids`` at their grasp pose, moving with the hand."""
        current, _, _ = objects(ids)
        rows = torch.arange(len(ids), device=device)
        slot = obj_slot[ids]
        root_pos, root_rot = current.root_pos.clone(), current.root_rot.clone()
        root_vel, root_ang_vel = current.root_vel.clone(), current.root_ang_vel.clone()
        root_pos[rows, slot] = grasp_position(state)[ids]
        root_rot[rows, slot] = state.rigid_body_rot[ids, hand]
        root_vel[rows, slot] = state.rigid_body_vel[ids, hand]
        root_ang_vel[rows, slot] = state.rigid_body_ang_vel[ids, hand]
        sim.set_object_root_state(
            ObjectState(
                root_pos=root_pos, root_rot=root_rot,
                root_vel=root_vel, root_ang_vel=root_ang_vel,
                state_conversion=StateConversion.COMMON,
            ),
            ids,
        )

    # ---- per-env accumulators ---------------------------------------------
    def zeros():
        return torch.zeros(num_envs, device=device)

    def nans():
        return torch.full((num_envs,), float("nan"), device=device)

    track_sum, track_max, head_sum, head_max, scored = (zeros() for _ in range(5))
    speed_sum, speed_err_sum, speed_n = zeros(), zeros(), zeros()
    num_falls = torch.zeros(num_envs, dtype=torch.long, device=device)
    first_fall, drop_time, goal_time = nans(), nans(), nans()
    max_waypoint = torch.zeros(num_envs, dtype=torch.long, device=device)
    env_reset = torch.zeros(num_envs, dtype=torch.bool, device=device)
    was_recovering = torch.zeros(num_envs, dtype=torch.bool, device=device)
    dropped = torch.zeros(num_envs, dtype=torch.bool, device=device)
    slip_max, palm_up_sum, palm_up_n = zeros(), zeros(), zeros()
    xy_hist = []

    obs, _ = env.reset(None)
    step = 0
    progress_every = max(1, round(args.progress_s / dt))
    with torch.no_grad():
        while step < total_steps:
            agent.pre_collect_step(step)
            o = agent.add_agent_info_to_obs(obs)
            action = evaluator._policy_action(agent.obs_dict_to_tensordict(o))
            _, _, dones, _, _ = env.step(action)
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if len(done_ids):
                env_reset[done_ids] = True  # can no longer be scored
            obs, _ = env.reset(done_ids)
            step += 1
            state = sim.get_robot_state()
            t = (step - release_step) * dt  # seconds after release
            live = ~env_reset

            # falls (rising edges of the get-up latch)
            recovering = ctrl.recovering.clone()
            new_fall = recovering & ~was_recovering & live
            num_falls += new_fall.long()
            first_fall = torch.where(new_fall & first_fall.isnan(), t, first_fall)
            was_recovering = recovering

            _, obj_pos, _ = objects()
            slip = (obj_pos - grasp_position(state)).norm(dim=-1)
            phase = (
                "reach" if step < pin_step else "close" if step < unpin_step
                else "settle" if step < release_step else "carry"
            )
            if args.debug_env is not None and step % max(1, round(0.1 / dt)) == 0:
                e = args.debug_env
                up = quat_rotate(state.rigid_body_rot[e : e + 1, hand], palm_normal[None], True)
                print(
                    f"[debug env={e} t={t:+5.2f}] phase={phase} dropped={bool(dropped[e])} "
                    f"slip={float(slip[e]):.3f} m  hand z={float(state.rigid_body_pos[e, hand, 2]):.2f} "
                    f"palm-up={float(up[0, 2]):+.2f}  obj z={float(obj_pos[e, 2]):.2f}",
                    flush=True,
                )

            # ---- grasp: pin and close, then let go ----
            if pin_step <= step < unpin_step:
                closing = (step - pin_step + 1) / max(1, unpin_step - pin_step)
                sim.set_hidden_joint_targets(grasp_fingers * min(1.0, closing))
                pin(state, all_ids)
                continue
            if step < pin_step:
                continue
            if step == unpin_step:
                sim.set_hidden_joint_targets(grasp_fingers)

            # ---- drops (from unpin on) ----
            new_drop = live & ~dropped & (slip > exp.drop_distance_m)
            drop_time = torch.where(new_drop, t, drop_time)
            dropped |= new_drop
            held = live & ~dropped
            slip_max = torch.where(held, torch.maximum(slip_max, slip), slip_max)

            if step < release_step:
                continue

            # ---- path metrics (after release) ----
            torso_xy = state.rigid_body_pos[:, anchor, :2]
            finished = ctrl._finished(all_ids)
            reached = ctrl.path_index - 1 + finished.long()
            max_waypoint = torch.maximum(max_waypoint, reached)
            goal_time = torch.where(finished & goal_time.isnan() & live, t, goal_time)

            active = live & ~recovering & goal_time.isnan()
            up = quat_rotate(
                state.rigid_body_rot[:, hand], palm_normal.expand(num_envs, 3), True
            )[:, 2]
            carrying = (live & ~dropped).float()
            palm_up_sum += up * carrying
            palm_up_n += carrying
            path = ctrl.path  # [E, N+1, 2], start = release point
            cross = _point_segment_distance(torso_xy, path[:, :-1], path[:, 1:]).amin(-1)
            idx = ctrl.path_index.clamp(1, path.shape[1] - 1)
            seg = path[all_ids, idx] - path[all_ids, idx - 1]
            seg_heading = torch.atan2(seg[:, 1], seg[:, 0])
            head = wrap(yaw_of(state.rigid_body_rot[:, anchor]) - seg_heading).abs()
            a = active.float()
            track_sum += cross * a
            track_max = torch.where(active, torch.maximum(track_max, cross), track_max)
            head_sum += head * a
            head_max = torch.where(active, torch.maximum(head_max, head), head_max)
            scored += a

            xy_hist.append(torso_xy.clone())
            if len(xy_hist) > window:
                speed = (xy_hist[-1] - xy_hist[-1 - window]).norm(dim=-1) / (window * dt)
                xy_hist.pop(0)
                s_active = (active & (t >= exp.velocity_window_s)).float()
                speed_sum += speed * s_active
                speed_err_sum += (speed - speed_cmd).abs() * s_active
                speed_n += s_active

            if step % progress_every == 0:
                print(
                    f"[carry-eval] t={t:5.1f}s  dropped {int(dropped.sum())}/{num_envs}  "
                    f"fell {int((num_falls > 0).sum())}  at goal "
                    f"{int((~goal_time.isnan()).sum())}  reset {int(env_reset.sum())}",
                    flush=True,
                )

    # ---- rows ---------------------------------------------------------------
    def val(x, digits=4):
        x = float(x)
        return "" if math.isnan(x) or math.isinf(x) else round(x, digits)

    rows = []
    for e, s in enumerate(specs):
        n = float(scored[e])
        rows.append(dict(
            env_id=e,
            shape=s.shape,
            size_m=s.size_a,  # cube edge | sphere radius | cylinder radius
            height_m=round(2 * s.half_height, 4),
            mass_kg=s.mass,
            mass_held_in_search=holds_in_search[e],
            cmd_speed_mps=s.speed,
            tracking_error_mean_m=val(track_sum[e] / n) if n else "",
            tracking_error_max_m=val(track_max[e]) if n else "",
            heading_error_mean_deg=val(math.degrees(head_sum[e] / n), 2) if n else "",
            heading_error_max_deg=val(math.degrees(head_max[e]), 2) if n else "",
            speed_mean_mps=val(speed_sum[e] / speed_n[e]) if speed_n[e] else "",
            speed_error_mean_mps=val(speed_err_sum[e] / speed_n[e]) if speed_n[e] else "",
            waypoints_reached=int(max_waypoint[e]),
            num_waypoints=len(exp.waypoints),
            reached_goal=bool(not math.isnan(float(goal_time[e]))),
            time_to_goal_s=val(goal_time[e], 2),
            fell=bool(num_falls[e] > 0 or env_reset[e]),
            num_falls=int(num_falls[e]),
            first_fall_s=val(first_fall[e], 2),
            object_dropped=bool(dropped[e]),
            drop_time_s=val(drop_time[e], 2),
            slip_max_m=val(slip_max[e]),
            palm_up_mean=val(palm_up_sum[e] / palm_up_n[e], 3) if palm_up_n[e] else "",
            env_reset=bool(env_reset[e]),
            scored_seconds=round(n * dt, 2),
        ))

    out = Path(exp.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        checkpoint=str(checkpoint), carry_s=carry_s, dt=dt,
        grasps={k: asdict(v) for k, v in grasps.items()},
        path_length_m=path_len, experiment=asdict(exp),
    )
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    # ---- summary ------------------------------------------------------------
    def summary(label, group):
        if not group:
            return
        k = len(group)
        tracked = [r for r in group if r["tracking_error_mean_m"] != ""]

        def mean(key):
            return sum(r[key] for r in tracked) / len(tracked) if tracked else float("nan")

        print(
            f"{label:18s} {k:4d}  drop {sum(r['object_dropped'] for r in group) / k:5.0%}  "
            f"fall {sum(r['fell'] for r in group) / k:5.0%}  "
            f"goal {sum(r['reached_goal'] for r in group) / k:5.0%}  "
            f"track {mean('tracking_error_mean_m'):.3f} m  "
            f"head {mean('heading_error_mean_deg'):5.1f} deg"
        )

    def bands(lo, hi):
        if hi - lo < 1e-9:
            return [(lo, hi)]
        edges = [lo + (hi - lo) * i / 3 for i in range(4)]
        return list(zip(edges, edges[1:]))

    print("\n=== object carry ===")
    summary("all", rows)
    for shape in exp.shapes:
        summary(f"shape={shape}", [r for r in rows if r["shape"] == shape])
    for a, b in bands(*exp.speed_mps):
        summary(f"speed {a:.2f}-{b:.2f}", [r for r in rows if a <= r["cmd_speed_mps"] <= b])
    for a, b in bands(*exp.mass_kg):
        summary(f"mass {a:.2f}-{b:.2f}", [r for r in rows if a <= r["mass_kg"] <= b])
    print(f"\n[carry-eval] wrote {out} (+ {out.with_suffix('.json').name})")
    if hasattr(sim, "shutdown"):
        sim.shutdown()


if __name__ == "__main__":
    main()
