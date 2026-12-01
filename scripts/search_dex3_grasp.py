#!/usr/bin/env python3
"""Search a right-hand Dex3 grasp per object shape and save the one that holds.

Robot: G1 + Dex3-1 hands (protomotions/data/assets/mjcf/g1_dex3.xml) with the
gains of ``G1Dex3RobotConfig`` (body: g1 motors; fingers: kp 0.5 / thumb root
2.0), Newton + MuJoCo-Warp at the same settings as the simulator (1000 Hz
physics, 50 Hz control, geom margin/gap 0.01). The base is fixed in the air:
this searches the hand, not the balance.

Each world is one candidate x one test mass:
  - right arm in a carry pose (forearm forward), wrist roll from WRIST_ROLLS
  - object (fixed size per shape) in the palm frame at a sampled offset,
    aligned with the palm (cylinder axis = palm z, parallel to the finger
    joint axes, so the fingers wrap it)
  - finger targets = CLOSURE x the calibrated Dex3 closed pose
    (deployment/native/examples/dex3_hand_control.py), clipped to the limits
Protocol: fingers open, object pinned in place; fingers close over
``close_s`` (object still pinned); release; hold ``hold_s``; then shake the
arm (shoulder/elbow sinusoids) with an amplitude ramping up to
``shake_rad`` over ``shake_s``. Drift = how far the object moved in the palm
frame from its pose at release. A world fails when the drift exceeds
``--hold-drift``; it then records the peak palm acceleration it survived.
A candidate holds a mass when it does not fail during the static hold and
survives at least ``--walk-accel`` (m/s^2; walking puts ~3-5 m/s^2 on the
hand).

Output (``--out``, JSON): per shape the chosen candidate (holds the most test
masses, then the smallest drift at the heaviest), with the full right arm +
right hand joint configuration (targets and the settled values), the object
pose in the palm frame, and the per-mass results; a CSV of every candidate
next to it.

  python scripts/search_dex3_grasp.py                      # all shapes
  python scripts/search_dex3_grasp.py --shapes sphere --masses 0.2,1.0
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MJCF = os.path.join(ROOT, "protomotions/data/assets/mjcf/g1_dex3.xml")

# Fixed object sizes (m). cylinder: radius, height.
SHAPES = {
    "cube": {"edge": 0.10},
    "sphere": {"radius": 0.06},
    "cylinder": {"radius": 0.05, "height": 0.15},
}

# Right arm carry pose: arm raised forward, hand in front of the chest, clear
# of the body (shoulder pitch 0 / elbow 1.4 put the palm at thigh level and the
# object got wedged against the leg). (shoulder pitch, elbow) candidates:
ARM_POSES = ((-0.6, 1.0), (-0.8, 0.9))
ARM_FIXED = {
    "right_shoulder_roll_joint": -0.15,
    "right_shoulder_yaw_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}
# right_wrist_roll_joint: 1.57 turns the palm up in these poses (limit 1.97).
WRIST_ROLLS = (1.17, 1.57, 1.95)

# Calibrated Dex3 closed pose, right hand (thumb 0-2, then the two fingers).
CLOSED = {
    "right_hand_thumb_0_joint": 0.0,
    "right_hand_thumb_1_joint": -0.65,
    "right_hand_thumb_2_joint": -1.55,
    "right_hand_middle_0_joint": 0.785,
    "right_hand_middle_1_joint": 0.875,
    "right_hand_index_0_joint": 0.785,
    "right_hand_index_1_joint": 0.875,
}
CLOSURES = (1.0, 1.2, 1.4)  # weaker closures (0.6, 0.9) never held
# Object centre in the palm frame: x along the fingers, y = palm side (the
# fingers curl toward +y), z across the hand.
OFFSET_X = (0.06, 0.09)
GAP_Y = (0.01, 0.025)  # added to the object's half-extent along y
OFFSET_Z = (-0.015,)

PALM = "right_hand_palm_link"
FPS, CONTROL_HZ = 1000, 50


def half_y(shape):
    size = SHAPES[shape]
    return size["edge"] / 2 if shape == "cube" else size["radius"]


def mjcf_hinges(path):
    """Hinge joint names (with their ranges) in MJCF order."""
    joints = {}
    for joint in ET.parse(path).getroot().iter("joint"):
        if joint.get("type", "hinge") == "hinge" and joint.get("name"):
            low, high = (float(v) for v in joint.get("range", "-1e9 1e9").split())
            joints[joint.get("name")] = (low, high)
    return joints


def control_info(name):
    from protomotions.robot_configs.g1_dex3 import control_overrides

    for pattern, info in control_overrides().items():
        if re.fullmatch(pattern, name):
            return info
    raise KeyError(f"no gains for {name}")


def candidates():
    keys = ("shoulder_pitch", "elbow", "wrist_roll", "closure", "offset_x", "gap_y", "offset_z")
    return [
        dict(zip(keys, (sp, el) + rest))
        for (sp, el), *rest in itertools.product(
            ARM_POSES, WRIST_ROLLS, CLOSURES, OFFSET_X, GAP_Y, OFFSET_Z
        )
        for rest in [tuple(rest)]
    ]


def run_shape(shape, masses, args):
    import torch
    import warp as wp
    import newton
    from newton import JointTargetMode
    from protomotions.robot_configs.g1 import DEFAULT_JOINT_POS
    from protomotions.simulator.newton.joint_mapping import builder_joint_mapping
    from protomotions.utils.rotations import quat_rotate

    hinges = mjcf_hinges(MJCF)
    names = list(hinges)
    cands = candidates()
    trials = [(c, m) for c in cands for m in masses]
    num_worlds = len(trials)

    # ---- robot blueprint (fixed base, in the air) ----
    robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(robot)
    robot.default_joint_cfg = newton.ModelBuilder.JointDofConfig()
    robot.default_shape_cfg.mu = 1.0
    robot.add_mjcf(
        MJCF,
        xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()),
        ignore_names=["floor", "ground"],
        collapse_fixed_joints=False,
        floating=False,
        enable_self_collisions=False,
    )
    _, dof_index = builder_joint_mapping(robot, names)
    for name in names:
        info = control_info(name)
        i = dof_index[name]
        robot.joint_target_ke[i] = info.require("stiffness")
        robot.joint_target_kd[i] = info.require("damping")
        robot.joint_target_mode[i] = int(JointTargetMode.POSITION)
        if info.armature is not None:
            robot.joint_armature[i] = info.armature
        if info.effort_limit is not None:
            robot.joint_effort_limit[i] = info.effort_limit
    robot.approximate_meshes("convex_hull")
    if robot.joint_coord_count != robot.joint_dof_count:
        raise RuntimeError("expected a fixed-base, hinge-only robot")
    robot_dofs = robot.joint_dof_count
    robot_bodies = robot.body_count
    palm_local = next(
        i for i, label in enumerate(robot.body_label) if str(label).split("/")[-1] == PALM
    )

    # ---- worlds: robot + this world's object ----
    size = SHAPES[shape]
    builder = newton.ModelBuilder()
    for cand, mass in trials:
        builder.begin_world()
        builder.add_builder(robot)
        if shape == "cube":
            volume = size["edge"] ** 3
        elif shape == "sphere":
            volume = 4 / 3 * math.pi * size["radius"] ** 3
        else:
            volume = math.pi * size["radius"] ** 2 * size["height"]
        cfg = newton.ModelBuilder.ShapeConfig(density=mass / volume, mu=1.0)
        body = builder.add_body(
            xform=wp.transform((0.0, 2.0, 0.5), wp.quat_identity()), label="object"
        )
        if shape == "cube":
            h = size["edge"] / 2
            builder.add_shape_box(body=body, hx=h, hy=h, hz=h, cfg=cfg)
        elif shape == "sphere":
            builder.add_shape_sphere(body=body, radius=size["radius"], cfg=cfg)
        else:
            builder.add_shape_cylinder(
                body=body, radius=size["radius"], half_height=size["height"] / 2, cfg=cfg
            )
        builder.end_world()
    builder.add_ground_plane()
    model = builder.finalize()
    model.set_gravity((0.0, 0.0, -9.81))

    solver = newton.solvers.SolverMuJoCo(
        model, solver="newton", integrator="implicitfast", njmax=450, nconmax=300,
        iterations=100, ls_iterations=50, ls_parallel=True, impratio=10.0,
        cone="pyramidal", ccd_iterations=200,
    )
    wp.to_torch(solver.mjw_model.geom_margin)[:] = 0.01
    wp.to_torch(solver.mjw_model.geom_gap)[:] = 0.01
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    contacts = model.contacts()
    device = wp.to_torch(state_0.joint_q).device

    q_stride, qd_stride = robot_dofs + 7, robot_dofs + 6
    b_stride = robot_bodies + 1

    def q_view(state):
        return wp.to_torch(state.joint_q).view(num_worlds, q_stride)

    def qd_view(state):
        return wp.to_torch(state.joint_qd).view(num_worlds, qd_stride)

    def body_view(state):
        return wp.to_torch(state.body_q).view(num_worlds, b_stride, 7)

    # Per-DOF (the object's free joint included): robot slice of each world.
    targets = wp.to_torch(control.joint_target_pos).view(num_worlds, qd_stride)[
        :, :robot_dofs
    ]

    # ---- per-world joint configurations ----
    def clip(name, value):
        low, high = hinges[name]
        return min(max(value, low), high)

    open_pose = torch.zeros(num_worlds, robot_dofs, device=device)
    closed_pose = torch.zeros(num_worlds, robot_dofs, device=device)
    for name in names:
        default = 0.0
        for pattern, value in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                default = value
        open_pose[:, dof_index[name]] = default
    for name, value in ARM_FIXED.items():
        open_pose[:, dof_index[name]] = value
    for key, name in (
        ("shoulder_pitch", "right_shoulder_pitch_joint"),
        ("elbow", "right_elbow_joint"),
        ("wrist_roll", "right_wrist_roll_joint"),
    ):
        values = torch.tensor([c[key] for c, _ in trials], device=device)
        open_pose[:, dof_index[name]] = values
    closed_pose[:] = open_pose
    closure = torch.tensor([c["closure"] for c, _ in trials], device=device)
    for name, value in CLOSED.items():
        low, high = hinges[name]
        closed_pose[:, dof_index[name]] = (closure * value).clamp(low, high)
    obj_mass = torch.tensor([m for _, m in trials], device=device)

    # Object pose in the palm frame.
    rel_pos = torch.tensor(
        [[c["offset_x"], half_y(shape) + c["gap_y"], c["offset_z"]] for c, _ in trials],
        device=device,
    )

    for state in (state_0, state_1):
        q_view(state)[:, :robot_dofs] = open_pose
        qd_view(state)[:] = 0.0
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    targets[:] = open_pose

    def pin_object():
        """Object at its palm-frame pose, at rest (both states)."""
        body = body_view(state_0)
        palm_pos, palm_rot = body[:, palm_local, :3], body[:, palm_local, 3:]
        pos = palm_pos + quat_rotate(palm_rot, rel_pos, True)
        for state in (state_0, state_1):
            q = q_view(state)
            q[:, robot_dofs : robot_dofs + 3] = pos
            q[:, robot_dofs + 3 :] = palm_rot
            qd_view(state)[:, robot_dofs:] = 0.0
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    def object_in_palm():
        body = body_view(state_0)
        palm_pos, palm_rot = body[:, palm_local, :3], body[:, palm_local, 3:]
        inv = palm_rot.clone()
        inv[:, :3] = -inv[:, :3]
        return quat_rotate(inv, body[:, robot_bodies, :3] - palm_pos, True)

    decimation = FPS // CONTROL_HZ
    sim_dt = 1.0 / FPS
    dt = 1.0 / CONTROL_HZ

    def step():
        nonlocal state_0, state_1
        for _ in range(decimation):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

    settle_steps = round(args.settle_s / dt)
    close_steps = round(args.close_s / dt)
    hold_steps = round(args.hold_s / dt)
    shake_steps = round(args.shake_s / dt)
    shoulder = dof_index["right_shoulder_pitch_joint"]
    shoulder_roll = dof_index["right_shoulder_roll_joint"]
    elbow = dof_index["right_elbow_joint"]

    start = time.time()
    # 1. arm to the carry pose, fingers open, object pinned
    for _ in range(settle_steps):
        targets[:] = open_pose
        pin_object()
        step()
    # 2. close the fingers (object pinned)
    for k in range(close_steps):
        a = min(1.0, (k + 1) / (0.6 * close_steps))
        targets[:] = open_pose + a * (closed_pose - open_pose)
        pin_object()
        step()
    # 3. release, hold, shake
    ref = object_in_palm()
    max_drift = torch.zeros(num_worlds, device=device)
    hold_drift = torch.zeros(num_worlds, device=device)
    failed = torch.zeros(num_worlds, dtype=torch.bool, device=device)
    peak_accel = torch.zeros(num_worlds, device=device)  # palm, while shaking
    survived_accel = torch.full((num_worlds,), float("nan"), device=device)
    palm_hist = []
    track_err = torch.zeros(num_worlds, device=device)  # arm vs its shake targets
    track_n = 0
    for k in range(hold_steps + shake_steps):
        targets[:] = closed_pose
        if k >= hold_steps:
            t = (k - hold_steps) * dt
            w = 2 * math.pi * args.shake_hz
            amp = args.shake_rad * min(1.0, t / (0.8 * args.shake_s))
            targets[:, shoulder] += amp * math.sin(w * t)
            targets[:, elbow] += 0.6 * amp * math.sin(w * t + 1.0)
            targets[:, shoulder_roll] += 0.4 * amp * math.sin(0.5 * w * t)
        step()
        if k >= hold_steps:
            q = q_view(state_0)
            track_err += (q[:, shoulder] - targets[:, shoulder]).abs() + (
                q[:, elbow] - targets[:, elbow]
            ).abs()
            track_n += 1
        drift = (object_in_palm() - ref).norm(dim=-1)
        drift = torch.nan_to_num(drift, nan=10.0)
        max_drift = torch.maximum(max_drift, drift)
        palm_hist.append(body_view(state_0)[:, palm_local, :3].clone())
        if len(palm_hist) > 3:
            palm_hist.pop(0)
        if k >= hold_steps and len(palm_hist) == 3:
            accel = (palm_hist[2] - 2 * palm_hist[1] + palm_hist[0]).norm(dim=-1) / dt**2
            peak_accel = torch.where(failed, peak_accel, torch.maximum(peak_accel, accel))
        newly = ~failed & (drift > args.hold_drift)
        survived_accel = torch.where(newly, peak_accel, survived_accel)
        failed |= newly
        if k == hold_steps - 1:
            hold_drift = max_drift.clone()
    survived_accel = torch.where(failed, survived_accel, peak_accel)
    track_err = track_err / max(track_n, 1)
    # A free arm lags its targets about equally in every world; one that lags
    # far more is pushing against something (object wedged on the body).
    blocked = track_err > args.block_factor * track_err.median()
    print(
        f"[{shape}] arm tracking error during shake: median "
        f"{float(track_err.median()):.3f} rad, {int(blocked.sum())} worlds blocked",
        flush=True,
    )
    final_drift = torch.nan_to_num((object_in_palm() - ref).norm(dim=-1), nan=10.0)
    settled = q_view(state_0)[:, :robot_dofs].clone()
    print(f"[{shape}] {num_worlds} worlds simulated in {time.time() - start:.0f}s", flush=True)

    # ---- results ----
    rows = []
    for w, (cand, mass) in enumerate(trials):
        rows.append(dict(
            shape=shape, mass_kg=mass, **cand,
            hold_drift_m=round(float(hold_drift[w]), 4),
            max_drift_m=round(float(max_drift[w]), 4),
            final_drift_m=round(float(final_drift[w]), 4),
            survived_accel_mps2=round(float(survived_accel[w]), 2),
            arm_track_err_rad=round(float(track_err[w]), 4),
            blocked=bool(blocked[w]),
            failed=bool(failed[w]),
            holds=bool(
                hold_drift[w] < args.hold_drift
                and survived_accel[w] >= args.walk_accel
                and not blocked[w]
            ),
        ))

    def key(c):
        return tuple(sorted(c.items()))

    by_cand = {}
    for row, (cand, _) in zip(rows, trials):
        by_cand.setdefault(key(cand), []).append(row)
    heaviest = max(masses)

    def score(group):
        held = sum(r["holds"] for r in group)
        static = sum(r["hold_drift_m"] < args.hold_drift for r in group)
        accel = sum(r["survived_accel_mps2"] for r in group) / len(group)
        return (held, static, accel)

    best_key = max(by_cand, key=lambda k: score(by_cand[k]))
    best_rows = by_cand[best_key]
    best = dict(best_key)
    w_best = next(
        w for w, (c, m) in enumerate(trials) if key(c) == best_key and m == heaviest
    )
    arm_hand = [
        n for n in names
        if n.startswith("right_") and any(s in n for s in ("shoulder", "elbow", "wrist", "hand"))
    ]
    obj_rel = (ref[w_best]).tolist()
    result = dict(
        shape=shape,
        size=SHAPES[shape],
        candidate=best,
        holds_masses_kg=[r["mass_kg"] for r in best_rows if r["holds"]],
        per_mass=[
            {k: r[k] for k in (
                "mass_kg", "hold_drift_m", "max_drift_m", "final_drift_m",
                "survived_accel_mps2", "blocked", "holds",
            )}
            for r in best_rows
        ],
        joint_targets={n: round(float(closed_pose[w_best, dof_index[n]]), 4) for n in arm_hand},
        joint_settled={n: round(float(settled[w_best, dof_index[n]]), 4) for n in arm_hand},
        object_in_palm={
            "frame": PALM,
            "position_m": [round(v, 4) for v in obj_rel],
            "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "note": "position at release; rotation = the palm's (aligned)",
        },
    )
    held = sum(r["holds"] for r in best_rows)
    print(
        f"[{shape}] best: {best} holds {held}/{len(masses)} masses "
        f"({result['holds_masses_kg']}); survived accel per mass "
        f"{[r['survived_accel_mps2'] for r in best_rows]} m/s^2; "
        f"{sum(any(r['holds'] for r in g) for g in by_cand.values())}/{len(by_cand)} "
        "candidates hold at least one mass",
        flush=True,
    )
    return result, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="cube,sphere,cylinder")
    ap.add_argument("--masses", default="0.2,0.5,1.0,2.0", help="test masses, kg")
    ap.add_argument("--settle-s", type=float, default=0.6)
    ap.add_argument("--close-s", type=float, default=0.8)
    ap.add_argument("--hold-s", type=float, default=0.8)
    ap.add_argument("--shake-s", type=float, default=3.0)
    ap.add_argument("--shake-hz", type=float, default=1.8)
    ap.add_argument("--shake-rad", type=float, default=0.25, help="final amplitude (ramped)")
    ap.add_argument("--walk-accel", type=float, default=4.0,
                    help="m/s^2 of palm acceleration a grasp must survive to hold")
    ap.add_argument("--block-factor", type=float, default=2.0,
                    help="arm tracking error above this x the median = blocked")
    ap.add_argument("--hold-drift", type=float, default=0.02, help="m, max drift to count as held")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/object_carry/dex3_grasp.json"))
    args = ap.parse_args()

    masses = [float(m) for m in args.masses.split(",")]
    shapes = [s for s in args.shapes.split(",") if s]
    for s in shapes:
        if s not in SHAPES:
            raise SystemExit(f"unknown shape {s}; choose from {list(SHAPES)}")
    results, all_rows = {}, []
    for shape in shapes:
        result, rows = run_shape(shape, masses, args)
        results[shape] = result
        all_rows += rows
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    existing = {}
    if os.path.exists(args.out):
        existing = json.load(open(args.out)).get("shapes", {})
    existing.update(results)
    meta = {k: getattr(args, k) for k in (
        "settle_s", "close_s", "hold_s", "shake_s", "shake_hz", "shake_rad", "hold_drift",
        "walk_accel", "block_factor",
    )}
    with open(args.out, "w") as f:
        json.dump(dict(robot="g1_dex3", hand="right", protocol=meta, masses_kg=masses,
                       shapes=existing), f, indent=1)
    table = os.path.splitext(args.out)[0] + "_candidates.csv"
    with open(table, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {args.out} and {table}")


if __name__ == "__main__":
    main()
