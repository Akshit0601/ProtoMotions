#!/usr/bin/env python3
"""Render a logged G1 robot-state trajectory to mp4 offscreen with MuJoCo (no window).

Input: an .npz with ``root_pos`` [T,3], ``root_rot_xyzw`` [T,4], ``dof_pos`` [T,29]
and ``fps`` (as written by examples/inference/metatron_speed_ramp.py in headless
mode); optional ``body_pos`` [T,B,3] is used to check the joint order and
optional ``cmd_speed`` [T] is overlaid as text. Output: <input>.mp4 next to it.

  MUJOCO_GL=egl python scripts/render_state_log_mujoco.py output/renderings/<log>.npz \
      [--width 1280 --height 720 --distance 4.0]
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

MJCF = "protomotions/data/assets/mjcf/g1_holo_compat.xml"


def build_model(path):
    spec = mujoco.MjSpec.from_file(path)
    # The robot MJCF names a "floor" in its contact pairs; the simulator adds it.
    floor = spec.worldbody.add_geom()
    floor.name, floor.type, floor.size = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0.05]
    floor.material = ""
    tex = spec.add_texture()
    tex.name, tex.type, tex.builtin = "grid", mujoco.mjtTexture.mjTEXTURE_2D, mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1, tex.rgb2, tex.width, tex.height = [0.25, 0.3, 0.35], [0.15, 0.18, 0.2], 512, 512
    mat = spec.add_material()
    mat.name = "grid"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [1, 1]  # 1 m checker squares make speed visible
    mat.texuniform = True
    floor.material = "grid"
    light = spec.worldbody.add_light()
    light.pos, light.dir = [0, 0, 5], [0, 0, -1]
    if hasattr(mujoco, "mjtLightType"):
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    else:
        light.directional = True
    return spec.compile()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mjcf", default=MJCF)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--distance", type=float, default=4.0, help="camera distance (m)")
    ap.add_argument("--azimuth", type=float, default=None,
                    help="camera azimuth in world deg (default: side view of the overall travel direction)")
    ap.add_argument("--elevation", type=float, default=-15.0)
    args = ap.parse_args()

    log = np.load(args.log)
    root_pos, quat, dof = log["root_pos"], log["root_rot_xyzw"], log["dof_pos"]
    fps = int(log["fps"])
    model = build_model(args.mjcf)
    model.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
    model.vis.headlight.diffuse[:] = [0.6, 0.6, 0.6]
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    if dof.shape[1] != model.nq - 7:
        raise SystemExit(f"log has {dof.shape[1]} dofs, MJCF has {model.nq - 7}")
    data = mujoco.MjData(model)

    def set_frame(t):
        data.qpos[:3] = root_pos[t]
        data.qpos[3:7] = quat[t][[3, 0, 1, 2]]  # xyzw -> wxyz
        data.qpos[7:] = dof[t]
        mujoco.mj_kinematics(model, data)

    if "body_pos" in log.files:  # sanity check: same joint order as the simulator
        t = len(dof) // 2
        set_frame(t)
        n = min(log["body_pos"].shape[1], model.nbody - 1)
        err = np.abs(data.xpos[1 : n + 1] - log["body_pos"][t, :n]).max()
        print(f"FK check vs logged body positions: max error {err * 100:.2f} cm")
        if err > 0.05:
            print("WARNING: large FK mismatch; joint or body order may differ from the MJCF")

    renderer = mujoco.Renderer(model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    travel = root_pos[-1, :2] - root_pos[0, :2]
    azimuth = args.azimuth
    if azimuth is None:
        azimuth = np.degrees(np.arctan2(travel[1], travel[0])) + 90.0 if np.linalg.norm(travel) > 0.5 else 90.0
    cam.distance, cam.azimuth, cam.elevation = args.distance, azimuth, args.elevation

    import imageio.v2 as imageio  # bundled with moviepy

    out = args.out or os.path.splitext(args.log)[0] + ".mp4"
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=2)
    speed = np.linalg.norm(np.diff(root_pos[:, :2], axis=0), axis=1) * fps
    speed = np.convolve(np.r_[speed[:1], speed], np.ones(fps) / fps, mode="same")  # 1 s mean
    cmd = log["cmd_speed"] if "cmd_speed" in log.files else None
    waypoints = log["waypoints"] if "waypoints" in log.files else None
    set_frame(0)
    cam.lookat[:] = [root_pos[0, 0], root_pos[0, 1], 0.8]
    for _ in range(2):  # the first offscreen frame comes out without the floor; discard it
        renderer.update_scene(data, cam)
        renderer.render()
    try:
        for t in range(len(dof)):
            set_frame(t)
            cam.lookat[:] = [root_pos[t, 0], root_pos[t, 1], 0.8]
            renderer.update_scene(data, cam)
            if waypoints is not None:
                draw_waypoints(renderer.scene, waypoints)
            frame = renderer.render()
            if cmd is not None:
                frame = overlay(frame, f"cmd {cmd[t]:.2f} m/s   actual {speed[t]:.2f} m/s   t {t / fps:5.1f}s")
            writer.append_data(frame)
    finally:
        writer.close()
        renderer.close()
    print(f"wrote {out} ({len(dof)} frames, {len(dof) / fps:.1f}s at {fps} fps)")


def draw_waypoints(scene, waypoints):
    """Orange spheres at the logged waypoints [N,2] (ground XY), numbered by order."""
    for xy in waypoints:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.12, 0, 0]), np.array([xy[0], xy[1], 0.12]),
            np.eye(3).flatten(), np.array([1.0, 0.5, 0.1, 1.0], dtype=np.float32),
        )
        scene.ngeom += 1


def overlay(frame, text):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return frame
    img = Image.fromarray(frame)
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    ImageDraw.Draw(img).text((20, 20), text, fill=(255, 255, 255), font=font,
                             stroke_width=3, stroke_fill=(0, 0, 0))
    return np.asarray(img)


if __name__ == "__main__":
    main()
