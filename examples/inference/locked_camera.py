"""Locked chase camera for the Newton viewer: the only camera control is O.

The camera sits at a fixed world-frame offset from the targeted robot
(behind it on -Y, slightly raised) and follows it every frame. Free camera
controls are disabled: mouse drag (orbit / picking), scroll zoom, WASD/QE/arrow
fly keys, and the viewer's own F (frame model) and H (toggle panel) keys, which
also stop clashing with inference keys of the same letters.
O (simulator key) still cycles the target robot.

Use it on its own (plain inference):
  python protomotions/inference_agent.py ... --inference-config examples/inference/locked_camera.py
or ``import`` it from another inference config and call ``install()`` at import
time (``masked_mimic_custom_mask.py`` and ``masked_mimic_steering_local.py`` do;
set LOCK_CAMERA=0 there to get the free camera back).

Tuning (env vars): CAM_DIST (m, default 4.0), CAM_HEIGHT (m above the root,
default 0.8), CAM_SMOOTH (0-1 per-frame follow factor, default 0.2; 1 = rigid).
"""

import os

import numpy as np

_installed = False


def install():
    """Patch the Newton viewer and simulator classes (before they are built)."""
    global _installed
    if _installed:
        return
    _installed = True

    import warp as wp
    from newton._src.viewer.viewer_gl import ViewerGL

    from protomotions.simulator.newton.simulator import NewtonSimulator

    dist = float(os.environ.get("CAM_DIST", 4.0))
    height = float(os.environ.get("CAM_HEIGHT", 0.8))
    smooth = min(1.0, max(0.01, float(os.environ.get("CAM_SMOOTH", 0.2))))
    offset = np.array([0.0, -dist, height])

    # ---- viewer: no free camera ------------------------------------------
    ViewerGL._update_camera = lambda self, dt: None  # WASD / QE / arrows
    ViewerGL.on_mouse_drag = lambda self, *a, **k: None  # orbit + picking
    ViewerGL.on_mouse_scroll = lambda self, *a, **k: None  # zoom
    original_key_press = ViewerGL.on_key_press

    def on_key_press(self, symbol, modifiers):
        import pyglet

        if symbol in (pyglet.window.key.F, pyglet.window.key.H):
            return  # frame-model / panel toggle
        return original_key_press(self, symbol, modifiers)

    ViewerGL.on_key_press = on_key_press

    # ---- simulator: chase the targeted robot ------------------------------
    def target_position(sim):
        env = sim._camera_target["env"]
        if sim._camera_target["element"] == 0:
            pos = sim._get_simulator_root_state([env]).root_pos.flatten().cpu().numpy()
        else:
            obj = sim._camera_target["element"] - 1
            pos = sim._get_simulator_object_root_state(env).root_pos[obj].flatten().cpu().numpy()
        # The viewer draws each world shifted by a display-only grid offset.
        offsets = getattr(sim.viewer, "world_offsets", None)
        if offsets is not None and env < offsets.shape[0]:
            pos = pos + np.asarray(offsets.numpy()[env], dtype=pos.dtype)
        return pos

    def place(sim, focus):
        cam = focus + offset
        look = focus + np.array([0.0, 0.0, 0.2]) - cam
        look /= np.linalg.norm(look)
        pitch = np.rad2deg(np.arcsin(look[2]))
        yaw = np.rad2deg(np.arctan2(look[1], look[0]))
        sim.viewer.set_camera(wp.vec3(cam.tolist()), pitch, yaw)

    def locked_init_camera(self):
        self._locked_focus = target_position(self)
        self._locked_key = dict(self._camera_target)
        place(self, self._locked_focus)
        self._cam_prev_char_pos = self._locked_focus

    def locked_update_camera(self):
        pos = target_position(self)
        if self._locked_key != self._camera_target:  # switched robot: snap
            self._locked_key = dict(self._camera_target)
            self._locked_focus = pos
        else:
            self._locked_focus = self._locked_focus + smooth * (pos - self._locked_focus)
        place(self, self._locked_focus)
        self._cam_prev_char_pos = self._locked_focus

    NewtonSimulator._init_camera = locked_init_camera
    NewtonSimulator._update_camera = locked_update_camera


def apply_inference_overrides(configs, args) -> None:
    """Standalone use: no config change, the camera patch is the whole effect."""


install()
