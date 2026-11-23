"""Reset robots into the robot's default standing pose instead of a motion-clip pose.

Every reset (start, R, after a fall or timeout) uses ``robot.default_dof_pos`` with
the root at ``default_root_height`` via BaseEnv.reset's ``force_default_mask``.
Import and call ``install()`` at import time of an inference config; STAND_START=0
disables it (clip-pose resets, the stock behaviour).
"""

import os

import torch

_installed = False


def install():
    global _installed
    if _installed or os.environ.get("STAND_START", "1") != "1":
        return
    from protomotions.envs.base_env.env import BaseEnv

    orig_reset = BaseEnv.reset

    def reset(self, env_ids=None, sample_flat=False, force_default_mask=None,
              disable_motion_resample=False):
        if env_ids is None:
            env_ids = self._all_env_ids()
        if len(env_ids) > 0:
            force_default_mask = torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
        return orig_reset(self, env_ids, sample_flat, force_default_mask,
                          disable_motion_resample)

    BaseEnv.reset = reset
    _installed = True
