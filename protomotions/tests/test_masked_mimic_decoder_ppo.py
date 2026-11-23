# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MaskedMimic decoder steering fine-tune (kernels + step-0 equivalence)."""

import math
import os
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from protomotions.envs.obs.masked_mimic_steering_inputs import (
    broadcast_constant,
    compute_steering_velocity_command,
    upright_local_goal,
)
from protomotions.envs.rewards.locomotion import (
    compute_foot_slip_penalty,
    compute_stand_still_penalty,
    compute_track_heading_rew,
    compute_track_lin_vel_xy_rew,
    compute_upright_orientation_penalty,
)
from protomotions.envs.terminations.locomotion import torso_fall
from protomotions.utils import rotations

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])


def _yaw_quat(yaw: float) -> torch.Tensor:
    return rotations.quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), True
    )


def test_track_lin_vel_peaks_at_command():
    vel = torch.tensor([[1.0, 0.0, 0.3]])
    on = compute_track_lin_vel_xy_rew(vel, torch.tensor([[1.0, 0.0]]), torch.tensor([1.0]))
    off = compute_track_lin_vel_xy_rew(vel, torch.tensor([[0.0, 1.0]]), torch.tensor([1.0]))
    assert torch.allclose(on, torch.ones(1))
    assert off.item() < 0.01


def test_track_heading_and_velocity_command_frame():
    face = torch.tensor([[0.0, 1.0]])  # world +Y
    assert compute_track_heading_rew(_yaw_quat(math.pi / 2), face).item() == pytest.approx(1.0, abs=1e-5)
    assert compute_track_heading_rew(IDENTITY, face).item() < 0.01
    # Robot facing +Y, command +Y at 0.8 m/s -> straight ahead in the heading frame.
    cmd = compute_steering_velocity_command(_yaw_quat(math.pi / 2), face, torch.tensor([0.8]))
    assert torch.allclose(cmd, torch.tensor([[0.8, 0.0]]), atol=1e-5)


def test_orientation_penalty_and_fall():
    assert compute_upright_orientation_penalty(IDENTITY).item() == pytest.approx(0.0, abs=1e-6)
    tilt = rotations.quat_from_angle_axis(torch.tensor([math.radians(70)]), torch.tensor([[1.0, 0.0, 0.0]]), True)
    pos = torch.zeros(1, 3, 3)
    pos[0, 1, 2] = 0.8  # anchor body 1, lowest body at 0
    progress = torch.tensor([10])
    assert not torso_fall(pos, IDENTITY, 1, progress).item()
    assert torso_fall(pos, tilt, 1, progress).item()
    low = pos.clone()
    low[0, 1, 2] = 0.3
    assert torso_fall(low, IDENTITY, 1, progress).item()
    assert not torso_fall(low, IDENTITY, 1, torch.tensor([2])).item()  # grace period


def test_foot_slip_only_in_contact_and_stand_still_gate():
    pos = torch.zeros(1, 3, 3)
    pos[0, 2, 2] = 0.2  # foot 2 in the air
    vel = torch.zeros(1, 3, 3)
    vel[0, 1, 0] = 1.0
    vel[0, 2, 0] = 1.0
    slip = compute_foot_slip_penalty(pos, vel, foot_ids=torch.tensor([1, 2]))
    assert slip.item() == pytest.approx(1.0)
    dq = torch.full((2, 4), 0.5)
    pen = compute_stand_still_penalty(dq, torch.tensor([0.0, 1.0]))
    assert pen.tolist() == [2.0, 0.0]


def test_upright_local_goal_layout():
    goal = upright_local_goal(num_bodies=6, conditionable_body_ids=[1, 3, 5], anchor_body_index=1, standing_height=0.8)
    poses = goal["poses"].view(1, 5, 3, 9)
    assert torch.allclose(poses[0, 1, 0, :3], torch.tensor([0.0, 0.0, 0.8]))
    assert poses[0, 1, 0, 3:].abs().sum() == 0  # rotation hidden at height slots
    assert poses[0, 0, 0, :3].abs().sum() == 0  # position hidden at the rotation slot
    assert poses[0, 0, 0, 3:].abs().sum() > 0  # identity rotation (tan-norm) visible
    assert poses[0, :, 1:].abs().sum() == 0  # other bodies hidden
    assert goal["frame_masks"].tolist() == [[1.0, 1.0, 1.0, 0.0, 0.0]]
    assert goal["times"].tolist() == [[0.0, 0.5, 1.0, 0.0, 0.0]]
    out = broadcast_constant(torch.zeros(4), value=goal["frame_masks"])
    assert out.shape == (4, 5)


STUDENT = Path(os.environ.get(
    "MM_STUDENT_CKPT",
    Path(__file__).resolve().parents[2] / "results/g1_mm_bones_steer/score_based.ckpt",
))


@pytest.mark.skipif(not STUDENT.exists(), reason="student checkpoint not available")
def test_step0_mean_equals_student_deployable_action():
    from protomotions.agents.common.config import PretrainedModelConfig
    from protomotions.agents.common.latent import VAE_NOISE_KEY
    from protomotions.agents.common.pretrained import load_pretrained_model_module
    from protomotions.agents.fine_tuning.masked_mimic_decoder.config import (
        MaskedMimicSteeringMuConfig,
    )
    from protomotions.agents.fine_tuning.masked_mimic_decoder.model import (
        MaskedMimicSteeringMu,
    )

    torch.manual_seed(0)
    mu = MaskedMimicSteeringMu(MaskedMimicSteeringMuConfig(student_checkpoint=str(STUDENT)))
    student = load_pretrained_model_module(
        PretrainedModelConfig(checkpoint_path=str(STUDENT), module_path="", freeze=True),
        device=torch.device("cpu"),
    )
    n = 8
    dims = {"fk_max_coords_obs": 45, "reduced_coords_obs": 64, "last_action": 29,
            "historical_proprioception": 5 * 139, "masked_mimic_local_target_poses": 225,
            "masked_mimic_local_target_masks": 50, "masked_mimic_local_target_times": 5,
            "masked_mimic_local_target_poses_masks": 5, "masked_mimic_velocity_command": 2,
            "masked_mimic_velocity_command_mask": 1, "steering_cmd": 5}
    obs = {k: torch.randn(n, d) for k, d in dims.items()}
    for k in ("masked_mimic_local_target_masks", "masked_mimic_local_target_poses_masks",
              "masked_mimic_velocity_command_mask"):
        obs[k] = (obs[k] > 0).float()
    obs["masked_mimic_local_target_poses_masks"][:, 0] = 1.0
    noise = torch.randn(n, mu.latent_dim)

    td = TensorDict({**obs, VAE_NOISE_KEY: noise.clone()}, batch_size=[n])
    ours = mu.eval()(td)["actor_trunk_out"]
    ref = student.eval().forward_deployable(
        TensorDict({**obs, VAE_NOISE_KEY: noise.clone()}, batch_size=[n])
    )["action"]
    assert torch.allclose(ours, ref, atol=1e-5), (ours - ref).abs().max()
    # The cached-latent path (PPO optimisation) gives the same mean.
    td2 = TensorDict({**obs, "mm_latent": td["mm_latent"]}, batch_size=[n])
    assert torch.allclose(mu(td2)["actor_trunk_out"], ours, atol=1e-6)
    # Command inputs have no effect at initialisation.
    obs["steering_cmd"] = torch.randn(n, 5) * 3
    td3 = TensorDict({**obs, "mm_latent": td["mm_latent"]}, batch_size=[n])
    assert torch.allclose(mu(td3)["actor_trunk_out"], ours, atol=1e-6)


def test_track_progress_zero_when_standing():
    from protomotions.envs.rewards.locomotion import compute_track_progress_rew

    d = torch.tensor([[1.0, 0.0]] * 3)
    v = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [2.0, 0.0, 0.0]])
    r = compute_track_progress_rew(v, d, torch.tensor([0.5, 0.5, 0.5]))
    assert torch.allclose(r, torch.tensor([0.0, 0.5, 1.0]))
    assert compute_track_progress_rew(v[1:2], d[:1], torch.tensor([0.0])).item() == 0.0
