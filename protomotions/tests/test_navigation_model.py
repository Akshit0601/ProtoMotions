# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The navigator student: warm start from a MaskedMimic checkpoint, reach of its
goal inputs, frozen statistics and the training step. Small random networks."""

import pytest
import torch
from tensordict import TensorDict

from protomotions.agents.common.config import (
    MLPLayerConfig,
    MLPWithConcatConfig,
    ModuleContainerConfig,
    ModuleOperationForwardConfig,
    ObsProcessorConfig,
)
from protomotions.agents.supervised.expert_utils import get_expert_actor_in_keys
from protomotions.agents.supervised.masked_mimic_config import (
    MaskedMimicModelConfig,
    MaskedMimicSupervisedAgentConfig,
    MaskedMimicVAEConfig,
    VAENoiseType,
)
from protomotions.agents.supervised.masked_mimic_model import MaskedMimicModel
from protomotions.agents.supervised.navigator_model import (
    NavigatorModel,
    NavigatorModelConfig,
)
from protomotions.agents.utils.checkpoint import prepare_model_state_dict
from protomotions.agents.utils.normalization import (
    materialize_lazy_running_stats_from_state_dict,
)

GOAL = "goal"


def _mlp(keys, output, size):
    return MLPWithConcatConfig(
        in_keys=keys,
        out_keys=[output],
        num_out=size,
        layers=[MLPLayerConfig(units=16, activation="silu")],
    )


def _norm(key, output):
    return ObsProcessorConfig(
        in_keys=[key],
        out_keys=[output],
        normalize_obs=True,
        norm_clamp_value=5.0,
        module_operations=[ModuleOperationForwardConfig()],
    )


def _parts():
    prior = ModuleContainerConfig(
        in_keys=["state", GOAL],
        out_keys=["prior_mu", "prior_logvar", "condition"],
        models=[
            _norm(GOAL, "goal_norm"),
            _mlp(["state", "goal_norm"], "condition", 8),
            _mlp(["condition"], "prior_mu", 4),
            _mlp(["condition"], "prior_logvar", 4),
        ],
    )
    trunk = ModuleContainerConfig(
        in_keys=["state", "condition", "vae_latent"],
        out_keys=["actor_trunk_out", "side_output"],
        models=[
            _mlp(["state", "condition", "vae_latent"], "actor_trunk_out", 3),
            _mlp(["condition"], "side_output", 2),
        ],
    )
    encoder = ModuleContainerConfig(
        in_keys=["secret"],
        out_keys=["encoder_mu", "encoder_logvar"],
        models=[
            _norm("secret", "secret_norm"),
            _mlp(["secret_norm"], "encoder_mu", 4),
            _mlp(["secret_norm"], "encoder_logvar", 4),
        ],
    )
    return prior, trunk, encoder


def _obs(n=6, goal_scale=1.0):
    generator = torch.Generator().manual_seed(0)
    return TensorDict(
        {
            "state": torch.randn(n, 5, generator=generator),
            GOAL: goal_scale * torch.rand(n, 2, generator=generator),
        },
        batch_size=n,
    )


@pytest.fixture
def pair():
    """A MaskedMimic 'Metatron' and the navigator loaded from its checkpoint."""
    prior, trunk, encoder = _parts()
    vae = dict(vae_latent_dim=4, vae_noise_type=VAENoiseType.ZEROS)
    source = MaskedMimicModel(
        MaskedMimicModelConfig(
            prior=prior, trunk=trunk, encoder=encoder, vae=MaskedMimicVAEConfig(**vae)
        )
    )
    source.reset_rollout_context(num_envs=6, device="cpu")
    source.eval()
    full = _obs()
    full["secret"] = torch.randn(6, 7)
    source(full)
    student = NavigatorModel(
        NavigatorModelConfig(
            prior=prior,
            trunk=trunk,
            vae=MaskedMimicVAEConfig(kld_schedule=None, **vae),
            long_range_keys=(GOAL,),
        )
    )
    student.reset_rollout_context(num_envs=6, device="cpu")
    student.materialize(_obs())
    state = prepare_model_state_dict(student, source.state_dict())
    materialize_lazy_running_stats_from_state_dict(student, state)
    student.load_state_dict(state)
    return source, student


def test_warm_started_student_reproduces_the_source_action(pair):
    source, student = pair
    assert not any(key.startswith("_encoder") for key in student.state_dict())
    student.train()
    expected = source.forward_deployable(_obs())["action"]
    torch.testing.assert_close(student(_obs())["action"], expected)
    torch.testing.assert_close(student.forward_deployable(_obs())["action"], expected)


def test_a_far_goal_is_clipped_for_metatron_but_not_for_the_student(pair):
    source, student = pair
    near, far = _obs(), _obs()
    near[GOAL], far[GOAL] = torch.full((6, 2), 10.0), torch.full((6, 2), 20.0)
    same = source.forward_deployable(near.clone())["action"]
    torch.testing.assert_close(same, source.forward_deployable(far.clone())["action"])
    difference = student(near)["action"] - student(far)["action"]
    assert difference.abs().max() > 1e-4


def test_training_reaches_every_parameter_and_keeps_the_statistics(pair):
    _, student = pair
    student.train()
    before = {k: v.clone() for k, v in student.state_dict().items() if "norm." in k}
    assert before
    batch = student(_obs())
    batch["previous_target_policy_action"] = torch.zeros(6, 3)
    batch["previous_target_valid"] = torch.ones(6, dtype=torch.bool)
    action_loss = batch["action"].square().mean()
    loss, _ = student.compute_model_loss(batch, current_epoch=0, zero_loss=action_loss)
    (action_loss + loss).backward()
    assert all(p.grad is not None for p in student.parameters())  # DDP needs this
    for key, value in before.items():
        torch.testing.assert_close(student.state_dict()[key], value)


def test_a_masked_mimic_expert_is_read_through_its_deployable_inputs():
    prior, trunk, encoder = _parts()
    agent = MaskedMimicSupervisedAgentConfig(
        model=MaskedMimicModelConfig(prior=prior, trunk=trunk, encoder=encoder),
        batch_size=1,
        training_max_steps=1,
    )
    assert get_expert_actor_in_keys(agent) == ["state", GOAL]


def test_unknown_long_range_key_is_refused():
    prior, trunk, _ = _parts()
    with pytest.raises(ValueError, match="nothing"):
        NavigatorModel(
            NavigatorModelConfig(prior=prior, trunk=trunk, long_range_keys=("nothing",))
        )
