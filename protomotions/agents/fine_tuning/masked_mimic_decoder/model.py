# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen MaskedMimic prior + trainable decoder as a PPO mean network.

``MaskedMimicSteeringMu`` is a drop-in ``PPOActorConfig.mu_model``:

    obs --> frozen prior (transformer) --> mu, logvar --> z = mu + sigma * eps
    [state | z | command] --> trainable trunk --> mean action

- eps is a per-episode rollout state (``vae_noise``), as in the student.
- z is written to ``latent_key`` so PPO stores it in the experience buffer; an
  optimisation forward that already carries it skips the transformer.
- The trunk is a copy of the student's trunk whose first Linear layer gets
  zero-initialised columns for ``command_keys``: at step 0 the mean action is
  exactly the student's deployable action.
- A frozen copy of the original trunk provides the stay-natural target
  (``compute_model_loss``).
"""

from __future__ import annotations

import copy
import logging

import torch
from torch import nn
from tensordict import TensorDict

from protomotions.agents.base_agent.model import (
    ProtoMotionsTensorDictModule,
    RolloutStateSpec,
)
from protomotions.agents.common.common import NormObsBase
from protomotions.agents.common.config import PretrainedModelConfig
from protomotions.agents.common.latent import VAE_LATENT_KEY, VAE_NOISE_KEY
from protomotions.agents.common.mlp import MLPWithConcat
from protomotions.agents.common.pretrained import (
    freeze_module,
    load_pretrained_model_module,
)
from protomotions.agents.supervised.masked_mimic_config import LatentGeometry

log = logging.getLogger(__name__)


def _freeze_normalizers(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, NormObsBase):
            child._freeze_running = True


def _final_mlp(trunk: nn.Module) -> MLPWithConcat:
    mlps = [m for m in trunk.models if isinstance(m, MLPWithConcat)]
    if len(mlps) != 1:
        raise ValueError(f"Expected exactly one MLPWithConcat in the trunk, got {len(mlps)}")
    return mlps[0]


class MaskedMimicSteeringMu(ProtoMotionsTensorDictModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        student = load_pretrained_model_module(
            PretrainedModelConfig(
                checkpoint_path=config.student_checkpoint, module_path="", freeze=True
            ),
            device=torch.device("cpu"),
        )
        vae = student.config.vae
        if vae.latent_geometry != LatentGeometry.GAUSSIAN:
            raise ValueError("Only Gaussian-latent students are supported")
        self.latent_dim = vae.vae_latent_dim
        self._noise_init = vae.vae_noise_type

        # Frozen prior. The student itself is not kept: it would be a child
        # module with its own (VAE) model loss.
        self.prior = student._prior
        freeze_module(self.prior)
        _freeze_normalizers(self.prior)

        # Frozen reference decoder (stay-natural target).
        self.trunk_ref = copy.deepcopy(student._trunk)
        freeze_module(self.trunk_ref)
        _freeze_normalizers(self.trunk_ref)

        # Trainable decoder with zero-initialised command columns.
        self.trunk = copy.deepcopy(student._trunk)
        for parameter in self.trunk.parameters():
            parameter.requires_grad = True
        _freeze_normalizers(self.trunk)
        self._extend_trunk_inputs(self.trunk, list(config.command_keys), config.command_dim)
        del student

        self.out_key = config.out_key
        self.latent_key = config.latent_key
        self.prior_in_keys = list(self.prior.in_keys)
        self.trunk_in_keys = [k for k in self.trunk.in_keys if k != VAE_LATENT_KEY]
        self.in_keys = list(
            dict.fromkeys(self.prior_in_keys + self.trunk_in_keys + list(config.command_keys))
        )
        self.out_keys = [self.out_key, self.latent_key]
        self.policy_var = float(torch.tensor(2.0 * config.policy_logstd).exp())

    def _extend_trunk_inputs(self, trunk: nn.Module, command_keys, command_dim: int) -> None:
        """Add ``command_keys`` to the trunk's MLP input with zero weights."""
        if command_dim <= 0:
            raise ValueError("command_dim must be positive")
        mlp = _final_mlp(trunk)
        first = mlp.mlp[0]
        if not isinstance(first, nn.Linear) or isinstance(
            first.weight, nn.parameter.UninitializedParameter
        ):
            raise ValueError("Trunk's first layer must be a materialised Linear")
        out_features, in_features = first.weight.shape  # lazy layers report in_features=0
        wide = nn.Linear(in_features + command_dim, out_features)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:, :in_features] = first.weight
            wide.bias.copy_(first.bias)
        mlp.mlp[0] = wide
        mlp.config = copy.deepcopy(mlp.config)
        mlp.config.in_keys = list(mlp.config.in_keys) + list(command_keys)
        mlp.in_keys = mlp.config.in_keys
        trunk.config = copy.deepcopy(trunk.config)
        trunk.config.in_keys = list(trunk.config.in_keys) + list(command_keys)
        trunk.in_keys = trunk.config.in_keys

    # ---- rollout state ---------------------------------------------------
    def rollout_state_specs(self):
        return {
            VAE_NOISE_KEY: RolloutStateSpec(
                shape=(self.latent_dim,), init=self._noise_init, dtype=torch.float32
            )
        }

    # ---- modes -----------------------------------------------------------
    def train(self, mode: bool = True):
        super().train(mode)
        # The frozen parts never leave eval (dropout off, stats frozen).
        self.prior.eval()
        self.trunk_ref.eval()
        return self

    # ---- forward ---------------------------------------------------------
    @torch.no_grad()
    def _prior_latent(self, td: TensorDict) -> torch.Tensor:
        self.read_rollout_state(td)
        sub = TensorDict({k: td[k] for k in self.prior_in_keys}, batch_size=td.batch_size)
        sub = self.prior(sub)
        mu, logvar = sub[self.prior.out_keys[0]], sub[self.prior.out_keys[1]]
        return mu + torch.exp(0.5 * logvar) * td[VAE_NOISE_KEY]

    def _run_trunk(self, trunk: nn.Module, td: TensorDict, z: torch.Tensor, keys):
        sub = TensorDict({k: td[k] for k in keys}, batch_size=td.batch_size)
        sub[VAE_LATENT_KEY] = z
        return trunk(sub)[trunk.out_keys[0]]

    def forward(self, tensordict: TensorDict, log_internals: bool = False) -> TensorDict:
        if self.latent_key in tensordict.keys():
            z = tensordict[self.latent_key]
        else:
            z = self._prior_latent(tensordict)
            tensordict[self.latent_key] = z
        keys = self.trunk_in_keys + list(self.config.command_keys)
        tensordict[self.out_key] = self._run_trunk(self.trunk, tensordict, z, keys)
        return tensordict

    @torch.no_grad()
    def reference_action(self, tensordict: TensorDict) -> torch.Tensor:
        """The student's original decoder output for the same state and z."""
        z = tensordict[self.latent_key]
        return self._run_trunk(self.trunk_ref, tensordict, z, self.trunk_in_keys)

    # ---- stay-natural loss -------------------------------------------------
    def natural_coef(self, epoch: int) -> float:
        c = self.config
        frac = min(1.0, max(0.0, epoch / max(1, c.natural_decay_epochs)))
        return c.natural_coef_start + frac * (c.natural_coef_end - c.natural_coef_start)

    def compute_model_loss(self, tensordict, current_epoch, zero_loss, log_prefix="model"):
        coef = self.natural_coef(current_epoch)
        if coef <= 0 or self.out_key not in tensordict.keys():
            return zero_loss * 0.0, {}
        ref = self.reference_action(tensordict)
        diff = tensordict[self.out_key] - ref
        kl = (diff.square().sum(dim=-1) / (2.0 * self.policy_var)).mean()
        return coef * kl, {
            f"{log_prefix}/natural_kl": kl.detach(),
            f"{log_prefix}/natural_coef": torch.tensor(coef, device=kl.device),
            f"{log_prefix}/natural_rms_rad": diff.detach().square().mean().sqrt(),
        }
