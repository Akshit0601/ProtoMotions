# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configs for PPO fine-tuning of a MaskedMimic decoder with a frozen prior."""

from dataclasses import dataclass, field
from typing import List

from protomotions.agents.ppo.config import PPOAgentConfig


@dataclass
class MaskedMimicSteeringMuConfig:
    """Mean network: frozen MaskedMimic prior -> latent z, trainable trunk (decoder).

    The student's prior and trunk are rebuilt from ``student_checkpoint`` (its
    ``resolved_configs.json`` must sit beside it). ``command_keys`` are appended
    to the trunk's MLP input with zero-initialised weights, so the mean action
    at initialisation equals the student's deployable action.
    """

    student_checkpoint: str = field(
        default="", metadata={"help": "MaskedMimic student checkpoint (.ckpt)."}
    )
    command_keys: List[str] = field(
        default_factory=lambda: ["steering_cmd"],
        metadata={"help": "Extra decoder inputs (zero-initialised columns)."},
    )
    command_dim: int = field(
        default=5, metadata={"help": "Total width of the command_keys inputs."}
    )
    latent_key: str = field(
        default="mm_latent",
        metadata={"help": "Output key caching the prior latent z for replay."},
    )
    out_key: str = field(
        default="actor_trunk_out", metadata={"help": "Mean-action output key."}
    )
    # Stay-natural loss: lam * mean_batch(sum_j (mu - mu_pretrained)^2 / (2 sigma^2)),
    # i.e. the KL to the frozen original decoder at the policy's fixed std.
    natural_coef_start: float = 0.05
    natural_coef_end: float = 0.005
    natural_decay_epochs: int = 2000
    policy_logstd: float = -2.3
    # Filled at construction from the student config (informational).
    in_keys: List[str] = field(default_factory=list)
    out_keys: List[str] = field(default_factory=list)
    _target_: str = (
        "protomotions.agents.fine_tuning.masked_mimic_decoder.model.MaskedMimicSteeringMu"
    )


@dataclass
class MaskedMimicDecoderPPOAgentConfig(PPOAgentConfig):
    """PPO with a frozen-prior MaskedMimic actor and a critic warm-up."""

    _target_: str = (
        "protomotions.agents.fine_tuning.masked_mimic_decoder.agent.MaskedMimicDecoderPPO"
    )
    critic_warmup_epochs: int = field(
        default=100,
        metadata={"help": "Epochs that update only the critic (actor frozen)."},
    )
