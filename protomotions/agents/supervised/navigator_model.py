# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The navigator student: Metatron's deployable path, fine-tuned end to end.

A MaskedMimic policy trains a privileged posterior beside its prior. The
navigator has no privileged information to encode: a frozen teacher labels the
action, so prior -> latent -> decoder is trained directly on that label, and
what is trained is what is deployed. A Metatron checkpoint warm-starts it; the
checkpoint's ``_encoder`` is dropped on load.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tensordict import TensorDict

from protomotions.agents.base_agent.model import BaseModel
from protomotions.agents.common.common import NormObsBase
from protomotions.agents.common.latent import LATENT_KEY, VAE_NOISE_KEY
from protomotions.agents.common.supervision import SupervisionLossConfig
from protomotions.agents.supervised.agent import SupervisedAgent
from protomotions.agents.supervised.config import SupervisedAgentConfig
from protomotions.agents.supervised.masked_mimic_config import (
    MaskedMimicModelConfig,
    MaskedMimicVAEConfig,
    TemporalLossConfig,
    VAENoiseType,
)
from protomotions.agents.supervised.masked_mimic_model import MaskedMimicModel

# The student's own action, also in the episodes the teacher drives (there the
# rollout's "action" is the teacher's).
POLICY_ACTION_KEY = "policy_action"


def _mark_loaded(model, _incompatible):
    model.has_loaded_weights = True


class NavigatorModel(MaskedMimicModel):
    """``MaskedMimicModel`` without the encoder; ``forward`` is the deployed path."""

    def __init__(self, config):
        BaseModel.__init__(self, config)
        if config.vae.kld_schedule is not None:
            raise ValueError("NavigatorModel has no posterior: set kld_schedule=None")
        if config.vae.vae_noise_type is not VAENoiseType.ZEROS:
            raise ValueError("NavigatorModel is deterministic: use zero latent noise")
        for loss in config.temporal_losses:
            if {loss.key, loss.prediction_key} != {POLICY_ACTION_KEY}:
                raise ValueError(f"Temporal losses must be on {POLICY_ACTION_KEY!r}")
        self._encoder = None
        self._prior = self._build_submodule(config.prior)
        self._trunk = self._build_submodule(config.trunk)
        self.in_keys = self._external_in_keys(include_encoder=False)
        self.out_keys = ["action", POLICY_ACTION_KEY, VAE_NOISE_KEY]
        # Keep the pretrained input statistics. The released checkpoint has its
        # sample counts reset to 1, so a single update would replace them with
        # one batch's and undo the warm start.
        for module in self.modules():
            if isinstance(module, NormObsBase):
                module._freeze_running = True
        self._extend_range(config.long_range_keys)
        self.has_loaded_weights = False
        self.register_load_state_dict_post_hook(_mark_loaded)

    def _extend_range(self, keys):
        """Let the inputs ``keys`` reach past Metatron's normaliser clamp.

        It clips at 5 standard deviations of dense motion targets: a waypoint
        further than about 1.4 m ahead or 1 m to the side looks 1.4 m / 1 m away.
        In-range values are unchanged, so the warm start still is Metatron.
        """
        left = set(keys)
        for module in self._prior.modules():
            in_keys = getattr(module, "in_keys", None)
            norm = getattr(getattr(module, "norm", None), "running_obs_norm", None)
            if norm is not None and in_keys and set(in_keys) <= set(keys):
                norm.soft_clamp = True
                left -= set(in_keys)
        if left:
            raise ValueError(f"No normalised prior input reads {sorted(left)}")

    def discarded_checkpoint_modules(self) -> tuple[str, ...]:
        return ("_encoder",)

    def forward(self, tensordict: TensorDict, log_internals: bool = False) -> TensorDict:
        tensordict = self._forward_prior(tensordict, log_internals=log_internals)
        action = self._decode(tensordict, tensordict[LATENT_KEY], log_internals)
        tensordict["action"] = action
        tensordict[POLICY_ACTION_KEY] = action
        return tensordict

    def forward_deployable(self, tensordict: TensorDict) -> TensorDict:
        return self(tensordict)

    def compute_model_loss(self, tensordict, current_epoch, zero_loss, log_prefix="model"):
        loss, log_dict = super().compute_model_loss(
            tensordict, current_epoch=current_epoch, zero_loss=zero_loss, log_prefix=log_prefix
        )
        # Side outputs no loss reads: DDP refuses parameters without a gradient.
        for key in (*self._prior.out_keys, *self._trunk.out_keys):
            loss = loss + 0.0 * tensordict[key].sum()
        return loss, log_dict


@dataclass
class NavigatorModelConfig(MaskedMimicModelConfig):
    _target_: str = "protomotions.agents.supervised.navigator_model.NavigatorModel"
    vae: MaskedMimicVAEConfig = field(
        default_factory=lambda: MaskedMimicVAEConfig(
            kld_schedule=None, vae_noise_type=VAENoiseType.ZEROS
        )
    )
    # Goal and box inputs that must stay readable across the whole arena.
    long_range_keys: tuple[str, ...] = (
        "fk_masked_mimic_target_poses",
        "masked_mimic_target_times",
        "scene_box_corners",
    )
    temporal_losses: list[TemporalLossConfig] = field(
        default_factory=lambda: [TemporalLossConfig(POLICY_ACTION_KEY, 0.02)]
    )


@dataclass
class NavigatorAgentConfig(SupervisedAgentConfig):
    _target_: str = "protomotions.agents.supervised.navigator_model.NavigatorAgent"
    model: NavigatorModelConfig = field(default_factory=NavigatorModelConfig)
    loss: SupervisionLossConfig = field(
        default_factory=lambda: SupervisionLossConfig(
            prediction_key="action", target_key="expert_actions", log_prefix="navigator"
        )
    )


class NavigatorAgent(SupervisedAgent):
    """Logs every ``nav/*`` metric by who drove the episode, so a teacher that
    fails in training shows up next to the student's numbers."""

    def _before_fit(self):
        super()._before_fit()
        models = [m for m in self.model.modules() if isinstance(m, NavigatorModel)]
        if not all(m.has_loaded_weights for m in models):
            raise ValueError(
                "The navigator is a fine-tune with frozen input normalisers: pass "
                "--checkpoint (Metatron's, or an earlier navigator's)"
            )

    def post_env_step_modifications(self, dones, terminated, extras):
        if self.expert_model is not None:
            teacher = self._expert_episode_mask  # still this step's: resampled below
            for key in [key for key in extras if key.startswith("nav/")]:
                value = extras.pop(key)
                for name, rows in (("student", ~teacher), ("teacher", teacher)):
                    if rows.any():
                        extras[f"nav_{name}/{key[4:]}"] = value[rows].float().mean()
        return super().post_env_step_modifications(dones, terminated, extras)
