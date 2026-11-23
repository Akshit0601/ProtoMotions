# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPO that fine-tunes a MaskedMimic decoder on top of a frozen prior.

Differences from ``PPO``:
- ``create_model`` initialises only the critic: ``weight_init_trainable`` would
  overwrite the pretrained decoder.
- The actor optimiser sees only trainable parameters (the prior is frozen).
- For the first ``critic_warmup_epochs`` epochs only the critic is updated, so a
  randomly initialised value function cannot push the pretrained decoder around.
"""

from __future__ import annotations

import logging
from typing import Dict

import torch

from protomotions.agents.common.common import weight_init_trainable
from protomotions.agents.optimizer.factory import instantiate_optimizer
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.ppo.model import PPOModel
from protomotions.utils.hydra_replacement import get_class

log = logging.getLogger(__name__)


class MaskedMimicDecoderPPO(PPO):
    def create_model(self):
        ModelClass = get_class(self.config.model._target_)
        model: PPOModel = ModelClass(config=self.config.model)
        model._critic.apply(weight_init_trainable)
        return model

    def create_optimizers(self, model: PPOModel):
        actor_optimizer = instantiate_optimizer(
            self.config.model.actor_optimizer,
            model._actor,
            params=[p for p in model._actor.parameters() if p.requires_grad],
        )
        self.actor, self.actor_optimizer = self._setup_model_optimizer(
            model._actor, actor_optimizer
        )
        critic_optimizer = instantiate_optimizer(
            self.config.model.critic_optimizer, model._critic
        )
        self.critic, self.critic_optimizer = self._setup_model_optimizer(
            model._critic, critic_optimizer
        )
        if self.config.adaptive_lr.enabled:
            raise ValueError("adaptive_lr is not supported by MaskedMimicDecoderPPO")
        self._log_param_info(model)

    def _log_param_info(self, model):
        actor = model._actor
        total = sum(p.numel() for p in actor.parameters())
        trainable = sum(p.numel() for p in actor.parameters() if p.requires_grad)
        critic = sum(p.numel() for p in model._critic.parameters())
        log.info(
            "Actor params: %s trainable / %s total (%.1f%%); critic %s",
            f"{trainable:,}", f"{total:,}", 100.0 * trainable / max(total, 1),
            f"{critic:,}",
        )

    def perform_optimization_step(self, batch_dict, batch_idx) -> Dict:
        if self.current_epoch >= self.config.critic_warmup_epochs:
            return super().perform_optimization_step(batch_dict, batch_idx)
        log_dict = {}
        critic_loss, critic_log = self.critic_step(batch_dict)
        log_dict.update(critic_log)
        log_dict.update(
            self._step_optimizer(
                loss=critic_loss,
                model=self.critic,
                optimizer=self.critic_optimizer,
                model_name="critic",
            )
        )
        log_dict["actor/update_skipped"] = torch.tensor(1.0, device=self.device)
        log_dict["actor/critic_warmup"] = torch.tensor(1.0, device=self.device)
        return log_dict
