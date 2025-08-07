import torch
import torch.nn as nn
from transformers import PatchTSTConfig, PatchTSTForPrediction
from stable_baselines3.common.policies import ActorCriticPolicy
from typing import Tuple
from src.config import *
import logging


class PredictorWithUncertainty(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patchtst_config = PatchTSTConfig(
            prediction_length=PREDICTION_LENGTH,
            context_length=CONTEXT_LENGTH,
            num_input_channels=INPUT_SIZE,
            patch_length=PATCH_LENGTH,
            stride=STRIDE,
            d_model=D_MODEL,
            num_encoder_layers=N_LAYERS,
            num_attention_heads=N_HEADS,
            dropout=DROPOUT,
            output_hidden_states=True,
        )
        self.base_model = PatchTSTForPrediction(self.patchtst_config)
        self.uncertainty_head = None

    def _initialize_head(self, features: torch.Tensor):
        in_dim = features.shape[-1]
        self.uncertainty_head = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, PREDICTION_LENGTH * 2),
        ).to(features.device)
        logging.info(
            f"Uncertainty head lazily initialized with input dimension {in_dim}."
        )
        # Use self.add_module to correctly register the head
        self.add_module("uncertainty_head", self.uncertainty_head)

    def forward(
        self, past_values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        outputs = self.base_model(past_values=past_values, output_hidden_states=True)
        prediction = outputs.prediction_outputs[..., TARGET_NODE_INDEX]
        last_hidden_state = outputs.hidden_states[-1]

        if last_hidden_state.dim() == 4:
            target_channel_hidden_state = last_hidden_state[:, :, TARGET_NODE_INDEX, :]
        else:
            target_channel_hidden_state = last_hidden_state

        history_summary_features = target_channel_hidden_state.mean(dim=1)

        # --- FINAL ROBUST FIX ---
        # The forward pass is now responsible for initializing the head if it doesn't exist.
        # This makes the model self-contained and predictable.
        if self.uncertainty_head is None:
            self._initialize_head(history_summary_features)
        # --- END OF FIX ---

        # Now we are guaranteed that the head exists.
        mu_log_var = self.uncertainty_head(history_summary_features)
        mu, log_var = torch.chunk(mu_log_var, 2, dim=-1)

        return prediction, mu, log_var, history_summary_features


class ReflectorActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
            activation_fn=nn.Tanh,
            *args,
            **kwargs,
        )
