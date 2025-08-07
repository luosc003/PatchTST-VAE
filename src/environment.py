import gymnasium as gym
import numpy as np
import torch
from src.config import *
from src.models import PredictorWithUncertainty


class ReflectiveEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, data, predictor_model, scaler):
        super().__init__()
        self.data = data
        self.predictor = predictor_model.to(DEVICE).eval()
        self.scaler = scaler
        self.scaled_data = self.scaler.transform(self.data)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(RL_ACTION_DIM,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(RL_STATE_DIM,), dtype=np.float32
        )
        self.start_step = CONTEXT_LENGTH
        self.end_step = len(self.scaled_data) - PREDICTION_LENGTH
        self.current_step = self.start_step
        self.cumulative_mse = 0.0

    def _get_state(self):
        history = self.scaled_data[
            self.current_step - CONTEXT_LENGTH : self.current_step
        ]
        with torch.no_grad():
            history_tensor = (
                torch.tensor(history, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            )
            raw_prediction, mu, log_var, history_summary = self.predictor(
                history_tensor
            )
            raw_prediction, mu, log_var, history_summary = (
                raw_prediction.squeeze(0).cpu().numpy(),
                mu.squeeze(0).cpu().numpy(),
                log_var.squeeze(0).cpu().numpy(),
                history_summary.squeeze(0).cpu().numpy(),
            )
        state = np.concatenate(
            [
                history_summary,
                raw_prediction,
                mu,
                log_var,
                np.atleast_1d(np.tanh(self.cumulative_mse)),
            ]
        )
        return state, raw_prediction, mu, log_var

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = self.start_step
        self.cumulative_mse = 0.0
        state, _, _, _ = self._get_state()
        return state, {}

    def step(self, action):
        _, raw_prediction, mu, log_var = self._get_state()
        action_value = np.tanh(action[0])
        epsilon = np.random.normal(size=mu.shape)
        sampled_uncertainty = mu + np.exp(0.5 * log_var) * epsilon
        adjustment = np.clip(
            action_value * sampled_uncertainty, -MAX_ADJUSTMENT, MAX_ADJUSTMENT
        )
        final_prediction = raw_prediction + adjustment
        ground_truth = self.scaled_data[
            self.current_step : self.current_step + PREDICTION_LENGTH, TARGET_NODE_INDEX
        ]

        mse_raw = np.mean((raw_prediction - ground_truth) ** 2)
        mse_final = np.mean((final_prediction - ground_truth) ** 2)

        improvement_reward = mse_raw - mse_final
        stability_penalty = STABILITY_PENALTY_WEIGHT * np.mean(np.square(adjustment))
        reward = improvement_reward - stability_penalty
        reward = np.clip(reward, REWARD_CLIP_RANGE[0], REWARD_CLIP_RANGE[1])

        self.cumulative_mse += mse_final
        self.current_step += 1
        done = self.current_step >= self.end_step
        next_state = (
            self._get_state()[0]
            if not done
            else np.zeros(self.observation_space.shape, dtype=np.float32)
        )

        info = {
            "improvement": improvement_reward,
            "mse_final": mse_final,
            "reward": reward,
            "stability_penalty": stability_penalty,
            "action_value": action_value,
        }
        return next_state, float(reward), done, False, info
