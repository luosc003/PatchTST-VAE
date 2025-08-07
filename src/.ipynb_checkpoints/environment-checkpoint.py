import gymnasium as gym
import numpy as np
import torch
from src.config import *
from src.models import PredictorWithUncertainty


class ReflectiveEnv(gym.Env):
    """
    A custom Gym environment for the Reflector agent.
    The agent observes the predictor's output and uncertainty,
    and chooses an action to adjust the prediction.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, data, predictor_model, scaler):
        super().__init__()
        self.data = data
        self.predictor = predictor_model.to(DEVICE).eval()
        self.scaler = scaler
        self.scaled_data = self.scaler.transform(self.data)

        # Action: A single value [-1, 1] to scale the uncertainty adjustment.
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(RL_ACTION_DIM,), dtype=np.float32
        )

        # Observation: State vector from the predictor.
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(RL_STATE_DIM,), dtype=np.float32
        )

        # Define the valid range of steps for an episode
        self.start_step = CONTEXT_LENGTH
        self.end_step = len(self.scaled_data) - PREDICTION_LENGTH

        self.current_step = 0
        self.cumulative_mse = 0.0

    def _get_state(self):
        """
        Constructs the state for the current timestep.
        The state includes a summary of historical data, the raw prediction,
        the predicted error distribution (mu, log_var), and cumulative error.
        """
        history = self.scaled_data[self.current_step - CONTEXT_LENGTH : self.current_step]
        with torch.no_grad():
            history_tensor = (
                torch.tensor(history, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            )
            # Get model outputs
            raw_prediction, mu, log_var, history_summary = self.predictor(history_tensor)
            # Move to CPU and numpy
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
        # Get the initial state
        state, _, _, _ = self._get_state()
        return state, {}

    def step(self, action):
        """
        Execute one step in the environment.
        Calculates the reward based on the agent's action.
        """
        state, raw_prediction, mu, log_var = self._get_state()

        # The agent's action determines the confidence/scaling of the adjustment.
        # We use tanh to squash the raw action to [-1, 1].
        action_value = np.tanh(action[0])

        # Generate the 'denoising' adjustment based on the learned error distribution
        # This is the core of the VAE-style reflection.
        epsilon = np.random.normal(size=mu.shape)
        sampled_uncertainty = mu + np.exp(0.5 * log_var) * epsilon

        # The final adjustment is the scaled uncertainty
        adjustment = np.clip(
            action_value * sampled_uncertainty, -MAX_ADJUSTMENT, MAX_ADJUSTMENT
        )
        final_prediction = raw_prediction + adjustment

        # Get the ground truth for comparison
        ground_truth = self.scaled_data[
            self.current_step : self.current_step + PREDICTION_LENGTH, TARGET_NODE_INDEX
        ]

        # Calculate MSE before and after adjustment
        mse_raw = np.mean((raw_prediction - ground_truth) ** 2)
        mse_final = np.mean((final_prediction - ground_truth) ** 2)

        # --- REWARD CALCULATION ---
        # Reward is based on the improvement in MSE, with a penalty for large adjustments.
        # 1. Reward for improvement: Directly proportional to the reduction in MSE.
        improvement = mse_raw - mse_final
        reward_improvement = improvement * REWARD_SCALE_FACTOR

        # 2. Penalty for action magnitude: Penalize the squared magnitude of the adjustment
        #    to discourage excessively large or unstable corrections.
        action_penalty = STABILITY_PENALTY_WEIGHT * np.mean(np.square(adjustment))

        # 3. Total reward
        reward = reward_improvement - action_penalty
        reward = np.clip(reward, REWARD_CLIP_RANGE[0], REWARD_CLIP_RANGE[1])

        # Update state and check for episode termination
        self.cumulative_mse += mse_final
        self.current_step += 1
        done = self.current_step >= self.end_step

        if done:
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            next_state, _, _, _ = self._get_state()

        info = {
            "improvement": improvement,
            "mse_final": mse_final,
            "reward": reward,
            "reward_improvement": reward_improvement,
            "action_penalty": action_penalty,
        }
        return next_state, float(reward), done, False, info