import pandas as pd
import joblib
import logging
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from typing import Callable
from src.config import *
from src.models import PredictorWithUncertainty, ReflectorActorCriticPolicy
from src.environment import ReflectiveEnv
from src.callbacks import MetricsLoggerCallback


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value

    return func


def train_reflector():
    logging.info("--- Phase 2: Training Reflector on Multivariate Data ---")
    REFLECTOR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        df = pd.read_csv(DATA_PATH).drop(columns=["time"])
        data = df.values
        scaler = joblib.load(SCALER_PATH)

        # --- CRITICAL FIX STARTS HERE ---
        # 1. Instantiate the model
        predictor_model = PredictorWithUncertainty().to(DEVICE)

        # 2. Load the state dict first to get the saved uncertainty_head parameters
        logging.info(f"Loading pre-trained predictor state from {PREDICTOR_PATH}")
        state_dict = torch.load(PREDICTOR_PATH, map_location=DEVICE)

        # 3. Perform a dummy forward pass to initialize the uncertainty_head structure
        logging.info("Performing dummy forward pass to initialize model structure...")
        with torch.no_grad():
            dummy_input = torch.randn(1, CONTEXT_LENGTH, INPUT_SIZE).to(DEVICE)
            predictor_model(dummy_input)

        # 4. NOW load the state dict with the properly initialized structure
        predictor_model.load_state_dict(state_dict)
        predictor_model.eval()
        logging.info("Predictor model loaded successfully.")
        # --- CRITICAL FIX ENDS HERE ---

    except FileNotFoundError as e:
        logging.error(f"Required file not found: {e}. Run predictor training first.")
        return
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
        raise e

    train_size, val_size = int(len(data) * TRAIN_SPLIT), int(len(data) * VAL_SPLIT)
    rl_data = data[train_size : train_size + val_size]
    logging.info(f"RL agent training on validation set ({len(rl_data)} points).")

    env = make_vec_env(
        ReflectiveEnv,
        n_envs=1,
        env_kwargs={
            "data": rl_data,
            "predictor_model": predictor_model,
            "scaler": scaler,
        },
    )
    env = VecNormalize(env, norm_obs=True, norm_reward=True, gamma=PPO_GAMMA)

    model = PPO(
        ReflectorActorCriticPolicy,
        env,
        learning_rate=linear_schedule(PPO_LR),
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        gamma=PPO_GAMMA,
        gae_lambda=PPO_GAE_LAMBDA,
        clip_range=PPO_CLIP_RANGE,
        ent_coef=PPO_ENT_COEF,
        max_grad_norm=PPO_MAX_GRAD_NORM,
        tensorboard_log=str(LOG_DIR / "ppo_tensorboard/"),
        device=DEVICE,
        verbose=1,
    )
    logging.info(f"Starting PPO training for {PPO_TOTAL_TIMESTEPS} timesteps...")
    model.learn(
        total_timesteps=PPO_TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=MetricsLoggerCallback(log_path=LOG_CSV_PATH),
    )
    model.save(REFLECTOR_PATH)
    env.save(VEC_NORMALIZE_PATH)
    logging.info(f"PPO Reflector model and normalization stats saved.")
