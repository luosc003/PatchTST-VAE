import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, mean_absolute_error
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import logging
import torch
from src.config import *
from src.models import PredictorWithUncertainty
from src.environment import ReflectiveEnv


def run_inference(n_samples: int = 100):
    logging.info("--- Phase 3: Running Inference ---")
    try:
        df = pd.read_csv(DATA_PATH).drop(columns=["time"])
        full_data = df.values
        scaler = joblib.load(SCALER_PATH)

        # --- CRITICAL FIX STARTS HERE (Same as in train_reflector.py) ---
        predictor_model = PredictorWithUncertainty().to(DEVICE)
        logging.info("Performing dummy forward pass to initialize model structure...")
        with torch.no_grad():
            dummy_input = torch.randn(1, CONTEXT_LENGTH, INPUT_SIZE).to(DEVICE)
            predictor_model(dummy_input)
        logging.info(f"Loading pre-trained predictor state from {PREDICTOR_PATH}")
        predictor_model.load_state_dict(torch.load(PREDICTOR_PATH, map_location=DEVICE))
        predictor_model.eval()
        # --- CRITICAL FIX ENDS HERE ---

        reflector_model = PPO.load(str(REFLECTOR_PATH), device=DEVICE)
        logging.info("All models loaded successfully.")
    except FileNotFoundError as e:
        logging.error(f"Failed to load file: {e}. Ensure all models are trained.")
        return

    train_size, val_size = int(len(full_data) * TRAIN_SPLIT), int(
        len(full_data) * VAL_SPLIT
    )
    test_data = full_data[train_size + val_size :]
    logging.info(f"Test set size: {len(test_data)} data points.")

    eval_env = make_vec_env(
        ReflectiveEnv,
        n_envs=1,
        env_kwargs={
            "data": test_data,
            "predictor_model": predictor_model,
            "scaler": scaler,
        },
    )
    eval_env = VecNormalize.load(str(VEC_NORMALIZE_PATH), eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    ground_truths, raw_predictions, final_predictions_samples, adjustments = (
        [],
        [],
        [],
        [],
    )
    obs = eval_env.reset()
    num_steps = len(test_data) - CONTEXT_LENGTH - PREDICTION_LENGTH + 1

    logging.info(f"Running inference on test set for {num_steps} steps...")
    for i in tqdm(range(num_steps)):
        action, _ = reflector_model.predict(obs, deterministic=True)
        unwrapped_env = eval_env.envs[0].unwrapped
        _, raw_pred_scaled, mu, log_var = unwrapped_env._get_state()
        action_value = np.tanh(action[0])
        step_predictions_scaled, step_adjustments = [], []
        for _ in range(n_samples):
            epsilon = np.random.normal(size=mu.shape)
            sampled_uncertainty = mu + np.exp(0.5 * log_var) * epsilon
            adjustment = np.clip(
                action_value * sampled_uncertainty, -MAX_ADJUSTMENT, MAX_ADJUSTMENT
            )
            step_predictions_scaled.append(raw_pred_scaled + adjustment)
            step_adjustments.append(adjustment)

        obs, _, _, _ = eval_env.step(action)
        current_step_in_data = CONTEXT_LENGTH + i
        gt_unscaled = test_data[
            current_step_in_data : current_step_in_data + PREDICTION_LENGTH,
            TARGET_NODE_INDEX,
        ]

        def unscale_prediction(pred_scaled):
            dummy = np.zeros((PREDICTION_LENGTH, NUM_BUSES))
            dummy[:, TARGET_NODE_INDEX] = pred_scaled
            return scaler.inverse_transform(dummy)[:, TARGET_NODE_INDEX]

        raw_pred_unscaled = unscale_prediction(raw_pred_scaled)
        final_preds_unscaled = [unscale_prediction(p) for p in step_predictions_scaled]

        mean_adj_scaled = np.mean(step_adjustments, axis=0)
        zero_line = np.zeros_like(mean_adj_scaled)
        mean_adj_unscaled = unscale_prediction(mean_adj_scaled) - unscale_prediction(
            zero_line
        )

        ground_truths.append(gt_unscaled)
        raw_predictions.append(raw_pred_unscaled)
        final_predictions_samples.append(final_preds_unscaled)
        adjustments.append(mean_adj_unscaled)

    if not ground_truths:
        logging.warning("No predictions generated. Aborting analysis.")
        return

    gt_flat = np.concatenate(ground_truths)
    raw_flat = np.concatenate(raw_predictions)
    final_mean_flat = np.concatenate(
        [np.mean(p, axis=0) for p in final_predictions_samples]
    )

    mse_raw, mse_final = mean_squared_error(gt_flat, raw_flat), mean_squared_error(
        gt_flat, final_mean_flat
    )
    mae_raw, mae_final = mean_absolute_error(gt_flat, raw_flat), mean_absolute_error(
        gt_flat, final_mean_flat
    )
    improvement_mse = ((mse_raw - mse_final) / mse_raw * 100) if mse_raw > 0 else 0
    improvement_mae = ((mae_raw - mae_final) / mae_raw * 100) if mae_raw > 0 else 0

    logging.info("\n--- Quantitative Performance ---")
    logging.info(f"| Metric      | Predictor Only | With Reflector | Improvement |")
    logging.info(f"|-------------|----------------|----------------|-------------|")
    logging.info(
        f"| MSE         | {mse_raw:<14.6f} | {mse_final:<14.6f} | {improvement_mse:>10.2f}% |"
    )
    logging.info(
        f"| MAE         | {mae_raw:<14.6f} | {mae_final:<14.6f} | {improvement_mae:>10.2f}% |"
    )

    plot_len = 500
    plot_start = min(200 * PREDICTION_LENGTH, len(gt_flat) - plot_len)
    if plot_start < 0:
        plot_start = 0
    indices = range(plot_len)
    gt_plot = gt_flat[plot_start : plot_start + plot_len]
    raw_plot = raw_flat[plot_start : plot_start + plot_len]
    final_mean_plot = final_mean_flat[plot_start : plot_start + plot_len]
    final_std_flat = np.concatenate(
        [np.std(p, axis=0) for p in final_predictions_samples]
    )
    final_std_plot = final_std_flat[plot_start : plot_start + plot_len]

    plt.figure(figsize=(18, 9))
    plt.plot(
        indices,
        gt_plot,
        label=f"Ground Truth (Bus {TARGET_NODE_INDEX+1})",
        color="black",
        zorder=5,
        linewidth=2,
    )
    plt.plot(
        indices,
        raw_plot,
        label="Predictor Only (Raw)",
        color="dodgerblue",
        linestyle="--",
    )
    plt.plot(
        indices, final_mean_plot, label="Reflector (Mean Adjusted)", color="crimson"
    )
    plt.fill_between(
        indices,
        final_mean_plot - 1.96 * final_std_plot,
        final_mean_plot + 1.96 * final_std_plot,
        color="crimson",
        alpha=0.2,
        label="95% Confidence Interval",
    )
    plt.title(f"Prediction Comparison on Target Node {TARGET_NODE_INDEX+1}")
    plt.xlabel("Time Step"), plt.ylabel("Frequency Deviation (p.u.)")
    plt.legend(), plt.grid(True, linestyle="--", alpha=0.6), plt.tight_layout()
    plt.savefig(LOG_DIR / "inference_comparison_plot.png")
    logging.info(f"Inference plot saved to {LOG_DIR / 'inference_comparison_plot.png'}")
    plt.show()
