import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, mean_absolute_error
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import logging
import torch
from src.config import *
from src.models import PredictorWithUncertainty
from src.environment import ReflectiveEnv


def run_inference(n_samples: int = 100):
    """Phase 3: Run inference on the test set and visualize results."""
    logging.info("--- Phase 3: Running Inference on Multivariate Data ---")
    logging.info("Loading test data, scaler, and trained models...")
    try:
        df = pd.read_csv(DATA_PATH).drop(columns=["time"])
        full_data = df.values
        scaler = joblib.load(SCALER_PATH)
        # Load Predictor
        predictor_model = PredictorWithUncertainty()
        predictor_model.load_state_dict(
            torch.load(PREDICTOR_PATH, map_location=DEVICE)
        )
        predictor_model.to(DEVICE).eval()
        # Load Reflector
        reflector_model = PPO.load(str(REFLECTOR_PATH), device=DEVICE)
        logging.info("Models loaded successfully.")
    except FileNotFoundError as e:
        logging.error(f"Failed to load required file: {e}. Please ensure all models are trained.")
        return

    # Prepare test data
    train_size = int(len(full_data) * TRAIN_SPLIT)
    val_size = int(len(full_data) * VAL_SPLIT)
    test_data = full_data[train_size + val_size :]
    test_data_scaled = scaler.transform(test_data)
    logging.info(f"Test set size: {len(test_data)} data points.")

    # Prepare the normalized environment for inference
    dummy_env = DummyVecEnv([lambda: ReflectiveEnv(test_data, predictor_model, scaler)])
    vec_env = VecNormalize.load(str(VEC_NORMALIZE_PATH), dummy_env)
    vec_env.training = False
    vec_env.norm_reward = False
    logging.info(f"Normalization stats loaded from {VEC_NORMALIZE_PATH}.")

    ground_truths, raw_predictions, final_predictions_samples = [], [], []
    cumulative_mse_test = 0.0
    logging.info(f"Running model on test set with {n_samples} samples per step...")

    # Loop through the test set
    for i in tqdm(range(CONTEXT_LENGTH, len(test_data_scaled) - PREDICTION_LENGTH)):
        history_scaled = test_data_scaled[i - CONTEXT_LENGTH : i]
        with torch.no_grad():
            history_tensor = (
                torch.tensor(history_scaled, dtype=torch.float32)
                .unsqueeze(0)
                .to(DEVICE)
            )
            raw_pred_scaled, mu, log_var, history_summary = predictor_model(history_tensor)
            raw_pred_scaled, mu, log_var, history_summary = (
                raw_pred_scaled.squeeze(0).cpu().numpy(),
                mu.squeeze(0).cpu().numpy(),
                log_var.squeeze(0).cpu().numpy(),
                history_summary.squeeze(0).cpu().numpy(),
            )

        # Construct state and get action from Reflector
        state = np.concatenate(
            [
                history_summary,
                raw_pred_scaled,
                mu,
                log_var,
                np.atleast_1d(np.tanh(cumulative_mse_test)),
            ]
        )
        normalized_state = vec_env.normalize_obs(state)
        action, _ = reflector_model.predict(normalized_state, deterministic=True)
        action_value = np.tanh(action[0])

        # Sample multiple final predictions for uncertainty visualization
        step_predictions_scaled = []
        for _ in range(n_samples):
            epsilon = np.random.normal(size=mu.shape)
            sampled_uncertainty = mu + np.exp(0.5 * log_var) * epsilon
            adjustment = np.clip(
                action_value * sampled_uncertainty, -MAX_ADJUSTMENT, MAX_ADJUSTMENT
            )
            final_pred_scaled = raw_pred_scaled + adjustment
            step_predictions_scaled.append(final_pred_scaled)

        # Calculate metrics with the mean of the samples
        mean_final_pred_scaled = np.mean(step_predictions_scaled, axis=0)
        ground_truth_scaled = test_data_scaled[
            i : i + PREDICTION_LENGTH, TARGET_NODE_INDEX
        ]
        cumulative_mse_test += np.mean(
            (mean_final_pred_scaled - ground_truth_scaled) ** 2
        )

        # Inverse transform for plotting and final evaluation
        gt_unscaled = test_data[i : i + PREDICTION_LENGTH, TARGET_NODE_INDEX]

        dummy_raw = np.zeros((PREDICTION_LENGTH, NUM_BUSES))
        dummy_raw[:, TARGET_NODE_INDEX] = raw_pred_scaled
        raw_pred_unscaled = scaler.inverse_transform(dummy_raw)[:, TARGET_NODE_INDEX]

        final_preds_unscaled = []
        for p_scaled in step_predictions_scaled:
            dummy_final = np.zeros((PREDICTION_LENGTH, NUM_BUSES))
            dummy_final[:, TARGET_NODE_INDEX] = p_scaled
            final_preds_unscaled.append(
                scaler.inverse_transform(dummy_final)[:, TARGET_NODE_INDEX]
            )

        ground_truths.append(gt_unscaled)
        raw_predictions.append(raw_pred_unscaled)
        final_predictions_samples.append(final_preds_unscaled)

    if not ground_truths:
        logging.warning("No predictions were generated. Aborting inference analysis.")
        return

    # Flatten results for overall metrics calculation
    gt_flat = np.concatenate(ground_truths)
    raw_flat = np.concatenate(raw_predictions)
    final_mean_flat = np.concatenate([np.mean(p, axis=0) for p in final_predictions_samples])

    # --- Quantitative Performance Comparison ---
    logging.info("\n" + "=" * 80 + "\n--- Quantitative Performance (Full Timespan) ---\n" + "-" * 80)
    mse_raw = mean_squared_error(gt_flat, raw_flat)
    mse_final = mean_squared_error(gt_flat, final_mean_flat)
    mae_raw = mean_absolute_error(gt_flat, raw_flat)
    mae_final = mean_absolute_error(gt_flat, final_mean_flat)
    improvement_mse = ((mse_raw - mse_final) / mse_raw * 100) if mse_raw > 0 else 0
    improvement_mae = ((mae_raw - mae_final) / mae_raw * 100) if mae_raw > 0 else 0

    logging.info(f"| Metric                | Predictor Only (Raw) | Reflector (Adjusted) | Improvement |")
    logging.info(f"|-----------------------|----------------------|----------------------|-------------|")
    logging.info(f"| Mean Squared Error    | {mse_raw:<20.8f} | {mse_final:<20.8f} | {improvement_mse:>10.2f}% |")
    logging.info(f"| Mean Absolute Error   | {mae_raw:<20.8f} | {mae_final:<20.8f} | {improvement_mae:>10.2f}% |")
    logging.info("=" * 80 + "\n")

    # --- Visualization ---
    plot_start_index = 200 * PREDICTION_LENGTH
    plot_len = 500
    plot_indices = range(plot_len)

    gt_plot = gt_flat[plot_start_index : plot_start_index + plot_len]
    raw_plot = raw_flat[plot_start_index : plot_start_index + plot_len]
    final_mean_plot = final_mean_flat[plot_start_index : plot_start_index + plot_len]
    final_std_flat = np.concatenate([np.std(p, axis=0) for p in final_predictions_samples])
    final_std_plot = final_std_flat[plot_start_index : plot_start_index + plot_len]

    plt.figure(figsize=(15, 8))
    plt.plot(plot_indices, gt_plot, label=f"Ground Truth (Bus {TARGET_NODE_INDEX+1})", color="black", zorder=5, linewidth=2)
    plt.plot(plot_indices, raw_plot, label="Predictor Only (Raw)", color="dodgerblue", linestyle="--")
    plt.plot(plot_indices, final_mean_plot, label="Reflector (Mean Adjusted)", color="crimson")
    plt.fill_between(
        plot_indices,
        final_mean_plot - 1.96 * final_std_plot,
        final_mean_plot + 1.96 * final_std_plot,
        color="crimson",
        alpha=0.2,
        label="95% Confidence Interval",
    )
    plt.title(f"Prediction Comparison on Target Node {TARGET_NODE_INDEX+1}")
    plt.xlabel("Time Step")
    plt.ylabel("Frequency Deviation (p.u.)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(LOG_DIR / "inference_comparison_plot.png")
    logging.info(f"Inference plot saved to {LOG_DIR / 'inference_comparison_plot.png'}")
    plt.show()