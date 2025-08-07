import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import logging
from src.config import *
from src.models import PredictorWithUncertainty


def predictor_loss_function(prediction, target, mu, log_var, beta, stage):
    if stage == 1:
        return F.mse_loss(prediction, target)
    elif stage == 2:
        with torch.no_grad():
            residual_error = target - prediction
        log_var = torch.clamp(log_var, -10, 10)
        variance = torch.exp(log_var)
        uncertainty_nll_loss = F.gaussian_nll_loss(
            residual_error, mu, variance, full=True, eps=1e-6
        )
        kl_divergence = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        return uncertainty_nll_loss + beta * kl_divergence


class MultivariateTimeSeriesDataset(Dataset):
    def __init__(self, data, context_length, prediction_length, target_node_index):
        (
            self.data,
            self.context_length,
            self.prediction_length,
            self.target_node_index,
        ) = (data, context_length, prediction_length, target_node_index)

    def __len__(self):
        return len(self.data) - self.context_length - self.prediction_length + 1

    def __getitem__(self, idx):
        context = self.data[idx : idx + self.context_length]
        target = self.data[
            idx
            + self.context_length : idx
            + self.context_length
            + self.prediction_length,
            self.target_node_index,
        ]
        return torch.tensor(context, dtype=torch.float32), torch.tensor(
            target, dtype=torch.float32
        )


def train_predictor():
    logging.info("--- Phase 1: Training Multivariate Predictor (Two-Stage) ---")
    PREDICTOR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH).drop(columns=["time"])
    data = df.values
    train_size, val_size = int(len(data) * TRAIN_SPLIT), int(len(data) * VAL_SPLIT)
    train_data, val_data = data[:train_size], data[train_size : train_size + val_size]

    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    val_data_scaled = scaler.transform(val_data)
    joblib.dump(scaler, SCALER_PATH)
    logging.info(f"Scaler for {NUM_BUSES} nodes saved to {SCALER_PATH}")

    # --- BUG FIX: Re-added the dataset instantiation lines ---
    train_dataset = MultivariateTimeSeriesDataset(
        train_data_scaled, CONTEXT_LENGTH, PREDICTION_LENGTH, TARGET_NODE_INDEX
    )
    val_dataset = MultivariateTimeSeriesDataset(
        val_data_scaled, CONTEXT_LENGTH, PREDICTION_LENGTH, TARGET_NODE_INDEX
    )
    # --- END OF BUG FIX ---

    train_loader = DataLoader(
        train_dataset,
        batch_size=PREDICTOR_BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=PREDICTOR_BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model = PredictorWithUncertainty().to(DEVICE)

    # --- STAGE 1: Train the base predictor on MSE ---
    logging.info("===== STAGE 1: Training Base Predictor (MSE Loss) =====")
    # The optimizer now sees all parameters, but we will only use gradients for the base model.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PREDICTOR_LR, weight_decay=PREDICTOR_WEIGHT_DECAY
    )

    for epoch in range(PREDICTOR_EPOCHS // 2):
        model.train()
        pbar = tqdm(
            train_loader, desc=f"Stage 1 - Epoch {epoch+1}/{PREDICTOR_EPOCHS // 2}"
        )
        for context, target in pbar:
            context, target = context.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            # The model will self-initialize here, but we ignore the head's output for the loss.
            prediction, _, _, _ = model(context)
            loss = predictor_loss_function(
                prediction, target, None, None, None, stage=1
            )
            loss.backward()
            optimizer.step()
            pbar.set_postfix(mse_loss=f"{loss.item():.6f}")

    # --- STAGE 2: Freeze base model, train uncertainty head ---
    logging.info(
        "===== STAGE 2: Freezing Predictor and Training Uncertainty Head ====="
    )

    for param in model.base_model.parameters():
        param.requires_grad = False

    # Create a new optimizer that ONLY sees the uncertainty head's parameters
    optimizer = torch.optim.AdamW(model.uncertainty_head.parameters(), lr=PREDICTOR_LR)
    best_val_loss, patience_counter = float("inf"), 0

    for epoch in range(PREDICTOR_EPOCHS // 2):
        model.train()
        model.base_model.eval()

        pbar = tqdm(
            train_loader, desc=f"Stage 2 - Epoch {epoch+1}/{PREDICTOR_EPOCHS // 2}"
        )
        for context, target in pbar:
            context, target = context.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()

            with torch.no_grad():
                prediction, _, _, _ = model(context)

            _, mu, log_var, _ = model(context)

            loss = predictor_loss_function(
                prediction, target, mu, log_var, beta=VAE_BETA, stage=2
            )
            loss.backward()
            optimizer.step()
            pbar.set_postfix(head_loss=f"{loss.item():.6f}")

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for context, target in val_loader:
                context, target = context.to(DEVICE), target.to(DEVICE)
                prediction, mu, log_var, _ = model(context)
                loss = predictor_loss_function(
                    prediction, target, mu, log_var, beta=VAE_BETA, stage=2
                )
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        logging.info(
            f"Stage 2 - Epoch {epoch+1}: Avg Head Validation Loss: {avg_val_loss:.6f}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Save the entire model (frozen base + trained head)
            torch.save(model.state_dict(), PREDICTOR_PATH)
            logging.info(
                f"Full model saved to {PREDICTOR_PATH} (Head Val Loss: {best_val_loss:.6f})"
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                logging.info(f"Early stopping triggered for uncertainty head training.")
                break

    logging.info("Two-stage training finished.")
