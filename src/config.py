from pathlib import Path
import torch

# --- Path Configuration ---
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "saved_models"
LOG_DIR = ROOT_DIR / "logs"
DATA_PATH = DATA_DIR / "grid_data_multivariate.csv"
LOG_CSV_PATH = LOG_DIR / "reflector_training_metrics.csv"
PREDICTOR_MODEL_DIR = MODEL_DIR / "patchtst_multivariate"
PREDICTOR_PATH = PREDICTOR_MODEL_DIR / "predictor.pth"
SCALER_PATH = PREDICTOR_MODEL_DIR / "scaler.joblib"
REFLECTOR_MODEL_DIR = MODEL_DIR / "ppo_reflector_multivariate"
REFLECTOR_PATH = REFLECTOR_MODEL_DIR / "reflector_model.zip"
VEC_NORMALIZE_PATH = REFLECTOR_MODEL_DIR / "vec_normalize.pkl"

# --- Data Generation (IEEE 9-Bus System with Wind) ---
NUM_BUSES = 9
GEN_BUS_INDICES = [0, 1, 2]
TARGET_NODE_INDEX = 0
T_SPAN_END = 500
N_POINTS = 50000
REALISTIC_MAPPING = True

# --- DEBUGGING/SANITY CHECK SETTINGS ---
# These values create a much simpler, more stable dataset to verify the model's correctness.
# Once you confirm the model works (loss drops significantly), you can revert to more challenging values.
WIND_THETA = 0.15
WIND_MU = 0.8
WIND_SIGMA = 0.1  # Original: 0.8. Reduced for stability.
DISTURBANCE_BUS_IDX = 6
DISTURBANCE_START_TIME = 100.0
DISTURBANCE_END_TIME = 120.0
DISTURBANCE_MAGNITUDE = 0.2  # Original: 1.5. Reduced for stability.

# --- Data Preprocessing ---
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15

# --- PatchTST Predictor (Multivariate) ---
CONTEXT_LENGTH = 168
PREDICTION_LENGTH = 96
PATCH_LENGTH = 16
STRIDE = 8
D_MODEL = 64
N_HEADS = 8
N_LAYERS = 3
DROPOUT = 0.2
INPUT_SIZE = NUM_BUSES

# --- Predictor Training ---
PREDICTOR_BATCH_SIZE = 32
PREDICTOR_EPOCHS = 30
PREDICTOR_LR = 4e-5
PREDICTOR_WEIGHT_DECAY = 1e-4
PREDICTOR_GRAD_CLIP_NORM = 1.0
# --- CRITICAL FIX ---
# Increased beta to give more weight to the KL divergence, forcing the model
# to learn a more structured latent space.
VAE_BETA = 0.1  # Original: 0.01
EARLY_STOPPING_PATIENCE = 10

# --- PPO Reflector & Environment ---
RL_STATE_HISTORY_SUMMARY_DIM = D_MODEL
RL_STATE_DIM = RL_STATE_HISTORY_SUMMARY_DIM + PREDICTION_LENGTH * 3 + 1
RL_ACTION_DIM = 1
MAX_ADJUSTMENT = 0.15
STABILITY_PENALTY_WEIGHT = 0.1
REWARD_CLIP_RANGE = (-5.0, 5.0)

# --- Reflector Training ---
PPO_TOTAL_TIMESTEPS = 30_000
PPO_LR = 1e-4
PPO_N_STEPS = 4096
PPO_BATCH_SIZE = 256
PPO_N_EPOCHS = 10
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_RANGE = 0.2
PPO_ENT_COEF = 0.01
PPO_MAX_GRAD_NORM = 0.5

# --- Device ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
