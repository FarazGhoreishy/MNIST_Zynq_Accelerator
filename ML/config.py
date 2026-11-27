"""Shared paths, defaults and FP32 execution settings for M1."""
from pathlib import Path
import random

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
CHECKPOINT_DIR = ML_DIR / "checkpoints"
OUTPUT_DIR = ML_DIR / "outputs"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"

SEED = 42
SPLIT_SEED = 42
TRAIN_SIZE = 55_000
VAL_SIZE = 5_000
TEST_SIZE = 10_000
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = "cuda"
NUM_WORKERS = 0  # Windows-friendly; no multiprocessing overhead for MNIST.
NUM_CLASSES = 10
TARGET_ACCURACY = 0.98


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run ML/verify_environment.py "
                           "or explicitly select --device cpu.")
    return torch.device(requested)


def configure_fp32():
    # Disable TF32 shortcuts to establish an FP32 numerical baseline.
    # Use the modern backend API when present; do not mix old and new APIs.
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
