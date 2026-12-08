import argparse
import json
import logging
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

from dataset import AIGIImageDataset, ValidationImageDataset
from models import DecomposeModel
from utils import FULL_CHECKPOINT_MODE, LEGACY_BATCH_SIZE_KEY, LIGHTWEIGHT_CHECKPOINT_MODE
from utils.augmentation import ForensicAugmentation
from utils.losses import SoftTripleCombinedLoss
from utils.metrics import compute_metrics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "train.log"

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def get_lr_scheduler(optimizer, warmup_epochs: int, total_epochs: int, steps_per_epoch: int):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def collate_training_batch(batch):
    images = torch.stack([b["image"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    n_captions = [b["n_captions"] for b in batch]

    all_tokens = []
    for b in batch:
        tokens = b["text_tokens"]
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        all_tokens.append(tokens)

    flat_tokens = torch.cat(all_tokens, dim=0)

    return {
        "images": images,
        "text_tokens": flat_tokens,
        "labels": labels,
        "n_captions": n_captions,
    }


def collate_validation_batch(batch):
    images = torch.stack([b["image"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return {"images": images, "labels": labels}
