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
