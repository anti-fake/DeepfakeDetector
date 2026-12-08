import hashlib
import json
import random
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset


class AIGIImageDataset(Dataset):

    def __init__(
        self,
        metadata_path: str,
        real_dir: str,
        fake_dir: str,
        preprocess: Callable,
        tokenizer: Callable,
        split: str = "train",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42,
        max_captions: int = 5,
        generic_caption: Optional[str] = None,
        augmentation: Optional[Callable] = None,
        skip_text: bool = False,
    ):
        with open(metadata_path) as f:
            all_samples = json.load(f)

        rng = random.Random(seed)
        indices = list(range(len(all_samples)))
        rng.shuffle(indices)

        n = len(all_samples)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        if split == "train":
            selected = indices[:n_train]
        elif split == "val":
            selected = indices[n_train:n_train + n_val]
        else:
            selected = indices[n_train + n_val:]

        self.samples = []
        real_dir, fake_dir = Path(real_dir), Path(fake_dir)

        for idx in selected:
            s = all_samples[idx]
            fname = s["file_name"]
            captions = s["captions"][:max_captions]

            real_path = real_dir / fname
            fake_path = fake_dir / fname

            if real_path.exists():
                self.samples.append({
                    "image_path": str(real_path),
                    "captions": captions,
                    "label": 0,
                    "image_id": s["image_id"],
                })
            if fake_path.exists():
                self.samples.append({
                    "image_path": str(fake_path),
                    "captions": captions,
                    "label": 1,
                    "image_id": s["image_id"],
                })

        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.split = split
        self.generic_caption = generic_caption
        self.augmentation = augmentation
        self.skip_text = skip_text

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample["image_path"]).convert("RGB")
        if self.augmentation is not None:
            image = self.augmentation(image)
        image = self.preprocess(image)

        if self.skip_text:
            return {
                "image": image,
                "label": sample["label"],
            }

        captions = sample["captions"]
        if self.generic_caption is not None:
            captions = [self.generic_caption]

        if self.split == "train":
            caption = [random.choice(captions)]
        else:
            caption = captions

        text_tokens = self.tokenizer(caption)

        return {
            "image": image,
            "text_tokens": text_tokens,
            "label": sample["label"],
            "n_captions": len(caption),
        }
