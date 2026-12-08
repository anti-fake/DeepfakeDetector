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


class ValidationImageDataset(Dataset):
    def __init__(self, real_dir: str, fake_dir: str, preprocess: Callable):
        self.preprocess = preprocess
        self.samples = []
        real_dir, fake_dir = Path(real_dir).resolve(), Path(fake_dir).resolve()
        if real_dir == fake_dir or real_dir in fake_dir.parents or fake_dir in real_dir.parents:
            raise ValueError("Use separate validation folders for real and generated images.")

        extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        for directory, label in ((real_dir, 0), (fake_dir, 1)):
            if not directory.is_dir():
                raise FileNotFoundError(f"Validation folder does not exist: {directory}")
            files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in extensions and p.is_file())
            if not files:
                raise ValueError(f"No validation images found in {directory}")
            self.samples.extend((path, label) for path in files)

    def check_training_overlap(self, training_samples):
        validation_by_size = {}
        for path, _ in self.samples:
            group = validation_by_size.setdefault(path.stat().st_size, {})
            group[file_digest(path)] = path

        for sample in training_samples:
            path = Path(sample["image_path"])
            candidates = validation_by_size.get(path.stat().st_size)
            if candidates:
                match = candidates.get(file_digest(path))
                if match is not None:
                    raise ValueError(f"Training and validation contain the same file content: {path} and {match}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as image:
            tensor = self.preprocess(image.convert("RGB"))
        return {"image": tensor, "label": label}


def file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()
