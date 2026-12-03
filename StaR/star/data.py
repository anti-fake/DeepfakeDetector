"""Datasets, samplers and transforms shared by the training and evaluation scripts."""

import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler

from .third_party.corvi_augment import AugConfig, build_eval_transform, build_train_transform

GENIMAGE_GENERATORS = ["progan", "adm", "glide", "sdv4", "midjourney", "vqdm", "wukong"]
CORVI_LDM_GENERATORS = ["ldm_text2img", "ldm_class2img", "gd_ffhq", "gd_bedrooms", "gd_churches"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

# Training corpora hold .jpg/.jpeg/.png only; the OOD loaders accept the wider set below.
# Every other extension (e.g. .gif or .mpo) is skipped.
TRAIN_EXTS = (".jpg", ".jpeg", ".png")
OOD_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff")
REAL_DIR_NAMES = ("real", "0_real", "nature", "original", "authentic")


# ------------------------------------------------------------------ training corpus

class RealFakeDataset(Dataset):
    """``<root>/real/*`` and ``<root>/<generator>/*`` with a seeded train/validation split.

    Returns (image, label, generator_index) with label 0 for real and 1 for
    generated images; the generator index is the position of the folder in
    ``generators`` and -1 for real images. One ``RandomState(seed)`` is
    consumed folder by folder (real first, then the generators in list
    order); the first ``train_ratio`` of each permuted folder is the training
    split. The training scripts use the same seed for the model
    initialization.

    ``pseudo_label_file`` (JSON ``{path: group_id}``) replaces the generator
    index of every generated training image by a group id. Keys are the
    dataset's own path strings (``str(Path(data_root) / generator / name)``),
    so ``data_root`` must be spelled exactly as when the map was built.
    """

    def __init__(self, data_root, generators, split="train", train_ratio=0.5,
                 transform=None, seed=42, pseudo_label_file=None):
        self.transform = transform
        self.samples = []
        pseudo_map = None
        if pseudo_label_file:
            with open(pseudo_label_file) as f:
                pseudo_map = json.load(f)

        rng = np.random.RandomState(seed)

        if not 0 < train_ratio < 1:
            raise ValueError("train_ratio must be between 0 and 1")
        real_dir = Path(data_root) / "real"
        if not real_dir.exists():
            raise FileNotFoundError(f"real-image folder not found: {real_dir}")
        for p in self._select(real_dir, rng, split, train_ratio):
            self.samples.append((str(p), 0, -1))

        for gen_idx, gen in enumerate(generators):
            gen_dir = Path(data_root) / gen
            if not gen_dir.exists():
                raise FileNotFoundError(f"generator folder not found: {gen_dir}")
            for p in self._select(gen_dir, rng, split, train_ratio):
                if pseudo_map is not None:
                    if str(p) not in pseudo_map:
                        raise KeyError(
                            f"pseudo_label_file has no entry for {p}; the map must cover "
                            f"every generated image of this split (same data_root, seed "
                            f"and train_ratio as when it was built)")
                    group = int(pseudo_map[str(p)])
                    if not 0 <= group < len(generators):
                        raise ValueError(
                            f"pseudo_label_file has group id {group}; ids must be in "
                            f"[0, {len(generators)}), one centroid slot per training generator")
                    self.samples.append((str(p), 1, group))
                else:
                    self.samples.append((str(p), 1, gen_idx))
        if pseudo_map is not None:
            n_groups = len({g for _, l, g in self.samples if l == 1})
            if n_groups < 3:
                raise ValueError(f"pseudo_label_file gives {n_groups} groups in this split; "
                                 f"the regularizer needs at least three")
            n_pl = sum(1 for _, l, _ in self.samples if l == 1)
            print(f"  [pseudo-label] remapped generator ids of {n_pl} generated images "
                  f"from {pseudo_label_file}")

    @staticmethod
    def _select(folder, rng, split, train_ratio):
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in TRAIN_EXTS)
        if not paths:
            raise FileNotFoundError(f"no images in {folder}")
        idx = rng.permutation(len(paths))
        split_pt = int(len(paths) * train_ratio)
        chosen = idx[:split_pt] if split == "train" else idx[split_pt:]
        return [paths[i] for i in chosen]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, gen_idx = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, gen_idx


def make_balanced_sampler(dataset):
    """Class-balanced sampling: inverse class-frequency weights, with replacement."""
    labels = [s[1] for s in dataset.samples]
    class_counts = [0, 0]
    for l in labels:
        class_counts[l] += 1
    if min(class_counts) == 0:
        raise ValueError(f"the training split needs real and generated images (found {class_counts})")
    weights = [1.0 / class_counts[l] for l in labels]
    return WeightedRandomSampler(weights, len(weights), replacement=True)


# ------------------------------------------------------------------ OOD benchmarks

def _list_images(folder, exts=OOD_EXTS):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


class FlatOODDataset(Dataset):
    """``<root>/<folder>/*`` with the real folder(s) named as in ``REAL_DIR_NAMES``.

    Every other folder is a generator; the folder name is the generator name.
    Each image is counted once even when two real folders point to the same
    files (LDM-FakeDetect ships ``real`` as a symlink to ``0_real``): images
    are de-duplicated by resolved path. Hidden folders are ignored.
    """

    def __init__(self, root, transform=None):
        self.transform = transform
        self.samples = []
        self.generators = []
        seen = set()
        n_dup = 0
        for subdir in sorted(Path(root).iterdir()):
            if not subdir.is_dir() or subdir.name.startswith("."):
                continue
            images = _list_images(subdir)
            if not images:
                raise FileNotFoundError(f"no images in {subdir}")
            is_real = subdir.name.lower() in REAL_DIR_NAMES
            gen_name = "real" if is_real else subdir.name
            if not is_real and gen_name not in self.generators:
                self.generators.append(gen_name)
            for p in images:
                key = os.path.realpath(p)
                if key in seen:
                    n_dup += 1
                    continue
                seen.add(key)
                self.samples.append((str(p), 0 if is_real else 1, gen_name))
        n_real = sum(1 for s in self.samples if s[1] == 0)
        print(f"  Flat dataset {root}: {len(self.samples)} images ({n_real} real, "
              f"{len(self.samples) - n_real} generated); generators: {self.generators}")
        if n_dup:
            print(f"  {n_dup} duplicate paths skipped (same file under two folder names)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, gen_name = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, gen_name


class WildRFDataset(Dataset):
    """``<root>/test/<platform>/{0_real,1_fake}/*``; the platform is the group name."""

    def __init__(self, root, transform=None):
        self.transform = transform
        self.samples = []
        self.generators = []
        test_dir = Path(root) / "test"
        if not test_dir.exists():
            raise ValueError(f"WildRF-style test dir not found: {test_dir}")
        for platform in sorted(test_dir.iterdir()):
            if not platform.is_dir():
                continue
            self.generators.append(platform.name)
            for cls_dir in sorted(platform.iterdir()):
                if not cls_dir.is_dir():
                    continue
                if cls_dir.name not in ("0_real", "1_fake"):
                    raise ValueError(f"unexpected class folder {cls_dir} (expected 0_real or 1_fake)")
                label = 0 if cls_dir.name == "0_real" else 1
                images = _list_images(cls_dir)
                if not images:
                    raise FileNotFoundError(f"no images in {cls_dir}")
                for p in images:
                    self.samples.append((str(p), label, platform.name))
        n_real = sum(1 for s in self.samples if s[1] == 0)
        print(f"  WildRF-style dataset {root}: {len(self.samples)} images ({n_real} real, "
              f"{len(self.samples) - n_real} generated); platforms: {self.generators}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, gen_name = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, gen_name


def make_ood_dataset(root, dataset_format, transform):
    if dataset_format == "flat":
        dataset = FlatOODDataset(root, transform=transform)
    elif dataset_format == "wildrf":
        dataset = WildRFDataset(root, transform=transform)
    else:
        raise ValueError(f"unknown dataset_format {dataset_format}")
    if len({label for _, label, _ in dataset.samples}) < 2:
        raise ValueError(f"{root} needs both real and generated images")
    return dataset


def collate_ood(batch):
    images = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])
    return images, labels, [b[2] for b in batch]


# ------------------------------------------------------------------ transforms

class JPEGCompress:
    """Re-encode as JPEG at the given quality factor and decode again (robustness evaluation)."""

    def __init__(self, quality):
        self.quality = int(quality)

    def __call__(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class SafeCenterCrop:
    """Center crop at native resolution; an image smaller than the crop is first
    zero-padded by ``size`` pixels on every side."""

    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.size[0] < self.size or img.size[1] < self.size:
            img = ImageOps.expand(img, border=self.size, fill=0)
        w, h = img.size
        left = (w - self.size) // 2
        top = (h - self.size) // 2
        return img.crop((left, top, left + self.size, top + self.size))


def clip_transform(train=False, jpeg_qf=None):
    """Resize-224 (bicubic), CenterCrop-224, [flip], [JPEG], CLIP normalization."""
    ops = [T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)]
    if train:
        ops.append(T.RandomHorizontalFlip())
    if jpeg_qf is not None:
        ops.append(JPEGCompress(jpeg_qf))
    ops += [T.ToTensor(), T.Normalize(mean=CLIP_MEAN, std=CLIP_STD)]
    return T.Compose(ops)


def nodown_train_transform(crop_size=200):
    """The Corvi et al. training augmentation at native resolution, then a random crop."""
    cfg = AugConfig(
        crop_size=crop_size, resize_size=256, resize_ratio=0.75,
        blur_sig=[0.0, 3.0], cmp_methods=["cv2", "pil"], cmp_quals=list(range(30, 101)),
        resize_prob=0.2, jitter_prob=0.8, colordist_prob=0.2, cutout_prob=0.2,
        noise_prob=0.2, blur_prob=0.5, cmp_prob=0.5, rot90_prob=1.0,
    )
    return build_train_transform(cfg)


def nodown_val_transform(crop_size=200):
    """In-domain validation during ResNet training: a random crop at native resolution."""
    return build_eval_transform(crop_size=crop_size)


def nodown_eval_transform(crop_size=200, jpeg_qf=None):
    """OOD evaluation of ResNet-50-NoDown: center crop at native resolution, [JPEG], normalize."""
    ops = [SafeCenterCrop(crop_size)]
    if jpeg_qf is not None:
        ops.append(JPEGCompress(jpeg_qf))
    ops += [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return T.Compose(ops)
