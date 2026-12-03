# Adapted from processing.py of the training code of DMimageDetection
# (https://github.com/grip-unina/DMimageDetection), Copyright 2024 Image Processing Research Group of
# University Federico II of Naples ('GRIP-UNINA'), licensed under the Apache License, Version 2.0
# (LICENSE-APACHE-2.0 in this folder). Modified: reduced to the two transform builders used by
# this repository, with the operation order of the AlignedForensics training code (also Apache-2.0).
"""Training augmentation of Corvi et al. (processing.py of their training code).

Every operation is applied at the native resolution of the image, with its own
probability, in this order:
  RandomResizedCrop(256, scale 0.08-1, ratio 0.75-1.33) p=0.2  ->  ColorJitter p=0.8  ->
  RandomGrayscale p=0.2  ->  Cutout(48x48, fill 128) p=0.2  ->
  GaussNoise(var 10-50) p=0.2  ->  Gaussian blur(sigma 0-3) p=0.5  ->
  JPEG(q 30-100, cv2|pil) p=0.5  ->  rot90 (multiple of 90, incl. 0) p=1.0  ->
  RandomHorizontalFlip p=0.5
then RandomCrop(crop_size, pad_if_needed, symmetric), ToTensor and ImageNet normalization.
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass
from typing import List, Sequence

import cv2
import numpy as np
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _sample_discrete(s):
    if len(s) == 1:
        return s[0]
    return random.choice(s)


def _sample_continuous(s):
    if len(s) == 1:
        return s[0]
    if len(s) == 2:
        return random.random() * (s[1] - s[0]) + s[0]
    raise ValueError("Length should be 1 or 2.")


def _data_augment_blur(img: Image.Image, p: float, blur_sig: List[float]) -> Image.Image:
    """Per-channel Gaussian blur with scipy."""
    if random.random() < p:
        arr = np.array(img)
        sig = _sample_continuous(blur_sig)
        gaussian_filter(arr[:, :, 0], output=arr[:, :, 0], sigma=sig)
        gaussian_filter(arr[:, :, 1], output=arr[:, :, 1], sigma=sig)
        gaussian_filter(arr[:, :, 2], output=arr[:, :, 2], sigma=sig)
        img = Image.fromarray(arr)
    return img


def _cv2_jpg(img_np: np.ndarray, quality: int) -> np.ndarray:
    img_bgr = img_np[:, :, ::-1]
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encimg = cv2.imencode(".jpg", img_bgr, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return decimg[:, :, ::-1]


def _pil_jpg(img_np: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="jpeg", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


_CMP_DICT = {"cv2": _cv2_jpg, "pil": _pil_jpg}


def _data_augment_cmp(
    img: Image.Image, p: float, cmp_methods: List[str], cmp_quals: List[int]
) -> Image.Image:
    """JPEG re-encoding through cv2 or PIL at a random quality."""
    if random.random() < p:
        arr = np.array(img)
        method = _sample_discrete(cmp_methods)
        qual = _sample_discrete(cmp_quals)
        arr = _CMP_DICT[method](arr, qual)
        img = Image.fromarray(arr)
    return img


def _data_augment_rot90(img: Image.Image, p: float) -> Image.Image:
    if random.random() < p:
        angle = _sample_discrete([0, 90, 180, 270])
        img = img.rotate(angle, expand=True)
    return img


def _create_noise_transform(p: float, var_limit=(10.0, 50.0)):
    """Additive Gaussian noise (albumentations GaussNoise)."""
    from albumentations.augmentations.transforms import GaussNoise
    aug = GaussNoise(var_limit=var_limit, always_apply=False, p=p)
    return T.Lambda(lambda img: Image.fromarray(aug(image=np.array(img))["image"]))


def _create_cutout_transform(p: float):
    """Cutout: one 48x48 hole, fill 128 (albumentations CoarseDropout)."""
    from albumentations import CoarseDropout
    aug = CoarseDropout(
        max_holes=1, max_height=48, max_width=48, fill=128, p=p,
    )
    return T.Lambda(lambda img: Image.fromarray(aug(image=np.array(img))["image"]))


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------

@dataclass
class AugConfig:
    crop_size: int              # 200 in this repository
    resize_size: int            # 256 (for RandomResizedCrop target)
    resize_ratio: float         # 0.75
    blur_sig: Sequence[float]   # [0.0, 3.0]
    cmp_methods: List[str]      # ["cv2", "pil"]
    cmp_quals: List[int]        # [30, 31, ..., 100]
    resize_prob: float          # 0.2
    jitter_prob: float          # 0.8
    colordist_prob: float       # 0.2  (RandomGrayscale)
    cutout_prob: float          # 0.2
    noise_prob: float           # 0.2
    blur_prob: float            # 0.5
    cmp_prob: float             # 0.5
    rot90_prob: float           # 1.0


def build_train_transform(cfg: AugConfig) -> T.Compose:
    """Training transform: the augmentation block, a random crop, ToTensor and ImageNet normalization."""
    transforms_list = []


    # 1. RandomResizedCrop
    if cfg.resize_size > 0 and cfg.resize_prob > 0:
        transforms_list.append(
            T.RandomApply(
                [T.RandomResizedCrop(
                    size=cfg.resize_size,
                    scale=(0.08, 1.0),
                    ratio=(cfg.resize_ratio, 1.0 / cfg.resize_ratio),
                    interpolation=InterpolationMode.BILINEAR,
                )],
                p=cfg.resize_prob,
            )
        )

    # 2. ColorJitter
    if cfg.jitter_prob > 0:
        transforms_list.append(
            T.RandomApply(
                [T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)],
                p=cfg.jitter_prob,
            )
        )

    # 3. RandomGrayscale
    if cfg.colordist_prob > 0:
        transforms_list.append(T.RandomGrayscale(p=cfg.colordist_prob))

    # 4. Cutout (albumentations CoarseDropout)
    if cfg.cutout_prob > 0:
        transforms_list.append(_create_cutout_transform(cfg.cutout_prob))

    # 5. GaussNoise (albumentations)
    if cfg.noise_prob > 0:
        transforms_list.append(_create_noise_transform(cfg.noise_prob))

    # 6. Gaussian blur (scipy)
    if cfg.blur_prob > 0:
        blur_sig = list(cfg.blur_sig)
        transforms_list.append(
            T.Lambda(lambda img, _p=cfg.blur_prob, _s=blur_sig: _data_augment_blur(img, _p, _s))
        )

    # 7. JPEG compression (cv2 / PIL)
    if cfg.cmp_prob > 0:
        cmp_methods = list(cfg.cmp_methods)
        cmp_quals = list(cfg.cmp_quals)
        transforms_list.append(
            T.Lambda(lambda img, _p=cfg.cmp_prob, _m=cmp_methods, _q=cmp_quals: _data_augment_cmp(img, _p, _m, _q))
        )

    # 8. rot90
    if cfg.rot90_prob > 0:
        transforms_list.append(
            T.Lambda(lambda img, _p=cfg.rot90_prob: _data_augment_rot90(img, _p))
        )

    # 9. RandomHorizontalFlip
    transforms_list.append(T.RandomHorizontalFlip())


    # 10. RandomCrop (crop_size, pad_if_needed, symmetric)
    if cfg.crop_size > 0:
        transforms_list.append(
            T.RandomCrop(cfg.crop_size, pad_if_needed=True, padding_mode="symmetric")
        )

    # --- Normalize ---

    # 11. ToTensor + ImageNet normalize
    transforms_list.append(T.ToTensor())
    transforms_list.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return T.Compose(transforms_list)


def build_eval_transform(crop_size: int) -> T.Compose:
    """Random crop, ToTensor and ImageNet normalization (used for in-domain validation)."""
    transforms_list = []
    if crop_size > 0:
        transforms_list.append(
            T.RandomCrop(crop_size, pad_if_needed=True, padding_mode="symmetric")
        )
    transforms_list.append(T.ToTensor())
    transforms_list.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return T.Compose(transforms_list)
