import random
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def gaussian_blur(img: Image.Image, sigma_range=(0.0, 3.0)) -> Image.Image:
    sigma = random.uniform(*sigma_range)
    arr = np.array(img)
    for c in range(arr.shape[2]):
        gaussian_filter(arr[:, :, c], output=arr[:, :, c], sigma=sigma)
    return Image.fromarray(arr)


def jpeg_compress(img: Image.Image, quality_range=(30, 100), method="pil") -> Image.Image:
    quality = random.randint(*quality_range)
    arr = np.array(img)
    if method == "cv2":
        bgr = arr[:, :, ::-1]
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        dec = cv2.imdecode(enc, 1)
        arr = dec[:, :, ::-1]
    else:
        buf = BytesIO()
        img.save(buf, format="jpeg", quality=quality)
        img = Image.open(buf)
        arr = np.array(img)
        buf.close()
    return Image.fromarray(arr)


def webp_compress(img: Image.Image, quality_range=(30, 100), method="pil") -> Image.Image:
    quality = random.randint(*quality_range)
    arr = np.array(img)
    if method == "cv2":
        bgr = arr[:, :, ::-1]
        _, enc = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), quality])
        dec = cv2.imdecode(enc, 1)
        arr = dec[:, :, ::-1]
    else:
        buf = BytesIO()
        img.save(buf, format="webp", quality=quality)
        img = Image.open(buf)
        arr = np.array(img)
        buf.close()
    return Image.fromarray(arr)


def gaussian_noise(img: Image.Image, var_range=(10.0, 50.0)) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    var = random.uniform(*var_range)
    noise = np.random.normal(0, var ** 0.5, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def color_jitter(img: Image.Image,
                 brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1) -> Image.Image:
    from torchvision.transforms import ColorJitter as _CJ
    return _CJ(brightness, contrast, saturation, hue)(img)


def random_grayscale(img: Image.Image) -> Image.Image:
    return img.convert("L").convert("RGB")


def random_cutout(img: Image.Image, max_holes=1, max_h=48, max_w=48, fill=128) -> Image.Image:
    arr = np.array(img)
    h, w = arr.shape[:2]
    for _ in range(max_holes):
        ch = random.randint(1, max_h)
        cw = random.randint(1, max_w)
        y = random.randint(0, max(0, h - ch))
        x = random.randint(0, max(0, w - cw))
        arr[y:y + ch, x:x + cw] = fill
    return Image.fromarray(arr)


def random_resize(img: Image.Image, size=256, ratio=0.75,
                  interp_methods=None) -> Image.Image:
    from torchvision.transforms import RandomResizedCrop
    if interp_methods is None:
        interp_methods = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]
    interp = random.choice(interp_methods)
    return RandomResizedCrop(
        size=size, scale=(0.08, 1.0),
        ratio=(ratio, 1.0 / ratio), interpolation=interp
    )(img)


def random_rotation_90(img: Image.Image) -> Image.Image:
    angle = random.choice([0, 90, 180, 270])
    return img.rotate(angle, expand=True)
