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


class ForensicAugmentation:

    def __init__(
        self,
        blur_prob: float = 0.5,
        blur_sig: tuple = (0.0, 3.0),
        jpeg_prob: float = 0.5,
        jpeg_qual: tuple = (30, 100),
        jpeg_method: str = "pil,cv2",
        webp_prob: float = 0.0,
        webp_qual: tuple = (30, 100),
        resize_prob: float = 0.2,
        resize_size: int = 256,
        resize_ratio: float = 0.75,
        jitter_prob: float = 0.8,
        grayscale_prob: float = 0.2,
        cutout_prob: float = 0.2,
        noise_prob: float = 0.2,
        rot90_prob: float = 1.0,
        flip_prob: float = 0.5,
    ):
        self.blur_prob = blur_prob
        self.blur_sig = blur_sig
        self.jpeg_prob = jpeg_prob
        self.jpeg_qual = jpeg_qual
        self.jpeg_methods = [m.strip() for m in jpeg_method.split(",")]
        self.webp_prob = webp_prob
        self.webp_qual = webp_qual
        self.resize_prob = resize_prob
        self.resize_size = resize_size
        self.resize_ratio = resize_ratio
        self.jitter_prob = jitter_prob
        self.grayscale_prob = grayscale_prob
        self.cutout_prob = cutout_prob
        self.noise_prob = noise_prob
        self.rot90_prob = rot90_prob
        self.flip_prob = flip_prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.resize_prob:
            img = random_resize(img, self.resize_size, self.resize_ratio)

        if random.random() < self.jitter_prob:
            img = color_jitter(img)

        if random.random() < self.grayscale_prob:
            img = random_grayscale(img)

        if random.random() < self.cutout_prob:
            img = random_cutout(img)

        if random.random() < self.noise_prob:
            img = gaussian_noise(img)

        if random.random() < self.blur_prob:
            img = gaussian_blur(img, self.blur_sig)

        if random.random() < self.jpeg_prob:
            method = random.choice(self.jpeg_methods)
            img = jpeg_compress(img, self.jpeg_qual, method)

        if random.random() < self.webp_prob:
            img = webp_compress(img, self.webp_qual)

        if random.random() < self.rot90_prob:
            img = random_rotation_90(img)

        if random.random() < self.flip_prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        return img

    def __repr__(self):
        params = [
            f"blur={self.blur_prob}(sig={self.blur_sig})",
            f"jpeg={self.jpeg_prob}(q={self.jpeg_qual})",
            f"resize={self.resize_prob}",
            f"jitter={self.jitter_prob}",
            f"grayscale={self.grayscale_prob}",
            f"cutout={self.cutout_prob}",
            f"noise={self.noise_prob}",
            f"rot90={self.rot90_prob}",
            f"flip={self.flip_prob}",
        ]
        return f"ForensicAugmentation({', '.join(params)})"
