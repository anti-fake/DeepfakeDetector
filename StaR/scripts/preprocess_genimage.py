#!/usr/bin/env python3
"""Build the CLIP training corpus ``data/genimage`` from GenImage and the ProGAN set.

For each generator the images of ``<src_root>/<generator>/<split>/1_fake``
(``ai`` in the original GenImage layout) are sampled without
replacement (``random.Random(seed)``, up to --n_per_generator), images with
either side below 224 px are skipped, the rest go through a JPEG round trip
at quality 96, Resize(256) and CenterCrop(224), and are saved as JPEG
quality 96 under ``<dst_root>/<generator>/``. Real images are taken from the
first generator's ``<split>/0_real`` (or ``nature``) folder (ImageNet photographs; the paper
used adm/train/0_real: 5,000 sampled, 4,636 kept). ``--progan_src`` is a folder
holding the ProGAN images (the paper used the 4,000 generated ProGAN images
of the CNNDetection test set, all kept).
"""

import argparse
import io
import os
import random
from pathlib import Path

from PIL import Image
from torchvision import transforms

JPEG_QUALITY = 96
MIN_ORIGINAL_SIZE = 224
RESIZE_TO = 256
CROP_TO = 224
SOURCE_GENERATORS = ["adm", "glide", "sdv4", "midjourney", "vqdm", "wukong"]
SOURCE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
FAKE_DIRS = ("1_fake", "ai")       # accepted names of the generated-image folder
REAL_DIRS = ("0_real", "nature")


def preprocess_image(path, quality):
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:  # unreadable file
        print(f"  [WARN] could not open {path}: {e}")
        return None
    w, h = img.size
    if w < MIN_ORIGINAL_SIZE or h < MIN_ORIGINAL_SIZE:
        return None
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return transforms.Compose([transforms.Resize(RESIZE_TO), transforms.CenterCrop(CROP_TO)])(img)


def collect_image_paths(directory):
    paths = []
    for ext in SOURCE_EXTS:
        paths.extend(directory.rglob(f"*{ext}"))
        paths.extend(directory.rglob(f"*{ext.upper()}"))
    return sorted(set(paths))


def class_folder(base, names):
    """The first existing sub-folder of ``base`` among ``names``."""
    for n in names:
        if (base / n).is_dir():
            return base / n
    raise FileNotFoundError(f"none of {list(names)} found under {base}")


def process_folder(name, src_dir, dst_dir, n_images, quality, seed):
    """Sample ``n_images`` files, then preprocess; files that are too small or unreadable are
    dropped after sampling, so a class can end with fewer than ``n_images`` images."""
    paths = collect_image_paths(src_dir)
    rng = random.Random(seed)
    selected = paths if len(paths) <= n_images else rng.sample(paths, n_images)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if any(dst_dir.iterdir()):
        raise FileExistsError(f"{dst_dir} is not empty; build into a new --dst_root")
    saved, skipped = 0, 0
    for i, src in enumerate(selected):
        img = preprocess_image(src, quality)
        if img is None:
            skipped += 1
            continue
        dst = dst_dir / (src.stem + ".jpg")
        if dst.exists():
            dst = dst_dir / (str(src.relative_to(src_dir)).replace(os.sep, "_") + ".jpg")
            if dst.exists():
                raise FileExistsError(f"two source files map to {dst}")
        img.save(dst, format="JPEG", quality=quality)
        saved += 1
        if (i + 1) % 1000 == 0:
            print(f"  {name}: {i + 1}/{len(selected)}")
    print(f"  {name}: {saved} saved, {skipped} skipped (too small or unreadable)")
    return saved


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src_root", required=True,
                   help="GenImage root: <generator>/<split>/{0_real,1_fake} (or {nature,ai})")
    p.add_argument("--dst_root", default="data/genimage")
    p.add_argument("--progan_src", default=None, help="folder holding the ProGAN images")
    p.add_argument("--generators", nargs="+", default=SOURCE_GENERATORS)
    p.add_argument("--n_per_generator", type=int, default=5000)
    p.add_argument("--n_real", type=int, default=5000)
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--jpeg_quality", type=int, default=JPEG_QUALITY)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    src_root, dst_root = Path(args.src_root), Path(args.dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    counts = {}
    for gen in args.generators:
        src = class_folder(src_root / gen / args.split, FAKE_DIRS)
        counts[gen] = process_folder(gen, src, dst_root / gen, args.n_per_generator, args.jpeg_quality, args.seed)
    if args.progan_src:
        src = Path(args.progan_src)
        if not src.is_dir():
            raise FileNotFoundError(f"ProGAN source not found: {src}")
        counts["progan"] = process_folder("progan", src, dst_root / "progan", args.n_per_generator,
                                          args.jpeg_quality, args.seed)
    real_src = class_folder(src_root / args.generators[0] / args.split, REAL_DIRS)
    print(f"  real images from {real_src}")
    counts["real"] = process_folder("real", real_src, dst_root / "real", args.n_real, args.jpeg_quality, args.seed)
    print("image counts:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
