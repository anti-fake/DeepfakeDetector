#!/usr/bin/env python3
"""Flatten the Corvi et al. (2023) LDM training set into ``data/corvi_ldm_corpus``.

Target layout (flat folders, generator label = position in the list used at
training time):

  real/           180,000 real images of Corvi et al.: 90,000 COCO JPEGs and 90,000 LSUN PNGs
  ldm_text2img/    90,000  latent-diffusion_text2img_cocotrain2017_*.png
  ldm_class2img/   45,000  latent-diffusion_class2img-imagenet_*.png
  gd_ffhq/         18,000  guided-diffusion_noise2img-ffhq256_*.png
  gd_bedrooms/     13,500  guided-diffusion_noise2img-lsunbedrooms256_*.png
  gd_churches/     13,500  guided-diffusion_noise2img-lsunchurches256_*.png

Generated images are found by scanning the given source folders
recursively and classified by file-name prefix (the prefixes above are the
file names of the released set); real images are every .jpg, .jpeg or .png
under --src_real. Files are symlinked by default (--copy copies them).
"""

import argparse
import os
import shutil
from pathlib import Path

PREFIXES = {
    "latent-diffusion_text2img": "ldm_text2img",
    "latent-diffusion_class2img": "ldm_class2img",
    "guided-diffusion_noise2img-ffhq256": "gd_ffhq",
    "guided-diffusion_noise2img-lsunbedrooms256": "gd_bedrooms",
    "guided-diffusion_noise2img-lsunchurches256": "gd_churches",
}
EXTS = (".png", ".jpg", ".jpeg")


def place(src, dst, copy):
    """Symlink or copy ``src`` to ``dst``; returns False when ``dst`` is already there."""
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and os.path.realpath(dst) != os.path.realpath(src):
            raise ValueError(f"two source files map to {dst}: {os.path.realpath(dst)} and {src}")
        if not dst.is_symlink() and os.path.getsize(dst) != os.path.getsize(src):
            raise ValueError(f"two source files map to {dst}; the second is {src}")
        return False
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src_fake", nargs="+", required=True, help="folder(s) holding the generated images")
    p.add_argument("--src_real", required=True, help="folder holding the real training images")
    p.add_argument("--dst_root", default="data/corvi_ldm_corpus")
    p.add_argument("--copy", action="store_true")
    args = p.parse_args(argv)

    dst = Path(args.dst_root)
    for name in ["real"] + list(PREFIXES.values()):
        (dst / name).mkdir(parents=True, exist_ok=True)
    counts = {name: 0 for name in ["real"] + list(PREFIXES.values())}
    unmatched = 0
    for folder in args.src_fake:
        for src in sorted(Path(folder).rglob("*")):
            if not src.is_file() or src.suffix.lower() not in EXTS:
                continue
            target = next((t for pre, t in PREFIXES.items() if src.name.startswith(pre)), None)
            if target is None:
                unmatched += 1
                continue
            counts[target] += place(src, dst / target / src.name, args.copy)
    for src in sorted(Path(args.src_real).rglob("*")):
        if src.is_file() and src.suffix.lower() in EXTS:
            counts["real"] += place(src, dst / "real" / src.name, args.copy)
    print("newly placed:", counts)
    print("in the corpus:", {name: sum(1 for _ in (dst / name).iterdir()) for name in counts})
    if unmatched:
        print(f"{unmatched} generated files did not match any known prefix and were skipped")


if __name__ == "__main__":
    main()
