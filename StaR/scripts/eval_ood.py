#!/usr/bin/env python3
"""Evaluate a checkpoint on one OOD benchmark and write a JSON record.

Backbones: ``resnet`` (ResNet-50-NoDown, center crop of --crop_size at native
resolution), ``clip`` (Resize-224 bicubic, CenterCrop-224, CLIP
normalization). ``--jpeg_qf`` re-encodes every image as JPEG at that
quality after the geometric ops and before normalization (the paper ran this
for CLIP only).

Benchmark layouts (see DATA.md): ``flat`` = ``<root>/<folder>/*`` with the
real folder named real / 0_real / nature / original / authentic;
``wildrf`` = ``<root>/test/<platform>/{0_real,1_fake}/*``. When two real
folders hold the same files (LDM-FakeDetect) each image is counted once.
The reported number is ``overall_auc`` (real vs. all generated images). It
is computed from float32 sigmoid scores, which equal 1 for logits above
about 16.7, so such images tie.

Example:
  python scripts/eval_ood.py --backbone clip --model_path runs/clip_erm_seed42/best_model.pth \
      --ood_root data/synthbuster --dataset_format flat --output results/ood_clip_erm_seed42_synthbuster.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from star.data import clip_transform, collate_ood, make_ood_dataset, nodown_eval_transform  # noqa: E402
from star.metrics import ood_metrics  # noqa: E402
from star.models import load_detector  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", choices=["resnet", "clip"], required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--ood_root", required=True)
    p.add_argument("--dataset_format", choices=["flat", "wildrf"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--crop_size", type=int, default=200, help="resnet only")
    p.add_argument("--jpeg_qf", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


@torch.no_grad()
def run_model(model, loader, device):
    scores, labels, gens = [], [], []
    for images, y, g in loader:
        logits, _ = model(images.to(device))
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
        gens.extend(g)
    return np.concatenate(scores), np.concatenate(labels), gens


def main(argv=None):
    args = parse_args(argv)
    if args.backbone == "resnet":
        transform = nodown_eval_transform(args.crop_size, jpeg_qf=args.jpeg_qf)
    else:
        transform = clip_transform(train=False, jpeg_qf=args.jpeg_qf)
    dataset = make_ood_dataset(args.ood_root, args.dataset_format, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=collate_ood, pin_memory=True)
    print(f"loading {args.backbone} checkpoint {args.model_path}")
    model = load_detector(args.backbone, args.model_path, args.device)
    scores, labels, gens = run_model(model, loader, args.device)
    result = ood_metrics(scores, labels, gens)
    result["model_path"] = args.model_path
    result["ood_root"] = args.ood_root
    result["jpeg_qf"] = args.jpeg_qf
    print(f"overall AUC {result['overall_auc']:.4f}  ({result['n_real']} real, {result['n_fake']} generated)")
    for gen, auc in sorted(result["per_generator"].items()):
        print(f"  {gen}: {auc:.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
