#!/usr/bin/env python3
"""Fine-tune CLIP ViT-L/14 on the GenImage corpus with StaR.

Paper recipe (see configs/clip_*.sh): AdamW, classifier lr 2e-4, backbone
lr 2e-5 (0.1x), weight decay 5e-4, 20 epochs, batch 32, class-balanced
sampler, 50/50 split, Resize-224 / CenterCrop-224 / horizontal flip.

* ``--lambda_star 0`` trains the CLIP-ERM warm start; the regularizer is
  then skipped.
* Two-stage StaR passes ``--init_from <erm_run>/best_model.pth`` (weights
  only; optimizer, centroids and schedule start fresh).
* The paper evaluates ``best_model.pth`` (highest mean validation AUC).
* The ``mlp.fc1`` and ``mlp.fc2`` weights of every transformer block stay
  frozen (see ``CLIPDetector.backbone_parameters``).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from star.data import GENIMAGE_GENERATORS, RealFakeDataset, clip_transform, make_balanced_sampler  # noqa: E402
from star.models import CLIPDetector, init_from_checkpoint  # noqa: E402
from star.training import (Timer, add_star_arguments, build_regularizer, evaluate_in_domain,  # noqa: E402
                           loader_kwargs, make_exp_dir, print_epoch, save_checkpoint,
                           seed_everything, train_one_epoch, write_json)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/genimage")
    p.add_argument("--generators", default=",".join(GENIMAGE_GENERATORS),
                   help="comma-separated generator folder names (label = position in this list)")
    p.add_argument("--output_dir", default="runs")
    p.add_argument("--exp_name", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4, help="classifier lr; the backbone uses 0.1x")
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--train_ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42, help="model initialization and train/validation split")
    p.add_argument("--init_from", default=None, help="warm start (CLIP-ERM checkpoint), weights only")
    p.add_argument("--pseudo_label_file", default=None,
                   help="JSON {path: group_id} replacing the generator ids of the generated training "
                        "images (family or k-means labels); build with scripts/build_group_maps.py "
                        "using the same --data_root, --seed and --train_ratio")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    add_star_arguments(p)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    exp_dir = make_exp_dir(args)
    generators = [g.strip() for g in args.generators.split(",")]
    form = "thresholded" if args.threshold is not None else "continuous"
    kind = f"StaR ({form})" if args.lambda_star > 0 else "ERM"
    print(f"CLIP {kind}: {args.exp_name}  lambda={args.lambda_star} k={args.k} "
          f"t={args.threshold} seed={args.seed}\n  generators: {generators}")

    train_ds = RealFakeDataset(args.data_root, generators, "train", args.train_ratio,
                               clip_transform(train=True), seed=args.seed,
                               pseudo_label_file=args.pseudo_label_file)
    val_ds = RealFakeDataset(args.data_root, generators, "val", args.train_ratio,
                             clip_transform(train=False), seed=args.seed)
    n_real = sum(1 for s in train_ds.samples if s[1] == 0)
    print(f"  train {len(train_ds)} ({n_real} real / {len(train_ds) - n_real} generated), val {len(val_ds)}")

    kw = loader_kwargs(args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=make_balanced_sampler(train_ds),
                              drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw)

    model = CLIPDetector().to(args.device)
    if args.init_from:
        init_from_checkpoint(model, args.init_from, args.device)
    optimizer = optim.AdamW([
        {"params": model.backbone_parameters(), "lr": args.lr * 0.1},
        {"params": list(model.fc.parameters()), "lr": args.lr},
    ], weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    n_train = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
    print(f"  parameters in the optimizer: {n_train:,} / {sum(p.numel() for p in model.parameters()):,}")

    reg = build_regularizer(args, n_generators=len(generators),
                            feature_dim=model.fc.in_features, device=args.device)

    history, best_auc, best_epoch = [], float("-inf"), -1
    val = {}
    for epoch in range(args.epochs):
        with Timer() as t:
            train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, reg,
                                            args.lambda_star, args.device, head_l2=args.head_l2,
                                            always_run_regularizer=False)
            val = evaluate_in_domain(model, val_loader, args.device, generators)
        history.append({"epoch": epoch, "train": train_metrics, "val": val, "time": t.elapsed,
                        "star": reg.epoch_summary()})
        print_epoch(epoch, args.epochs, train_metrics, val, t.elapsed, reg, generators)

        if val.get("mean", 0) > best_auc:
            best_auc, best_epoch = val["mean"], epoch
            save_checkpoint(exp_dir / "best_model.pth", model, epoch, val, args, reg)

    save_checkpoint(exp_dir / "final_model.pth", model, args.epochs - 1, val, args, reg)
    write_json(exp_dir / "history.json", history)
    print(f"done; best validation epoch {best_epoch} (mean AUC {best_auc:.4f}); outputs in {exp_dir}")


if __name__ == "__main__":
    main()
