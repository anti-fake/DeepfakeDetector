#!/usr/bin/env python3
"""Train ResNet-50-NoDown on the Corvi-LDM corpus with StaR (lambda 0 gives the ERM baseline).

Paper recipe (see configs/resnet_*.sh): Adam, lr 1e-4, weight decay 0, 20
epochs, batch 64, ImageNet V1 initialization, the Corvi et al. training
augmentation at native resolution followed by a random 200x200 crop,
class-balanced sampler, 90/10 split. The paper evaluates ``final_model.pth``
for this backbone.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from star.data import (CORVI_LDM_GENERATORS, RealFakeDataset, make_balanced_sampler,  # noqa: E402
                       nodown_train_transform, nodown_val_transform)
from star.models import ResNetNoDownDetector, init_from_checkpoint  # noqa: E402
from star.training import (Timer, add_star_arguments, build_regularizer, evaluate_in_domain,  # noqa: E402
                           loader_kwargs, make_exp_dir, print_epoch, save_checkpoint,
                           seed_everything, train_one_epoch, write_json)

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/corvi_ldm_corpus")
    p.add_argument("--generators", default=",".join(CORVI_LDM_GENERATORS),
                   help="comma-separated generator folder names (label = position in this list)")
    p.add_argument("--output_dir", default="runs")
    p.add_argument("--exp_name", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--train_ratio", type=float, default=0.9)
    p.add_argument("--crop_size", type=int, default=200)
    p.add_argument("--seed", type=int, default=42, help="model initialization and train/validation split")
    p.add_argument("--init_from", default=None,
                   help="warm start from a checkpoint of this script (model weights only)")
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
    print(f"ResNet-50-NoDown {kind}: {args.exp_name}  lambda={args.lambda_star} k={args.k} "
          f"t={args.threshold} seed={args.seed}\n  generators: {generators}")

    train_ds = RealFakeDataset(args.data_root, generators, "train", args.train_ratio,
                               nodown_train_transform(args.crop_size), seed=args.seed)
    val_ds = RealFakeDataset(args.data_root, generators, "val", args.train_ratio,
                             nodown_val_transform(args.crop_size), seed=args.seed)
    n_real = sum(1 for s in train_ds.samples if s[1] == 0)
    print(f"  train {len(train_ds)} ({n_real} real / {len(train_ds) - n_real} generated), val {len(val_ds)}")

    kw = loader_kwargs(args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=make_balanced_sampler(train_ds),
                              drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **kw)

    model = ResNetNoDownDetector(pretrained=True).to(args.device)
    if args.init_from:
        init_from_checkpoint(model, args.init_from, args.device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    reg = build_regularizer(args, n_generators=len(generators), feature_dim=2048, device=args.device)

    history, val = [], {}
    for epoch in range(args.epochs):
        with Timer() as t:
            train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, reg,
                                            args.lambda_star, args.device, head_l2=args.head_l2,
                                            always_run_regularizer=True)
            val = evaluate_in_domain(model, val_loader, args.device, generators)
        history.append({"epoch": epoch, "train": train_metrics, "val": val, "time": t.elapsed,
                        "star": reg.epoch_summary()})
        print_epoch(epoch, args.epochs, train_metrics, val, t.elapsed, reg, generators)

    save_checkpoint(exp_dir / "final_model.pth", model, args.epochs - 1, val, args, reg)
    write_json(exp_dir / "history.json", history)
    print(f"done; outputs in {exp_dir}")


if __name__ == "__main__":
    main()
