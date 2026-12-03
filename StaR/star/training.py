"""Training-loop pieces shared by scripts/train_resnet.py and scripts/train_clip.py."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .metrics import in_domain_auc
from .regularizer import StaRRegularizer


def add_star_arguments(parser):
    """Regularizer flags shared by both backbones.

    k, momentum and update_interval default to the paper's values; lambda and
    the form are set per configuration in configs/.
    """
    g = parser.add_argument_group("StaR")
    g.add_argument("--lambda_star", type=float, default=0.0,
                   help="penalty weight lambda; 0 trains the plain ERM baseline")
    g.add_argument("--k", type=int, default=5, help="number of directions (capped at K-1)")
    g.add_argument("--momentum", type=float, default=0.99, help="centroid EMA momentum alpha")
    g.add_argument("--update_interval", type=int, default=10,
                   help="recompute interval Delta, in batches")
    g.add_argument("--threshold", type=float, default=None,
                   help="threshold t of the thresholded form 1[s<t]; omit for the continuous form max(1-s,0)")
    g.add_argument("--stability_agg", choices=["min", "mean"], default="min",
                   help="aggregation over leave-one-out subsets (paper default: min)")
    g.add_argument("--reverse_stability", action="store_true",
                   help="ablation: penalize the stable directions instead (anti-StaR)")
    g.add_argument("--random_directions", action="store_true",
                   help="ablation: random orthonormal directions instead of the LDA basis")
    g.add_argument("--perpendicular_directions", action="store_true",
                   help="ablation: random directions perpendicular to the LDA basis")
    g.add_argument("--uniform_weights", action="store_true",
                   help="ablation: weight 1 on every direction (no stability weighting)")
    g.add_argument("--head_l2", type=float, default=0.0,
                   help="control: plain L2 on the classifier weight vector (bias excluded)")
    return parser


def build_regularizer(args, n_generators, feature_dim, device):
    return StaRRegularizer(
        n_generators=n_generators, feature_dim=feature_dim, k=args.k,
        momentum=args.momentum, update_interval=args.update_interval,
        threshold=args.threshold, stability_agg=args.stability_agg,
        reverse=args.reverse_stability, random_directions=args.random_directions,
        perpendicular=args.perpendicular_directions, uniform=args.uniform_weights,
        device=device,
    )


def seed_everything(seed):
    """Seeds Python's ``random``, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, reg, lambda_star, device,
                    head_l2=0.0, always_run_regularizer=False):
    """One pass over the loader.

    With ``always_run_regularizer`` (the ResNet script) the centroids are
    updated and the penalty computed even at lambda 0; the CLIP script skips
    the regularizer at lambda 0.
    """
    model.train()
    total = {"loss": 0.0, "bce": 0.0, "star": 0.0}
    n_batches = 0
    for batch_idx, (images, labels, gen_indices) in enumerate(loader):
        images = images.to(device)
        labels = labels.float().to(device)
        gen_indices = gen_indices.to(device)

        logits, features = model(images)
        loss_bce = criterion(logits, labels)

        penalty = torch.tensor(0.0, device=device)
        fc_weight = model.get_fc_weight()
        if always_run_regularizer or lambda_star > 0:
            reg.update_centroids(features, gen_indices)
            if batch_idx % reg.update_interval == 0:
                reg.recompute()
            penalty = reg.penalty(fc_weight)

        loss = loss_bce + lambda_star * penalty
        if head_l2 > 0:
            loss = loss + head_l2 * (fc_weight ** 2).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total["loss"] += loss.item()
        total["bce"] += loss_bce.item()
        total["star"] += penalty.item()
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in total.items()}


@torch.no_grad()
def evaluate_in_domain(model, loader, device, generators):
    model.eval()
    scores, labels, gens = [], [], []
    for images, y, g in loader:
        logits, _ = model(images.to(device))
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
        gens.append(g.numpy())
    return in_domain_auc(np.concatenate(scores), np.concatenate(labels), np.concatenate(gens), generators)


def print_epoch(epoch, epochs, train_metrics, val, elapsed, reg=None, generators=()):
    print(f"  Epoch {epoch:3d}/{epochs}  loss={train_metrics['loss']:.4f} "
          f"(bce={train_metrics['bce']:.4f} star={train_metrics['star']:.4f})  "
          f"val_AUC={val.get('mean', 0):.4f}+/-{val.get('std', 0):.4f}  [{elapsed:.1f}s]")
    if epoch % 5 == 0 or epoch == epochs - 1:
        for gen in generators:
            if gen in val:
                print(f"     {gen:14s}: {val[gen]:.4f}")
        if reg is not None and reg.weights is not None:
            print(f"    stability scores: {', '.join(f'{s:.3f}' for s in reg.stabilities.tolist())}")
            print(f"    penalty weights:  {', '.join(f'{w:.3f}' for w in reg.weights.cpu().tolist())}")
    sys.stdout.flush()


def save_checkpoint(path, model, epoch, val, args, reg=None):
    ck = {"epoch": epoch, "model_state_dict": model.state_dict(),
          "val_results": val, "config": vars(args)}
    if reg is not None:
        ck.update(reg.state_dict())
    torch.save(ck, path)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def make_exp_dir(args):
    exp_dir = Path(args.output_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    write_json(exp_dir / "config.json", vars(args))
    return exp_dir


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.t0


def loader_kwargs(num_workers, pin_memory=True):
    persistent = num_workers > 0
    kw = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent)
    if persistent:
        kw["prefetch_factor"] = 4
    return kw

