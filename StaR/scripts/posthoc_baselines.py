#!/usr/bin/env python3
"""Post-hoc projection baselines on frozen ERM features: LDA, SLDA, TSLDA and LEACE-style.

For every ERM checkpoint: extract penultimate features of one training
split of the corpus (``--seed``, 42 in the paper, for all checkpoints; same
ratio as training), form one centroid per generator (plain mean of its
generated images), compute the LDA basis and leave-one-out stability scores
once, then evaluate on each OOD benchmark

  erm    the trained classifier weight w as is
  lda    w projected off all directions
  slda   w projected off the directions scaled by (1 - s_i) (the scale enters squared)
  tslda  w projected off the directions with s_i < --tslda_threshold (0.5 in the paper)
  leace  features projected off all directions, then a logistic-regression probe
         refit on the projected training features

Scores are feature dot products (no bias; AUC is invariant to it). Output: a
CSV with one row per (checkpoint, benchmark, method).

The ResNet variant takes min(k, K) full-set directions, one more than the
rank of the centered centroids, and min(k, K-1) per leave-one-out subset.
The CLIP variant takes min(k, K-1) and min(k, K-2).
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from star.data import (CORVI_LDM_GENERATORS, GENIMAGE_GENERATORS, RealFakeDataset, clip_transform,  # noqa: E402
                       collate_ood, make_ood_dataset, nodown_eval_transform)
from star.models import load_detector  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", choices=["resnet", "clip"], required=True)
    p.add_argument("--erm_ckpts", nargs="+", required=True)
    p.add_argument("--train_root", required=True)
    p.add_argument("--generators", default=None, help="default: the backbone's paper corpus")
    p.add_argument("--train_ratio", type=float, default=None, help="default 0.9 (resnet) / 0.5 (clip)")
    p.add_argument("--seed", type=int, default=42, help="seed of the training split used for the features")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--tslda_threshold", type=float, default=0.5)
    p.add_argument("--ood", nargs="+", required=True, help="entries <name>:<root>:<flat|wildrf>")
    p.add_argument("--crop_size", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def lda_and_stability(cent, k, backbone):
    """LDA basis of the centroids and leave-one-out stability."""
    K = cent.shape[0]
    k_full = min(k, K) if backbone == "resnet" else min(k, K - 1)
    d = cent - cent.mean(0)
    Vf = np.linalg.svd(d, full_matrices=False)[2][:k_full]
    stab = np.ones(k_full)
    for j in range(K):
        keep = np.delete(cent, j, 0)
        k_sub = min(k_full, K - 1) if backbone == "resnet" else min(k, K - 2)
        Vs = np.linalg.svd(keep - keep.mean(0), full_matrices=False)[2][:k_sub]
        stab = np.minimum(stab, np.abs(Vf @ Vs.T).max(1))
    return Vf, stab


def project_away(w, V):
    return w - V.T @ (V @ w)


def auc_w(feats, labels, w):
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, feats @ w))


@torch.no_grad()
def extract(model, loader, device):
    feats, labels, gens = [], [], []
    for batch in loader:
        x, y, g = batch[0], batch[1], batch[2]
        _, f = model(x.to(device))
        feats.append(f.cpu().numpy())
        labels.extend(np.asarray(y).tolist())
        gens.extend(np.asarray(g).tolist() if not isinstance(g, list) else g)
    return np.concatenate(feats), np.array(labels), gens


def main(argv=None):
    args = parse_args(argv)
    resnet = args.backbone == "resnet"
    generators = (args.generators.split(",") if args.generators
                  else (CORVI_LDM_GENERATORS if resnet else GENIMAGE_GENERATORS))
    train_ratio = args.train_ratio if args.train_ratio is not None else (0.9 if resnet else 0.5)
    tf = nodown_eval_transform(args.crop_size) if resnet else clip_transform(train=False)
    specs = []
    for s in args.ood:
        name, root, fmt = s.rsplit(":", 2)
        specs.append((name, root, fmt))

    missing = [c for c in args.erm_ckpts if not os.path.isfile(c)]
    if missing:
        raise FileNotFoundError(f"checkpoints not found: {missing}")
    train_ds = RealFakeDataset(args.train_root, generators, "train", train_ratio, tf, seed=args.seed)
    ood_sets = [(name, make_ood_dataset(root, fmt, tf)) for name, root, fmt in specs]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    rows = []
    for ci, ckpt in enumerate(args.erm_ckpts):
        print(f"=== checkpoint {ci}: {ckpt}", flush=True)
        model = load_detector(args.backbone, ckpt, args.device)
        tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True)
        Ft, Lt, Gt = extract(model, tl, args.device)
        Gt = np.array(Gt)
        fake = Lt == 1
        cent = np.stack([Ft[fake & (Gt == g)].mean(0) for g in range(len(generators))])
        V, stab = lda_and_stability(cent, args.k, args.backbone)
        print(f"  k={V.shape[0]} stability={np.round(stab, 3).tolist()}", flush=True)
        Ft_leace = Ft - Ft @ V.T @ V
        leace_probe = LogisticRegression(max_iter=2000, C=1.0).fit(Ft_leace, Lt)
        w = model.get_fc_weight().detach().cpu().numpy().reshape(-1)
        unstable = stab < args.tslda_threshold
        for name, ds in ood_sets:
            dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            collate_fn=collate_ood, pin_memory=True)
            Fo, Lo, _ = extract(model, dl, args.device)
            res = {
                "erm": auc_w(Fo, Lo, w),
                "lda": auc_w(Fo, Lo, project_away(w, V)),
                "slda": auc_w(Fo, Lo, project_away(w, V * (1.0 - stab[:, None]))),
                "tslda": auc_w(Fo, Lo, project_away(w, V[unstable]) if unstable.any() else w.copy()),
                "leace": (float(roc_auc_score(Lo, leace_probe.decision_function(Fo - Fo @ V.T @ V)))
                          if len(set(Lo.tolist())) >= 2 else float("nan")),
            }
            for m, a in res.items():
                rows.append({"ckpt_idx": ci, "ckpt": ckpt, "ood": name, "method": m, "auc": a})
                print(f"  {name}/{m}: {a:.4f}", flush=True)
        with open(args.output, "w", newline="") as f:   # rewritten after every checkpoint
            wcsv = csv.DictWriter(f, fieldnames=["ckpt_idx", "ckpt", "ood", "method", "auc"])
            wcsv.writeheader()
            wcsv.writerows(rows)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
