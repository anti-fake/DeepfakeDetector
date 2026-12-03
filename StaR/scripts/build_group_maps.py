#!/usr/bin/env python3
"""Build a pseudo-label map for scripts/train_clip.py --pseudo_label_file.

The map is a JSON ``{path: group_id}`` over every generated image of the
training split, keyed by the dataset's own path strings, so pass the same
--data_root, --seed and --train_ratio that the training run will use.

  family   generator families (Table 4 of the paper):
           progan -> 0; adm, glide, vqdm -> 1; sdv4, wukong -> 2; midjourney -> 3.
           Four groups give an effective k of min(k, 4-1) = 3.
  kmeans   k-means (n_init 10, random_state 0) on the L2-normalized features of
           the generated training images under a CLIP-ERM warm-start checkpoint,
           one group per generator. Purity, NMI and ARI against the true
           generator labels are printed.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from star.data import GENIMAGE_GENERATORS, RealFakeDataset, clip_transform  # noqa: E402
from star.models import load_detector  # noqa: E402

FAMILY = {"progan": 0, "adm": 1, "glide": 1, "vqdm": 1, "sdv4": 2, "wukong": 2, "midjourney": 3}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=["family", "kmeans"], required=True)
    p.add_argument("--data_root", default="data/genimage")
    p.add_argument("--generators", default=",".join(GENIMAGE_GENERATORS))
    p.add_argument("--seed", type=int, default=42, help="split seed of the training run")
    p.add_argument("--train_ratio", type=float, default=0.5)
    p.add_argument("--output", required=True)
    p.add_argument("--ckpt", default=None, help="kmeans: CLIP-ERM checkpoint")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    generators = [g.strip() for g in args.generators.split(",")]
    ds = RealFakeDataset(args.data_root, generators, "train", args.train_ratio,
                         clip_transform(train=False), seed=args.seed)
    mapping = {}
    if args.kind == "family":
        for path, label, gen_idx in ds.samples:
            if label == 1:
                mapping[path] = FAMILY[generators[gen_idx]]
    else:
        if not args.ckpt:
            raise SystemExit("--ckpt is required for --kind kmeans")
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        model = load_detector("clip", args.ckpt, args.device)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)
        feats, gens, labels = [], [], []
        with torch.no_grad():
            for x, y, g in loader:
                _, f = model(x.to(args.device))
                feats.append(f.cpu().numpy())
                gens.append(np.asarray(g))
                labels.append(np.asarray(y))
        X, G, Y = np.concatenate(feats), np.concatenate(gens), np.concatenate(labels)
        fake = Y == 1
        Xf, Gf = X[fake], G[fake]
        Xn = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-8)
        nc = len(generators)
        C = KMeans(n_clusters=nc, n_init=10, random_state=0).fit(Xn).labels_
        purity = sum(np.bincount(Gf[C == c].astype(int)).max() for c in range(nc) if (C == c).any()) / len(Gf)
        print(f"k-means k={nc} on {len(Xf)} generated training images: purity {purity:.4f}, "
              f"NMI {normalized_mutual_info_score(Gf, C):.4f}, ARI {adjusted_rand_score(Gf, C):.4f}")
        for i, c in zip(np.where(fake)[0], C):
            path, label, _ = ds.samples[int(i)]
            mapping[path] = int(c)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(mapping, f)
    counts = {}
    for v in mapping.values():
        counts[v] = counts.get(v, 0) + 1
    print(f"saved {args.output}: {len(mapping)} entries, group sizes {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
