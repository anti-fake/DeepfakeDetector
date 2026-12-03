"""AUC metrics: per-generator (real vs. one generator) and pooled (real vs. all)."""

import numpy as np
from sklearn.metrics import roc_auc_score


def in_domain_auc(scores, labels, gen_indices, generators):
    """Per-generator AUC on the validation split of the training corpus, plus mean and SD
    (population SD, as printed by the training scripts)."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    gen_indices = np.asarray(gen_indices)
    real_scores = scores[labels == 0]
    results = {}
    for gen_idx, gen in enumerate(generators):
        fake_scores = scores[gen_indices == gen_idx]
        if len(fake_scores) == 0:
            continue
        y = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
        s = np.concatenate([real_scores, fake_scores])
        results[gen] = float(roc_auc_score(y, s))
    if results:
        vals = list(results.values())
        results["mean"] = float(np.mean(vals))
        results["std"] = float(np.std(vals))
    return results


def ood_metrics(scores, labels, gen_names):
    """The evaluation record written by scripts/eval_ood.py.

    ``overall_auc`` (real vs. every generated image pooled) is the number the
    paper reports; ``per_generator`` holds real-vs-one-generator AUCs (for the
    wildrf layout: generated images of one platform against all real images)
    and ``mean_auc`` their unweighted mean.
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    gen_names = list(gen_names)
    real_mask = labels == 0
    real_scores = scores[real_mask]

    per_gen = {}
    for gen in sorted(set(g for g in gen_names if g != "real")):
        gen_mask = np.array([g == gen for g in gen_names]) & ~real_mask
        fake_scores = scores[gen_mask]
        if len(fake_scores) == 0:
            continue
        y = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
        s = np.concatenate([real_scores, fake_scores])
        per_gen[gen] = float(roc_auc_score(y, s))

    return {
        "overall_auc": float(roc_auc_score(labels, scores)),
        "per_generator": per_gen,
        "mean_auc": float(np.mean(list(per_gen.values()))) if per_gen else 0.0,
        "n_real": int(real_mask.sum()),
        "n_fake": int((~real_mask).sum()),
    }
