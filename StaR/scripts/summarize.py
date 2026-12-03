#!/usr/bin/env python3
"""Summarize evaluation JSONs: per-run averages, mean and SD across runs, and a comparison of two sets of runs.

Expects the files written by scripts/eval_ood.py, named
``<results_dir>/ood_<run>_<bench>.json``; the pooled ``overall_auc`` is used.

  python scripts/summarize.py --results_dir results \
      --runs <method run> <method run> ... \
      --benches synthbuster wildrf cocoai_val ldmfakedetect \
      [--compare_runs <baseline run> <baseline run> ...]

Prints every run's per-benchmark AUC and its average over the listed
benchmarks (Avg.(4) with the paper's four, Avg.(6) with the six of the main
table), then mean and SD (ddof 1) across runs. With --compare_runs it also
prints the two-sided Welch t-test of the averages and the one-sided F-test
of var(compare_runs) > var(runs), i.e. baseline variance over method
variance as in the paper. No multiple-comparison correction is applied. A
missing result file is an error unless --allow_missing is given.
"""

import argparse
import json
import os

import numpy as np
from scipy import stats

CLIP4 = ["synthbuster", "wildrf", "cocoai_val", "ldmfakedetect"]
RESNET4 = ["synthbuster", "wildrf", "cocoai_val", "genimage"]
MAIN6 = ["synthbuster", "wildrf", "cocoai_val", "ldmfakedetect", "chameleon", "commfor"]


def load(results_dir, run, bench, field):
    path = os.path.join(results_dir, f"ood_{run}_{bench}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)[field]


def run_table(results_dir, runs, benches, field, allow_missing):
    rows, avgs = [], []
    for run in runs:
        vals = [load(results_dir, run, b, field) for b in benches]
        if any(v is None for v in vals):
            missing = [b for b, v in zip(benches, vals) if v is None]
            if not allow_missing:
                raise FileNotFoundError(f"{run}: no result for {missing} in {results_dir}")
            print(f"  {run}: missing {missing}, skipped")
            continue
        rows.append((run, vals, float(np.mean(vals))))
        avgs.append(float(np.mean(vals)))
    return rows, np.array(avgs)


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def print_runs(name, rows, avgs, benches):
    print(f"\n{name}  (n={len(rows)})")
    print("  run".ljust(52) + "".join(b[:13].rjust(14) for b in benches) + f"  Avg.({len(benches)})")
    for run, vals, avg in rows:
        print("  " + run[:50].ljust(50) + "".join(f"{v:14.4f}" for v in vals) + f"  {avg:.4f}")
    if rows:
        per_bench = np.array([r[1] for r in rows])
        print("  mean".ljust(52) + "".join(f"{m:14.4f}" for m in per_bench.mean(0)) + f"  {avgs.mean():.4f}")
        print("  SD (ddof 1)".ljust(52) + "".join(f"{sd(per_bench[:, i]):14.4f}" for i in range(len(benches)))
              + f"  {sd(avgs):.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--runs", nargs="+", required=True, help="runs of the method")
    p.add_argument("--benches", nargs="+", default=CLIP4,
                   help=f"default {CLIP4}; ResNet uses {RESNET4}; main table {MAIN6}")
    p.add_argument("--compare_runs", nargs="+", default=None, help="runs of the baseline")
    p.add_argument("--field", default="overall_auc")
    p.add_argument("--allow_missing", action="store_true", help="skip runs with a missing result file")
    args = p.parse_args(argv)

    rows, a = run_table(args.results_dir, args.runs, args.benches, args.field, args.allow_missing)
    print_runs("runs", rows, a, args.benches)
    if args.compare_runs:
        rows_b, b = run_table(args.results_dir, args.compare_runs, args.benches, args.field, args.allow_missing)
        print_runs("compare_runs", rows_b, b, args.benches)
        if len(a) < 2 or len(b) < 2:
            print("\nneed at least two runs in each set for the tests")
        else:
            va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
            print(f"\nAvg. difference runs - compare_runs: {(a.mean() - b.mean()) * 100:+.2f} points")
            if va > 0 or vb > 0:
                t = stats.ttest_ind(a, b, equal_var=False)
                print(f"Welch two-sided t={t.statistic:.3f}, p={t.pvalue:.4f}")
            if va > 0 and vb > 0:
                F = float(vb / va)
                pF = float(stats.f.sf(F, len(b) - 1, len(a) - 1))
                print(f"variance ratio var(compare_runs)/var(runs) = {F:.3f}; one-sided F-test p={pF:.4f} "
                      f"(SD ratio {np.sqrt(F):.2f}x)")
            else:
                print("a variance is zero, F-test skipped")


if __name__ == "__main__":
    main()
