#!/usr/bin/env python3
"""Run seed-level paired statistical tests for GMC versus random clustering."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

GROUP_COLUMNS = ["n", "topology", "k", "average_cluster_size", "method", "solver_type"]
REQUIRED = GROUP_COLUMNS + ["instance_seed", "quality_difference", "quality_ratio", "quality_log_ratio"]


def bootstrap_ci(values: np.ndarray, statistic, confidence: float,
                 samples: int, rng: np.random.Generator) -> tuple[float, float]:
    if values.size == 0:
        return np.nan, np.nan
    indices = rng.integers(0, values.size, size=(samples, values.size))
    estimates = np.asarray([statistic(values[index]) for index in indices], dtype=float)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1.0 - alpha))


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p_values))
    if valid.size == 0:
        return adjusted
    ordered = valid[np.argsort(p_values[valid])]
    ranked = p_values[ordered] * valid.size / np.arange(1, valid.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[ordered] = np.minimum(ranked, 1.0)
    return adjusted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed-level statistical tests")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--random-seed", type=int, default=12345)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.bootstrap_samples <= 0 or not 0 < args.confidence < 1 or not 0 < args.alpha < 1:
        raise ValueError("Invalid bootstrap, confidence, or alpha parameter")

    data = pd.read_csv(args.input_csv)
    missing = sorted(set(REQUIRED) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if data.empty:
        raise ValueError("Input CSV is empty")

    rng = np.random.default_rng(args.random_seed)
    output = []
    for group_key, group in data.groupby(GROUP_COLUMNS, dropna=False, sort=True):
        differences = pd.to_numeric(group["quality_difference"], errors="raise").to_numpy(float)
        ratios = pd.to_numeric(group["quality_ratio"], errors="raise").to_numpy(float)
        log_ratios = pd.to_numeric(group["quality_log_ratio"], errors="raise").to_numpy(float)
        if not (np.all(np.isfinite(differences)) and np.all(np.isfinite(ratios)) and np.all(np.isfinite(log_ratios))):
            raise ValueError(f"Non-finite values in group {group_key}")

        diff_low, diff_high = bootstrap_ci(
            differences, np.median, args.confidence, args.bootstrap_samples, rng)
        ratio_low, ratio_high = bootstrap_ci(
            ratios, np.median, args.confidence, args.bootstrap_samples, rng)
        log_low, log_high = bootstrap_ci(
            log_ratios, np.median, args.confidence, args.bootstrap_samples, rng)

        nonzero = differences[differences != 0]
        if nonzero.size:
            test = wilcoxon(nonzero, alternative="greater", zero_method="wilcox", method="auto")
            wilcoxon_stat, wilcoxon_p = float(test.statistic), float(test.pvalue)
            sign_p = float(binomtest(int(np.count_nonzero(nonzero > 0)), nonzero.size,
                                     p=0.5, alternative="greater").pvalue)
        else:
            wilcoxon_stat, wilcoxon_p, sign_p = 0.0, 1.0, 1.0

        row = dict(zip(GROUP_COLUMNS, group_key))
        row.update({
            "n_instances": int(group["instance_seed"].nunique()),
            "n_improved": int(np.count_nonzero(differences > 0)),
            "n_equal": int(np.count_nonzero(differences == 0)),
            "n_worse": int(np.count_nonzero(differences < 0)),
            "fraction_improved": float(np.mean(differences > 0)),
            "median_quality_difference": float(np.median(differences)),
            "difference_ci_lower": diff_low,
            "difference_ci_upper": diff_high,
            "median_quality_ratio": float(np.median(ratios)),
            "ratio_ci_lower": ratio_low,
            "ratio_ci_upper": ratio_high,
            "median_quality_log_ratio": float(np.median(log_ratios)),
            "log_ratio_ci_lower": log_low,
            "log_ratio_ci_upper": log_high,
            "wilcoxon_statistic": wilcoxon_stat,
            "wilcoxon_p_value": wilcoxon_p,
            "sign_test_p_value": sign_p,
        })
        output.append(row)

    result = pd.DataFrame(output)
    result["wilcoxon_p_adjusted_bh"] = np.nan
    result["sign_test_p_adjusted_bh"] = np.nan
    for _, indexes in result.groupby("solver_type", dropna=False).groups.items():
        index_list = list(indexes)
        result.loc[index_list, "wilcoxon_p_adjusted_bh"] = benjamini_hochberg(
            result.loc[index_list, "wilcoxon_p_value"].to_numpy(float)
        )
        result.loc[index_list, "sign_test_p_adjusted_bh"] = benjamini_hochberg(
            result.loc[index_list, "sign_test_p_value"].to_numpy(float)
        )
    result["statistically_significant"] = (
        (result["difference_ci_lower"] > 0)
        & (result["wilcoxon_p_adjusted_bh"] < args.alpha)
    ).astype(int)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(result)} statistical-test rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
