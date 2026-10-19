#!/usr/bin/env python3
"""Aggregate instance-level GMC/baseline results across independent seeds."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_COLUMNS = ["n", "topology", "k", "average_cluster_size", "method", "solver_type"]
REQUIRED = GROUP_COLUMNS + [
    "instance_seed", "method_quality", "method_energy_gap",
    "method_normalized_energy_gap", "method_normalized_hamming_distance",
    "method_exact_solution", "random_quality_median", "improvement_index",
    "quality_difference", "quality_ratio", "quality_log_ratio",
]


def quantile(q: float):
    return lambda values: values.quantile(q)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate results across instance seeds")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = pd.read_csv(args.input_csv)
    missing = sorted(set(REQUIRED) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if data.empty:
        raise ValueError("Input CSV is empty")

    numeric = [column for column in REQUIRED if column not in {"topology", "method", "solver_type"}]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="raise")

    duplicate_key = ["n", "topology", "instance_seed", "k", "method", "solver_type"]
    duplicates = data.duplicated(duplicate_key, keep=False)
    if duplicates.any():
        rows = data.loc[duplicates, duplicate_key]
        raise ValueError(f"Duplicate instance-level rows:\n{rows.to_string(index=False)}")

    grouped = data.groupby(GROUP_COLUMNS, dropna=False, sort=True)
    result = grouped.agg(
        n_instances=("instance_seed", "nunique"),
        method_quality_median=("method_quality", "median"),
        method_quality_q25=("method_quality", quantile(0.25)),
        method_quality_q75=("method_quality", quantile(0.75)),
        method_quality_mean=("method_quality", "mean"),
        method_quality_std=("method_quality", "std"),
        method_energy_gap_median=("method_energy_gap", "median"),
        method_normalized_energy_gap_median=("method_normalized_energy_gap", "median"),
        method_hamming_median=("method_normalized_hamming_distance", "median"),
        random_quality_median=("random_quality_median", "median"),
        improvement_index_median=("improvement_index", "median"),
        improvement_index_q25=("improvement_index", quantile(0.25)),
        improvement_index_q75=("improvement_index", quantile(0.75)),
        quality_difference_median=("quality_difference", "median"),
        quality_ratio_median=("quality_ratio", "median"),
        quality_ratio_q25=("quality_ratio", quantile(0.25)),
        quality_ratio_q75=("quality_ratio", quantile(0.75)),
        quality_log_ratio_median=("quality_log_ratio", "median"),
        quality_log_ratio_q25=("quality_log_ratio", quantile(0.25)),
        quality_log_ratio_q75=("quality_log_ratio", quantile(0.75)),
        fraction_improved=("quality_difference", lambda values: float(np.mean(values > 0))),
        exact_solution_rate=("method_exact_solution", "mean"),
    ).reset_index()
    result["method_quality_std"] = result["method_quality_std"].fillna(0.0)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(result)} configuration-level rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
