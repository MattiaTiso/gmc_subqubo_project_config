#!/usr/bin/env python3
"""Create one instance-level row for a GMC result and its balanced random baseline."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HAMMING_KEYS = ("normalized_hamming_distance_from_planted",)
DETAIL_FIELDS = [
    "experiment_id", "n", "instance_seed", "topology", "k",
    "average_cluster_size", "method", "solver_type", "run_type", "run_id", "source_file",
    "energy_gap", "normalized_hamming_distance", "frobenius_norm",
    "normalized_energy_gap", "quality",
]
SUMMARY_FIELDS = [
    "experiment_id", "n", "instance_seed", "topology", "k",
    "average_cluster_size", "method", "solver_type", "method_quality", "method_energy_gap",
    "method_normalized_energy_gap", "method_normalized_hamming_distance",
    "method_exact_solution", "random_quality_mean", "random_quality_median",
    "random_quality_std", "random_quality_q25", "random_quality_q75",
    "random_quality_min", "random_quality_max", "quality_difference",
    "quality_ratio", "quality_log_ratio", "improvement_index", "percentile",
    "empirical_p_value", "n_random_runs", "frobenius_norm", "gap_normalization",
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return data


def extract_metrics(results: dict[str, Any]) -> tuple[float, float]:
    metrics = results.get("global_metrics", results)
    if "energy_gap" not in metrics:
        raise KeyError("Missing energy_gap")
    hamming = next((metrics[key] for key in HAMMING_KEYS if key in metrics), None)
    if hamming is None:
        raise KeyError("Missing normalized_hamming_distance_from_planted")
    gap, hamming = float(metrics["energy_gap"]), float(hamming)
    if not math.isfinite(gap) or not math.isfinite(hamming):
        raise ValueError("Non-finite metric")
    if gap < -1e-9:
        raise ValueError(f"Negative energy gap: {gap}")
    gap = 0.0 if abs(gap) <= 1e-9 else gap
    if not 0.0 <= hamming <= 1.0:
        raise ValueError(f"Normalized Hamming distance outside [0,1]: {hamming}")
    return gap, hamming


def find_matrix(npz: np.lib.npyio.NpzFile, requested: str | None) -> tuple[str, np.ndarray]:
    if requested:
        if requested not in npz.files:
            raise KeyError(f"Matrix key {requested!r} not found; available: {npz.files}")
        return requested, np.asarray(npz[requested], dtype=float)
    for key in ("Q", "qubo", "matrix", "posiform"):
        if key in npz.files:
            candidate = np.asarray(npz[key])
            if candidate.ndim == 2 and candidate.shape[0] == candidate.shape[1]:
                return key, candidate.astype(float)
    candidates = []
    for key in npz.files:
        candidate = np.asarray(npz[key])
        if candidate.ndim == 2 and candidate.shape[0] == candidate.shape[1]:
            candidates.append((key, candidate.astype(float)))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError("No square matrix found in NPZ")
    raise ValueError(f"Multiple square matrices found; use --matrix-key: {[x[0] for x in candidates]}")


def matrix_information(path: Path, key: str | None) -> tuple[float, int, str]:
    if not path.is_file():
        raise FileNotFoundError(f"NPZ file not found: {path}")
    with np.load(path, allow_pickle=False) as npz:
        matrix_key, matrix = find_matrix(npz, key)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Q contains NaN or infinity")
    norm = float(np.linalg.norm(matrix, ord="fro"))
    if norm <= 0:
        raise ValueError("Frobenius norm must be positive")
    return norm, int(matrix.shape[0]), matrix_key


def quality(gap: float, hamming: float, norm: float, n: int,
            divide_by_n: bool) -> tuple[float, float]:
    normalized_gap = gap / (norm * n if divide_by_n else norm)
    return normalized_gap, normalized_gap * hamming


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def select_rows(rows: Iterable[dict[str, str]], experiment_id: str,
                k: int) -> list[dict[str, str]]:
    selected = []
    for line, row in enumerate(rows, start=2):
        if row.get("status", "success").strip() != "success":
            continue
        if row.get("experiment_id", "").strip() != experiment_id:
            continue
        try:
            row_k = int(row["k"])
        except (KeyError, TypeError, ValueError):
            print(f"Warning: invalid k at CSV line {line}", file=sys.stderr)
            continue
        if row_k == k:
            selected.append(row)
    return selected


def resolve(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def random_metrics(row: dict[str, str], root: Path) -> tuple[float, float, str]:
    result_name = row.get("dwave_results_file", "").strip()
    if result_name:
        result_path = resolve(result_name, root)
        if result_path.is_file():
            gap, hamming = extract_metrics(load_json(result_path))
            return gap, hamming, str(result_path)
    return (float(row["energy_gap"]), float(row["normalized_hamming_distance"]),
            result_name or "baseline_results.csv")


def unique(rows: Iterable[dict[str, str]], key: str) -> str:
    values = {row.get(key, "").strip() for row in rows if row.get(key, "").strip()}
    if not values:
        return ""
    if len(values) > 1:
        raise ValueError(f"Multiple values for {key}: {sorted(values)}")
    return next(iter(values))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def upsert(path: Path, new_row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.is_file() and path.stat().st_size:
        with path.open("r", newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    target = tuple(str(new_row[key]) for key in ("experiment_id", "k", "method", "solver_type"))
    output, replaced = [], False
    for row in existing:
        key = tuple(row.get(name, "") for name in ("experiment_id", "k", "method", "solver_type"))
        if key == target:
            if not replaced:
                output.append(new_row); replaced = True
            continue
        output.append(row)
    if not replaced:
        output.append(new_row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader(); writer.writerows(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyse GMC against balanced random baselines")
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--method", choices=("balanced", "unbalanced"), required=True)
    parser.add_argument("--method-results", type=Path, required=True)
    parser.add_argument("--instance-arrays", type=Path, required=True)
    parser.add_argument("--matrix-key")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--details-output", type=Path)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--divide-by-n", action="store_true")
    parser.add_argument("--epsilon", type=float, default=1e-12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.k <= 0 or args.epsilon <= 0:
        raise ValueError("k and epsilon must be positive")
    root = args.project_root.expanduser().resolve()
    baseline_csv = resolve(args.baseline_csv, root)
    method_results = resolve(args.method_results, root)
    arrays = resolve(args.instance_arrays, root)
    summary_output = resolve(args.summary_output, root)
    details_output = (resolve(args.details_output, root) if args.details_output else
                      baseline_csv.with_name(f"quality_details_k{args.k}_{args.method}.csv"))

    norm, n, matrix_key = matrix_information(arrays, args.matrix_key)
    selected = select_rows(read_csv(baseline_csv), args.experiment_id, args.k)
    if not selected:
        raise ValueError(f"No successful baseline for {args.experiment_id}, k={args.k}")
    csv_n = unique(selected, "n")
    if csv_n and int(csv_n) != n:
        raise ValueError(f"CSV n={csv_n} differs from matrix n={n}")

    method_payload = load_json(method_results)
    method_solver_type = str(method_payload.get("solver_backend", "dwave"))
    baseline_solver_types = {
        str(row.get("solver_type", "dwave")).strip() or "dwave"
        for row in selected
    }
    if baseline_solver_types != {method_solver_type}:
        raise ValueError(
            "Solver mismatch between method and baseline: "
            f"method={method_solver_type!r}, baseline={sorted(baseline_solver_types)!r}"
        )
    details, random_qualities = [], []
    for row in selected:
        try:
            gap, hamming, source = random_metrics(row, root)
            normalized_gap, q = quality(gap, hamming, norm, n, args.divide_by_n)
        except Exception as error:
            print(f"Warning: skipped run {row.get('run_id', '?')}: {error}", file=sys.stderr)
            continue
        random_qualities.append(q)
        details.append({
            "experiment_id": args.experiment_id, "n": n,
            "instance_seed": unique(selected, "instance_seed"),
            "topology": unique(selected, "topology"), "k": args.k,
            "average_cluster_size": n / args.k, "method": args.method,
            "solver_type": method_solver_type, "run_type": "random", "run_id": row.get("run_id", ""),
            "source_file": source, "energy_gap": gap,
            "normalized_hamming_distance": hamming, "frobenius_norm": norm,
            "normalized_energy_gap": normalized_gap, "quality": q,
        })
    if not random_qualities:
        raise ValueError("No valid random baseline")

    method_gap, method_hamming = extract_metrics(method_payload)
    method_normalized_gap, method_quality = quality(
        method_gap, method_hamming, norm, n, args.divide_by_n)
    details.append({
        "experiment_id": args.experiment_id, "n": n,
        "instance_seed": unique(selected, "instance_seed"),
        "topology": unique(selected, "topology"), "k": args.k,
        "average_cluster_size": n / args.k, "method": args.method,
        "solver_type": method_solver_type, "run_type": "method", "run_id": "", "source_file": str(method_results),
        "energy_gap": method_gap, "normalized_hamming_distance": method_hamming,
        "frobenius_norm": norm, "normalized_energy_gap": method_normalized_gap,
        "quality": method_quality,
    })

    random_array = np.asarray(random_qualities, dtype=float)
    median = float(np.median(random_array))
    ratio = (method_quality + args.epsilon) / (median + args.epsilon)
    improvement = math.nan if median <= np.finfo(float).eps else 100 * (median - method_quality) / median
    summary = {
        "experiment_id": args.experiment_id, "n": n,
        "instance_seed": unique(selected, "instance_seed"),
        "topology": unique(selected, "topology"), "k": args.k,
        "average_cluster_size": n / args.k, "method": args.method,
        "solver_type": method_solver_type, "method_quality": method_quality, "method_energy_gap": method_gap,
        "method_normalized_energy_gap": method_normalized_gap,
        "method_normalized_hamming_distance": method_hamming,
        "method_exact_solution": int(method_gap == 0 and method_hamming == 0),
        "random_quality_mean": float(np.mean(random_array)),
        "random_quality_median": median,
        "random_quality_std": float(np.std(random_array, ddof=1)) if random_array.size > 1 else 0.0,
        "random_quality_q25": float(np.quantile(random_array, 0.25)),
        "random_quality_q75": float(np.quantile(random_array, 0.75)),
        "random_quality_min": float(np.min(random_array)),
        "random_quality_max": float(np.max(random_array)),
        "quality_difference": median - method_quality,
        "quality_ratio": ratio, "quality_log_ratio": float(np.log10(ratio)),
        "improvement_index": improvement,
        "percentile": 100 * float(np.mean(random_array >= method_quality)),
        "empirical_p_value": (1 + int(np.count_nonzero(random_array <= method_quality))) / (random_array.size + 1),
        "n_random_runs": int(random_array.size), "frobenius_norm": norm,
        "gap_normalization": "energy_gap/(n*frobenius_norm)" if args.divide_by_n else "energy_gap/frobenius_norm",
    }
    write_csv(details_output, details, DETAIL_FIELDS)
    upsert(summary_output, summary)
    print(f"Analysed {args.experiment_id}, k={args.k}, method={args.method}")
    print(f"Q key={matrix_key}; method quality={method_quality:.12g}; random median={median:.12g}")
    print(f"Summary: {summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
