#!/usr/bin/env python3
"""Aggregate end-to-end timing for GMC and balanced random decompositions.

The end-to-end time is defined as

    T_e2e = T_gmc + T_balancing + T_build + T_qpu

where ``T_gmc`` is zero for the random baseline, ``T_balancing`` and
``T_build`` come from ``decomposition.json`` and ``T_qpu`` is the sum of the
physical ``qpu_access_time`` values reported per SubQUBO.

Instance generation, solver selection, network latency, recombination and
evaluation are deliberately excluded: they are identical for both methods and
would only add platform noise.

The two methods are sampled differently:

* GMC uses one clustering and repeats the solve ``n_runs`` times, so the
  variance of ``T_e2e`` comes from ``T_qpu`` only.
* The random baseline uses ``n_runs`` independent clusterings and solves each
  one once, so the variance also includes the clustering.

The ``run_semantics`` column records which of the two applies.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

OUTPUT_FIELDS = [
    "experiment_id", "n", "k", "method", "solver_type", "solver_name",
    "topology", "run_semantics",
    "n_runs", "t_gmc_seconds", "t_balancing_median", "t_build_median",
    "t_qpu_median", "t_qpu_q25", "t_qpu_q75",
    "t_e2e_median", "t_e2e_q25", "t_e2e_q75",
    "gmc_fraction", "qpu_fraction",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return data


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def qpu_seconds(results: dict[str, Any]) -> float | None:
    """Return the physical QPU time of one solve, in seconds."""
    aggregated = finite(results.get("total_qpu_access_seconds"))
    if aggregated is not None:
        return aggregated
    clusters = results.get("cluster_results")
    if not isinstance(clusters, list) or not clusters:
        return None
    total = 0.0
    for cluster in clusters:
        timing = cluster.get("timing") or {}
        value = finite(timing.get("qpu_access_time"))
        if value is None:
            return None
        total += value
    return total / 1e6


def decomposition_timing(path: Path) -> tuple[float, float]:
    """Return ``(balancing_seconds, build_seconds)`` from a decomposition."""
    if not path.is_file():
        return math.nan, math.nan
    timing = load_json(path).get("timing") or {}
    balancing = finite(timing.get("balancing_seconds"))
    build = finite(timing.get("build_seconds"))
    return (
        math.nan if balancing is None else balancing,
        math.nan if build is None else build,
    )


def gmc_seconds(clusters_path: Path) -> float:
    """Return the GMC clustering time, or zero when the file is absent."""
    if not clusters_path.is_file():
        return 0.0
    data = load_json(clusters_path)
    features = finite(data.get("feature_generation_seconds"))
    fit = finite(data.get("gmc_fit_wall_seconds"))
    if features is None or fit is None:
        return math.nan
    return features + fit


def summarize(values: Iterable[float]) -> tuple[float, float, float]:
    array = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if array.size == 0:
        return math.nan, math.nan, math.nan
    return (
        float(np.median(array)),
        float(np.quantile(array, 0.25)),
        float(np.quantile(array, 0.75)),
    )


def gmc_rows(root: Path, experiment_id: str, n: int, k: int,
             solver_type: str) -> list[dict[str, Any]]:
    experiment = root / "experiments" / experiment_id
    clusters_path = experiment / "gmc" / f"k{k}" / "clusters.json"
    decomposition_path = experiment / "subqubo" / f"k{k}" / "decomposition.json"
    if not clusters_path.is_file() or not decomposition_path.is_file():
        return []

    t_gmc = gmc_seconds(clusters_path)
    t_balancing, t_build = decomposition_timing(decomposition_path)

    if solver_type == "dwave":
        solve_root = experiment / "dwave" / f"k{k}"
        result_name = "dwave_results.json"
    else:
        solve_root = root / "screening_tests" / experiment_id / solver_type / "gmc" / f"k{k}"
        result_name = "solver_results.json"

    candidates = sorted(solve_root.glob(f"run*/{result_name}"))
    if not candidates and (solve_root / result_name).is_file():
        candidates = [solve_root / result_name]

    qpu_values = []
    solver_name = None
    topology = None
    for path in candidates:
        payload = load_json(path)
        value = qpu_seconds(payload)
        if value is not None:
            qpu_values.append(value)
        if solver_name is None:
            solver_name = (
                payload.get("execution_solver_name")
                or payload.get("solver_name")
            )
        if topology is None:
            topology = payload.get("topology_type")
    if not qpu_values:
        return []

    qpu_median, qpu_q25, qpu_q75 = summarize(qpu_values)
    e2e_values = [t_gmc + t_balancing + t_build + value for value in qpu_values]
    e2e_median, e2e_q25, e2e_q75 = summarize(e2e_values)

    return [{
        "experiment_id": experiment_id, "n": n, "k": k, "method": "gmc",
        "solver_type": solver_type, "solver_name": solver_name,
        "topology": topology, "run_semantics": "solve_repetition",
        "n_runs": len(qpu_values),
        "t_gmc_seconds": t_gmc,
        "t_balancing_median": t_balancing,
        "t_build_median": t_build,
        "t_qpu_median": qpu_median, "t_qpu_q25": qpu_q25, "t_qpu_q75": qpu_q75,
        "t_e2e_median": e2e_median, "t_e2e_q25": e2e_q25, "t_e2e_q75": e2e_q75,
        "gmc_fraction": (t_gmc / e2e_median) if e2e_median > 0 else math.nan,
        "qpu_fraction": (qpu_median / e2e_median) if e2e_median > 0 else math.nan,
    }]


def random_rows(root: Path, experiment_id: str, n: int, k: int,
                solver_type: str) -> list[dict[str, Any]]:
    baseline = root / "baseline_tests" / experiment_id
    if not baseline.is_dir():
        return []

    decomposition_paths = sorted(
        (baseline / "subqubo" / f"k{k}").glob("decomposition_run_*.json")
    )
    if not decomposition_paths:
        return []

    if solver_type == "dwave":
        solve_dir = baseline / "dwave" / f"k{k}"
        result_name = "dwave_results_run_{run}.json"
    else:
        solve_dir = baseline / solver_type / f"k{k}"
        result_name = "dwave_results_run_{run}.json"

    e2e_values, qpu_values, balancing_values, build_values = [], [], [], []
    solver_name = None
    topology = None
    for decomposition_path in decomposition_paths:
        run_id = decomposition_path.stem.rsplit("_", 1)[-1]
        result_path = solve_dir / result_name.format(run=run_id)
        if not result_path.is_file():
            continue
        payload = load_json(result_path)
        value = qpu_seconds(payload)
        if value is None:
            continue
        if solver_name is None:
            solver_name = (
                payload.get("execution_solver_name")
                or payload.get("solver_name")
            )
        if topology is None:
            topology = payload.get("topology_type")
        balancing, build = decomposition_timing(decomposition_path)
        qpu_values.append(value)
        balancing_values.append(balancing)
        build_values.append(build)
        e2e_values.append(balancing + build + value)

    if not qpu_values:
        return []

    qpu_median, qpu_q25, qpu_q75 = summarize(qpu_values)
    e2e_median, e2e_q25, e2e_q75 = summarize(e2e_values)
    balancing_median, _, _ = summarize(balancing_values)
    build_median, _, _ = summarize(build_values)

    return [{
        "experiment_id": experiment_id, "n": n, "k": k, "method": "random",
        "solver_type": solver_type, "solver_name": solver_name,
        "topology": topology, "run_semantics": "clustering_repetition",
        "n_runs": len(qpu_values),
        "t_gmc_seconds": 0.0,
        "t_balancing_median": balancing_median,
        "t_build_median": build_median,
        "t_qpu_median": qpu_median, "t_qpu_q25": qpu_q25, "t_qpu_q75": qpu_q75,
        "t_e2e_median": e2e_median, "t_e2e_q25": e2e_q25, "t_e2e_q75": e2e_q75,
        "gmc_fraction": 0.0,
        "qpu_fraction": (qpu_median / e2e_median) if e2e_median > 0 else math.nan,
    }]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate end-to-end timing for GMC and random decompositions"
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--solver-type", action="append",
                        choices=("dwave", "neal", "exact"))
    parser.add_argument("--n", action="append", type=int)
    parser.add_argument("--k", action="append", type=int)
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Restrict to these instance seeds (parsed from the experiment id).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.project_root.expanduser().resolve()
    solver_types = args.solver_type or ["dwave", "neal", "exact"]

    rows: list[dict[str, Any]] = []
    for experiment_dir in sorted((root / "experiments").glob("posiform_n*")):
        if not experiment_dir.is_dir():
            continue
        instance_path = experiment_dir / "qubo" / "instance.json"
        if not instance_path.is_file():
            continue
        instance = load_json(instance_path)
        experiment_id = str(instance.get("experiment_id", experiment_dir.name))
        n = int(instance["n"])
        if args.n and n not in args.n:
            continue
        if args.seed:
            seed = instance.get("instance_seed")
            if seed is None:
                continue
            if int(seed) not in args.seed:
                continue

        k_values = sorted(
            int(path.name[1:])
            for path in (experiment_dir / "gmc").glob("k*")
            if path.is_dir() and path.name[1:].isdigit()
        )
        for k in k_values:
            if args.k and k not in args.k:
                continue
            for solver_type in solver_types:
                rows.extend(gmc_rows(root, experiment_id, n, k, solver_type))
                rows.extend(random_rows(root, experiment_id, n, k, solver_type))

    if not rows:
        raise SystemExit("No timing data found for the requested selection")

    output = args.output_csv.expanduser()
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} timing rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
