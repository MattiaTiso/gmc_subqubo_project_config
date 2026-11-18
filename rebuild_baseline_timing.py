#!/usr/bin/env python3
"""Rebuild baseline decompositions to add the timing block.

The balanced random baseline stores one ``clusters_run_<id>.json`` per
clustering. This script re-runs only the SubQUBO construction for each of them
and rewrites ``decomposition_run_<id>.json`` with the ``timing`` block, leaving
the QPU results untouched.

The construction is deterministic: the clusters, the SubQUBO matrices and the
checksums are identical to the archived ones, so the existing
``dwave_results_run_<id>.json`` files remain valid.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.io_utils import (
    balanced_clusters,
    load_json,
    load_npz,
    matrix_sha256,
    save_json,
    save_npz,
    validate_clusters,
    vector_sha256,
)
from src.subqubo import build_all_subqubos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild baseline decompositions with timing information"
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--experiment-id", action="append", required=True)
    parser.add_argument("--k", action="append", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def rebuild(root: Path, experiment_id: str, k: int, dry_run: bool) -> int:
    experiment = root / "experiments" / experiment_id
    baseline = root / "baseline_tests" / experiment_id

    instance = load_json(experiment / "qubo" / "instance.json")
    arrays = load_npz(experiment / "qubo" / "instance_arrays.npz")
    Q = np.asarray(arrays["Q"], dtype=np.float64)
    x0 = np.asarray(arrays["initial_solution"], dtype=np.int8)

    if matrix_sha256(Q) != instance["matrix_sha256"]:
        raise RuntimeError(f"{experiment_id}: global QUBO checksum mismatch")
    if vector_sha256(x0) != instance["initial_solution_sha256"]:
        raise RuntimeError(f"{experiment_id}: initial-solution checksum mismatch")

    cluster_paths = sorted(
        (baseline / "gmc" / f"k{k}").glob("clusters_run_*.json"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if not cluster_paths:
        print(f"[SKIP] {experiment_id} k={k}: no clusters_run_*.json")
        return 0

    rebuilt = 0
    for cluster_path in cluster_paths:
        run_id = cluster_path.stem.rsplit("_", 1)[-1]
        cluster_data = load_json(cluster_path)
        if cluster_data["matrix_sha256"] != instance["matrix_sha256"]:
            raise RuntimeError(f"{cluster_path}: belongs to another QUBO")

        clusters = validate_clusters(cluster_data["clusters"], len(Q))

        balancing_started = time.perf_counter()
        bal_clusters = balanced_clusters(clusters, len(Q))
        balancing_seconds = time.perf_counter() - balancing_started

        build_started = time.perf_counter()
        subs = build_all_subqubos(Q, bal_clusters, x0, instance["offset"])
        build_seconds = time.perf_counter() - build_started

        payload = {"initial_solution": x0}
        metadata = []
        for sub in subs:
            cluster_id = sub["cluster_id"]
            matrix_key = f"Q_{cluster_id}"
            variables_key = f"variables_{cluster_id}"
            payload[matrix_key] = sub["matrix"]
            payload[variables_key] = sub["global_variables"]
            metadata.append({
                "cluster_id": cluster_id,
                "size": len(sub["global_variables"]),
                "offset": sub["offset"],
                "matrix_key": matrix_key,
                "variables_key": variables_key,
            })

        decomposition = {
            "experiment_id": experiment_id,
            "matrix_sha256": instance["matrix_sha256"],
            "initial_solution_sha256": instance["initial_solution_sha256"],
            "k": len(bal_clusters),
            "clusters": bal_clusters,
            "subqubos": metadata,
            "timing": {
                "balancing_seconds": balancing_seconds,
                "build_seconds": build_seconds,
                "input_cluster_sizes": [len(cluster) for cluster in clusters],
                "balanced_cluster_sizes": [len(cluster) for cluster in bal_clusters],
            },
            "gmc_metadata": cluster_data.get("gmc_metadata"),
        }

        decomposition_path = baseline / "subqubo" / f"k{k}" / f"decomposition_run_{run_id}.json"
        subqubos_path = baseline / "subqubo" / f"k{k}" / f"subqubos_run_{run_id}.npz"

        if dry_run:
            print(f"[DRY] {decomposition_path} "
                  f"(balancing={balancing_seconds:.6f}s, build={build_seconds:.6f}s)")
        else:
            save_npz(subqubos_path, **payload)
            save_json(decomposition_path, decomposition)
            print(f"[OK] {decomposition_path} "
                  f"(balancing={balancing_seconds:.6f}s, build={build_seconds:.6f}s)")
        rebuilt += 1

    return rebuilt


def main() -> int:
    args = parse_args()
    root = args.project_root.expanduser().resolve()
    total = 0
    for experiment_id in args.experiment_id:
        for k in args.k:
            total += rebuild(root, experiment_id, k, args.dry_run)
    print(f"Rebuilt {total} baseline decompositions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
