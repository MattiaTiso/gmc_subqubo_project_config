#!/usr/bin/env python3
"""Calcola quality, indice di miglioramento e percentile delle baseline.

Quality = (energy_gap / ||Q||_F) * normalized_hamming_distance.
Il riepilogo cumulativo usa la chiave (experiment_id, k, method).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HAMMING_KEYS = (
    "normalized_hamming_distance_from_planted",
    "normalized_hamming_distanze_from_planted",
    "normalized_hamming_distance",
)

DETAIL_FIELDS = [
    "experiment_id", "k", "method", "run_type", "run_id", "source_file",
    "energy_gap", "normalized_hamming_distance", "frobenius_norm",
    "normalized_energy_gap", "quality",
]

SUMMARY_FIELDS = [
    "experiment_id", "n", "k", "method", "topology", "instance_seed",
    "method_quality", "method_energy_gap",
    "method_normalized_hamming_distance", "random_quality_mean",
    "random_quality_median", "random_quality_std", "random_quality_min",
    "random_quality_max", "improvement_index", "percentile",
    "n_random_runs", "frobenius_norm", "gap_normalization",
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File JSON non trovato: {path}")
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise TypeError(f"Il JSON deve contenere un oggetto: {path}")
    return data


def extract_metrics(results: dict[str, Any]) -> tuple[float, float]:
    metrics = results.get("global_metrics", results)
    if "energy_gap" not in metrics:
        raise KeyError("Chiave 'energy_gap' non trovata")
    hamming = next((metrics[key] for key in HAMMING_KEYS if key in metrics), None)
    if hamming is None:
        raise KeyError("Distanza di Hamming normalizzata non trovata")
    gap = float(metrics["energy_gap"])
    hamming = float(hamming)
    if not math.isfinite(gap) or not math.isfinite(hamming):
        raise ValueError("Metriche non finite")
    if gap < -1e-9:
        raise ValueError(f"energy_gap negativo: {gap}")
    if abs(gap) <= 1e-9:
        gap = 0.0
    if not 0.0 <= hamming <= 1.0:
        raise ValueError(f"Distanza Hamming fuori da [0, 1]: {hamming}")
    return gap, hamming


def find_matrix(npz: np.lib.npyio.NpzFile, requested_key: str | None) -> tuple[str, np.ndarray]:
    if requested_key:
        if requested_key not in npz.files:
            raise KeyError(f"Chiave {requested_key!r} assente; disponibili: {npz.files}")
        return requested_key, np.asarray(npz[requested_key], dtype=float)
    for key in ("Q", "qubo", "matrix", "posiform"):
        if key in npz.files:
            matrix = np.asarray(npz[key])
            if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
                return key, matrix.astype(float)
    candidates = [
        (key, np.asarray(npz[key], dtype=float)) for key in npz.files
        if np.asarray(npz[key]).ndim == 2
        and np.asarray(npz[key]).shape[0] == np.asarray(npz[key]).shape[1]
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError("Nessuna matrice quadrata nel file NPZ")
    raise ValueError(f"Piu matrici quadrate; usare --matrix-key: {[x[0] for x in candidates]}")


def frobenius_norm_from_npz(path: Path, matrix_key: str | None) -> tuple[float, int, str]:
    if not path.is_file():
        raise FileNotFoundError(f"File NPZ non trovato: {path}")
    with np.load(path, allow_pickle=False) as npz:
        key, matrix = find_matrix(npz, matrix_key)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Q contiene NaN o infinito")
    norm = float(np.linalg.norm(matrix, ord="fro"))
    if norm <= 0:
        raise ValueError("La norma di Frobenius deve essere positiva")
    return norm, int(matrix.shape[0]), key


def calculate_quality(gap: float, hamming: float, norm: float, n: int,
                      divide_by_n: bool) -> tuple[float, float]:
    normalized_gap = gap / (norm * n if divide_by_n else norm)
    return normalized_gap, normalized_gap * hamming


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV non trovato: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"CSV vuoto: {path}")
    return rows


def select_baseline_rows(rows: Iterable[dict[str, str]], experiment_id: str,
                         k: int) -> list[dict[str, str]]:
    selected = []
    for line_number, row in enumerate(rows, start=2):
        if row.get("status", "success").strip() != "success":
            continue
        if row.get("experiment_id", "").strip() != experiment_id:
            continue
        try:
            row_k = int(row["k"])
        except (KeyError, TypeError, ValueError):
            print(f"Warning: riga {line_number}, k non valido", file=sys.stderr)
            continue
        if row_k == k:
            selected.append(row)
    return selected


def resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def read_random_metrics(row: dict[str, str], root: Path) -> tuple[float, float, str]:
    result_name = row.get("dwave_results_file", "").strip()
    if result_name:
        result_path = resolve_path(result_name, root)
        if result_path.is_file():
            gap, hamming = extract_metrics(load_json(result_path))
            return gap, hamming, str(result_path)
    try:
        return (float(row["energy_gap"]),
                float(row["normalized_hamming_distance"]),
                result_name or "baseline_results.csv")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Metriche baseline non leggibili") from error


def unique_nonempty(rows: Iterable[dict[str, str]], key: str) -> str:
    values = {row.get(key, "").strip() for row in rows if row.get(key, "").strip()}
    if not values:
        return ""
    if len(values) > 1:
        raise ValueError(f"Valori multipli per {key!r}: {sorted(values)}")
    return next(iter(values))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def upsert_summary_csv(path: Path, new_row: dict[str, Any],
                       fields: list[str]) -> None:
    """Aggiorna la riga identificata da (experiment_id, k, method)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if path.is_file() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))

    target = (str(new_row["experiment_id"]), str(new_row["k"]),
              str(new_row["method"]))
    output: list[dict[str, Any]] = []
    replaced = False
    for row in existing:
        key = (row.get("experiment_id", ""), row.get("k", ""),
               row.get("method", ""))
        if key == target:
            if not replaced:
                output.append(new_row)
                replaced = True
            continue
        output.append(row)
    if not replaced:
        output.append(new_row)

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analizza quality e baseline random")
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--method", required=True,
                        choices=("balanced", "unbalanced"))
    parser.add_argument("--method-results", type=Path, required=True)
    parser.add_argument("--instance-arrays", type=Path, required=True)
    parser.add_argument("--matrix-key", default=None)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--details-output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--divide-by-n", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.k <= 0:
        raise ValueError("k deve essere positivo")
    root = args.project_root.expanduser().resolve()
    baseline_csv = resolve_path(args.baseline_csv, root)
    method_results = resolve_path(args.method_results, root)
    instance_arrays = resolve_path(args.instance_arrays, root)
    details_output = (resolve_path(args.details_output, root) if args.details_output
                      else baseline_csv.with_name("quality_details.csv"))
    summary_output = (resolve_path(args.summary_output, root) if args.summary_output
                      else baseline_csv.with_name("quality_summary.csv"))

    norm, matrix_n, matrix_key = frobenius_norm_from_npz(instance_arrays,
                                                          args.matrix_key)
    all_rows = read_csv(baseline_csv)
    selected = select_baseline_rows(all_rows, args.experiment_id, args.k)
    if not selected:
        available = sorted({
            (r.get("experiment_id", ""), r.get("k", "")) for r in all_rows
            if r.get("status", "success").strip() == "success"
        })
        raise ValueError(f"Nessuna baseline per experiment_id={args.experiment_id!r}, "
                         f"k={args.k}. Disponibili: {available}")

    csv_n = unique_nonempty(selected, "n")
    if csv_n and int(csv_n) != matrix_n:
        raise ValueError(f"n nel CSV ({csv_n}) diverso da Q ({matrix_n})")

    details: list[dict[str, Any]] = []
    random_qualities = []
    for row in selected:
        try:
            gap, hamming, source = read_random_metrics(row, root)
            normalized_gap, quality = calculate_quality(
                gap, hamming, norm, matrix_n, args.divide_by_n)
        except Exception as error:
            print(f"Warning: run {row.get('run_id', '?')} ignorata: {error}",
                  file=sys.stderr)
            continue
        random_qualities.append(quality)
        details.append({
            "experiment_id": args.experiment_id, "k": args.k,
            "method": args.method, "run_type": "random",
            "run_id": row.get("run_id", ""), "source_file": source,
            "energy_gap": gap, "normalized_hamming_distance": hamming,
            "frobenius_norm": norm, "normalized_energy_gap": normalized_gap,
            "quality": quality,
        })
    if not random_qualities:
        raise ValueError("Nessuna baseline valida")

    method_gap, method_hamming = extract_metrics(load_json(method_results))
    method_normalized_gap, method_quality = calculate_quality(
        method_gap, method_hamming, norm, matrix_n, args.divide_by_n)
    details.append({
        "experiment_id": args.experiment_id, "k": args.k,
        "method": args.method, "run_type": "method", "run_id": "",
        "source_file": str(method_results), "energy_gap": method_gap,
        "normalized_hamming_distance": method_hamming,
        "frobenius_norm": norm, "normalized_energy_gap": method_normalized_gap,
        "quality": method_quality,
    })

    random_array = np.asarray(random_qualities, dtype=float)
    baseline_median = float(np.median(random_array))
    improvement = (math.nan if baseline_median <= np.finfo(float).eps else
                   100.0 * (baseline_median - method_quality) / baseline_median)
    percentile = 100.0 * float(np.mean(random_array >= method_quality))

    summary = {
        "experiment_id": args.experiment_id, "n": matrix_n, "k": args.k,
        "method": args.method, "topology": unique_nonempty(selected, "topology"),
        "instance_seed": unique_nonempty(selected, "instance_seed"),
        "method_quality": method_quality,
        "method_energy_gap": method_gap,
        "method_normalized_hamming_distance": method_hamming,
        "random_quality_mean": float(np.mean(random_array)),
        "random_quality_median": baseline_median,
        "random_quality_std": (float(np.std(random_array, ddof=1))
                               if random_array.size > 1 else 0.0),
        "random_quality_min": float(np.min(random_array)),
        "random_quality_max": float(np.max(random_array)),
        "improvement_index": improvement, "percentile": percentile,
        "n_random_runs": int(random_array.size), "frobenius_norm": norm,
        "gap_normalization": ("energy_gap/(n*frobenius_norm)"
                              if args.divide_by_n else
                              "energy_gap/frobenius_norm"),
    }

    write_csv(details_output, details, DETAIL_FIELDS)
    upsert_summary_csv(summary_output, summary, SUMMARY_FIELDS)

    print(f"Esperimento: {args.experiment_id}, k={args.k}, method={args.method}")
    print(f"Matrice Q: key={matrix_key}, n={matrix_n}")
    print(f"Energy gap metodo: {method_gap:.12g}")
    print(f"Hamming normalizzata metodo: {method_hamming:.12g}")
    print(f"Quality metodo: {method_quality:.12g}")
    print(f"Quality baseline mediana: {baseline_median:.12g}")
    print("Indice di miglioramento: non definito" if math.isnan(improvement)
          else f"Indice di miglioramento: {improvement:.6f}%")
    print(f"Percentile: {percentile:.6f}")
    print(f"Riepilogo cumulativo: {summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
