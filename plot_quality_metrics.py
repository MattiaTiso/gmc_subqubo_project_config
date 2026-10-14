#!/usr/bin/env python3
"""Crea grafici delle metriche del clustering in funzione di k.

Il CSV deve contenere una riga per ogni combinazione:
    experiment_id, n, k, method

e le colonne:
    method_quality
    method_energy_gap
    method_normalized_hamming_distance
    improvement_index

Le curve sono raggruppate per (n, method):
- il colore identifica n;
- lo stile di linea identifica balanced/unbalanced.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


REQUIRED_ID_COLUMNS = (
    "experiment_id",
    "n",
    "k",
    "method",
)

METRICS = (
    (
        ["method_quality", "random_quality_median"],
        "Qualita in funzione di k",
        "Qualita",
        "quality_vs_k.png",
    ),
    (
        ["method_energy_gap"],
        "Energy gap in funzione di k",
        "Energy gap",
        "energy_gap_vs_k.png",
    ),
    (
        ["method_normalized_hamming_distance"],
        "Distanza di Hamming normalizzata in funzione di k",
        "Distanza di Hamming normalizzata",
        "hamming_distance_vs_k.png",
    ),
    (
        ["improvement_index"],
        "Indice di miglioramento in funzione di k",
        "Indice di miglioramento (%)",
        "improvement_index_vs_k.png",
    ),
)

LINESTYLES = {
    "balanced": "-",
    "unbalanced": "--",
}

MARKERS = {
    "balanced": "o",
    "unbalanced": "s",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Disegna quality, energy gap, distanza di Hamming normalizzata "
            "e indice di miglioramento rispetto a k."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="CSV cumulativo prodotto da analyze_baseline.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory dei grafici; default: directory del CSV/plots",
    )
    parser.add_argument(
        "--experiment-id",
        action="append",
        default=None,
        help=(
            "Filtra uno o piu experiment_id. L'opzione puo essere ripetuta. "
            "Se assente, usa tutte le righe."
        ),
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=("balanced", "unbalanced"),
        default=None,
        help="Filtra i metodi; puo essere ripetuto.",
    )
    parser.add_argument(
        "--format",
        choices=("png", "pdf", "svg"),
        default="png",
        help="Formato dei grafici (default: png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Risoluzione per file raster (default: 200)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Mostra i grafici oltre a salvarli",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV non trovato: {path}")

    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Header mancante nel CSV: {path}")

        required = set(REQUIRED_ID_COLUMNS)
        required.update(
            metric_name
            for metric_names, _, _, _ in METRICS
            for metric_name in metric_names
        )
        missing = sorted(required.difference(reader.fieldnames))
        if missing:
            raise ValueError(
                "Colonne mancanti nel CSV: "
                + ", ".join(missing)
                + ". Rieseguire analyze_baseline.py aggiornato."
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"Il CSV e vuoto: {path}")
    return rows


def finite_float(value: str, column: str, line_number: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Riga {line_number}: valore non numerico in {column!r}: {value!r}"
        ) from error
    if not math.isfinite(number):
        raise ValueError(
            f"Riga {line_number}: valore non finito in {column!r}: {value!r}"
        )
    return number


def prepare_rows(
    rows: list[dict[str, str]],
    experiment_ids: set[str] | None,
    methods: set[str] | None,
) -> list[dict[str, Any]]:
    prepared = []

    for line_number, row in enumerate(rows, start=2):
        experiment_id = row["experiment_id"].strip()
        method = row["method"].strip()

        if experiment_ids is not None and experiment_id not in experiment_ids:
            continue
        if methods is not None and method not in methods:
            continue
        if method not in LINESTYLES:
            raise ValueError(
                f"Riga {line_number}: method deve essere balanced o unbalanced, "
                f"trovato {method!r}"
            )

        prepared_row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "method": method,
            "n": int(finite_float(row["n"], "n", line_number)),
            "k": int(finite_float(row["k"], "k", line_number)),
        }

        for metric_names, _, _, _ in METRICS:
            for metric_name in metric_names:
                prepared_row[metric_name] = finite_float(
                    row[metric_name], metric_name, line_number
                )

        prepared.append(prepared_row)

    if not prepared:
        raise ValueError("Nessuna riga rimasta dopo l'applicazione dei filtri")

    # Impedisce di collegare nello stesso punto due esperimenti diversi con la
    # stessa combinazione (n, k, method), situazione che richiede aggregazione.
    seen: dict[tuple[int, int, str], str] = {}
    for row in prepared:
        key = (row["n"], row["k"], row["method"])
        previous = seen.get(key)
        if previous is not None and previous != row["experiment_id"]:
            raise ValueError(
                "Piu esperimenti hanno la stessa combinazione "
                f"n={key[0]}, k={key[1]}, method={key[2]!r}: "
                f"{previous!r}, {row['experiment_id']!r}. "
                "Usare --experiment-id per selezionare una serie coerente."
            )
        seen[key] = row["experiment_id"]

    return prepared


def make_color_map(n_values: list[int]) -> dict[int, Any]:
    color_map = plt.get_cmap("tab10")
    return {
        n: color_map(index % color_map.N)
        for index, n in enumerate(sorted(n_values))
    }


def plot_metric(
    rows: list[dict[str, Any]],
    metric_names: list[str],
    title: str,
    y_label: str,
    output_path: Path,
    dpi: int,
    show: bool,
    add_zero_line: bool = False,
) -> None:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["n"], row["method"])].append(row)

    colors = make_color_map(sorted({row["n"] for row in rows}))

    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    for metric_name in metric_names:
        for (n, method), group in sorted(grouped.items()):
            group.sort(key=lambda row: row["k"])
            x_values = [row["k"] for row in group]
            y_values = [row[metric_name] for row in group]
            if metric_name != metric_names[0]:
                linestyle = ":"
            else:
                linestyle = LINESTYLES[method]

            axis.plot(
                x_values,
                y_values,
                color=colors[n],
                linestyle=linestyle,
                marker=MARKERS[method],
                label=f"n={n}, {method} , {metric_name}",
            )

    if add_zero_line:
        axis.axhline(0.0, color="black", linewidth=0.8, linestyle=":")

    axis.set_title(title)
    axis.set_xscale("log", base=2)
    axis.set_xlabel("Numero di cluster k")
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(figure)


def main() -> int:
    args = parse_args()
    input_csv = args.input_csv.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_csv.parent / "plots"
    )

    if args.dpi <= 0:
        raise ValueError("dpi deve essere positivo")

    rows = prepare_rows(
        read_rows(input_csv),
        set(args.experiment_id) if args.experiment_id else None,
        set(args.method) if args.method else None,
    )

    for metric_names, title, y_label, default_name in METRICS:
        output_name = Path(default_name).with_suffix(f".{args.format}")
        plot_metric(
            rows=rows,
            metric_names=metric_names,
            title=title,
            y_label=y_label,
            output_path=output_dir / output_name,
            dpi=args.dpi,
            show=args.show,
            add_zero_line=("improvement_index" in metric_names),
        )
        print(f"Creato: {output_dir / output_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
