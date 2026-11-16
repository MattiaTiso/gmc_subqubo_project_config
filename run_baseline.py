#!/usr/bin/env python3
"""Esegue una baseline con clustering casuali bilanciati.

Per ogni run lo script:
1. genera k cluster casuali bilanciati;
2. salva clusters.json nel percorso indicato dalla configurazione;
3. esegue build_subqubo_local.py;
4. esegue solve_dwave.py;
5. legge le metriche da dwave_results.json;
6. archivia tutti gli output aggiungendo il run_id al nome;
7. aggiunge una riga al CSV riepilogativo.

Lo script usa il formato effettivo richiesto da build_subqubos_local.py e
renderizza internamente il template tramite render_config.py prima di avviare le run.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


LOGGER = logging.getLogger("run_baseline")

CSV_FIELDS = [
    "experiment_id",
    "n",
    "topology",
    "instance_seed",
    "baseline_seed",
    "solver_type",
    "num_reads",
    "num_sweeps",
    "sampler_seed",
    "exact_max_variables",
    "run_id",
    "cluster_seed",
    "k",
    "cluster_sizes",
    "energy_gap",
    "normalized_hamming_distance",
    "clusters_file",
    "decomposition_file",
    "subqubos_file",
    "dwave_results_file",
    "dwave_solutions_file",
    "elapsed_seconds",
    "status",
    "error",
]


@dataclass(frozen=True)
class ExperimentPaths:
    clusters: Path
    decomposition: Path
    subqubos: Path
    dwave_results: Path
    dwave_solutions: Path
    csv: Path


# ---------------------------------------------------------------------------
# Funzioni da adattare facilmente al progetto
# ---------------------------------------------------------------------------

def serialize_clusters(
    clusters: Sequence[Sequence[int]],
    instance: dict[str, Any],
) -> dict[str, Any]:
    """Crea il payload richiesto da build_subqubos_local.py."""
    return {
        "schema_version": 1,
        "matrix_sha256": instance["matrix_sha256"],
        "initial_solution_sha256": instance["initial_solution_sha256"],
        "clusters": [list(cluster) for cluster in clusters],
        "baseline_metadata": {
            "generator": "random_balanced_clusters",
        },
    }


def build_command(script: Path, config: Path) -> list[str]:
    """Costruisce il comando per gli script sottoprocesso.

    Forma corrente:
        python script.py --config config.json

    Se gli script accettano il config come argomento posizionale, usare:
        return [sys.executable, str(script), str(config)]
    """
    return [sys.executable, str(script), "--config", str(config)]


def extract_dwave_metrics(results: dict[str, Any]) -> dict[str, float]:
    """Estrae le metriche da global_metrics di dwave_results.json."""
    try:
        metrics = results["global_metrics"]
        energy_gap = float(metrics["energy_gap"])
        normalized_hamming_distance = float(
            metrics["normalized_hamming_distance_from_planted"]
        )
    except KeyError as error:
        raise KeyError(
            f"Chiave D-Wave mancante: {error}. Attese global_metrics.energy_gap "
            "e global_metrics.normalized_hamming_distance_from_planted"
        ) from error

    if not np.isfinite(energy_gap):
        raise ValueError("energy_gap non e finito")
    if not np.isfinite(normalized_hamming_distance):
        raise ValueError("normalized_hamming_distance non e finita")
    if energy_gap < -1e-9:
        LOGGER.warning("energy_gap negativo oltre la tolleranza: %s", energy_gap)
    if not 0.0 <= normalized_hamming_distance <= 1.0:
        raise ValueError("normalized_hamming_distance fuori da [0, 1]")

    return {
        "energy_gap": max(0.0, energy_gap) if abs(energy_gap) <= 1e-9 else energy_gap,
        "normalized_hamming_distance": normalized_hamming_distance,
    }


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def random_balanced_clusters(n: int, k: int, seed: int) -> list[list[int]]:
    """Partiziona casualmente range(n) in k cluster bilanciati.

    Le dimensioni dei cluster differiscono al massimo di una unita.
    Ogni variabile compare esattamente una volta.
    """
    if n <= 0:
        raise ValueError("n deve essere positivo")
    if not 1 <= k <= n:
        raise ValueError("k deve essere compreso tra 1 e n")

    rng = np.random.default_rng(seed)
    variables = rng.permutation(n)
    clusters = [part.astype(int).tolist() for part in np.array_split(variables, k)]

    flattened = [variable for cluster in clusters for variable in cluster]
    sizes = [len(cluster) for cluster in clusters]

    if sorted(flattened) != list(range(n)):
        raise RuntimeError("Il clustering non contiene esattamente le variabili 0..n-1")
    if max(sizes) - min(sizes) > 1:
        raise RuntimeError("Il clustering generato non e bilanciato")

    return clusters


def generate_run_seeds(seed: int, n_runs: int) -> list[int]:
    """Genera seed deterministici e distinti per le singole run."""
    if n_runs <= 0:
        raise ValueError("n_runs deve essere positivo")

    root = np.random.SeedSequence(seed)
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in root.spawn(n_runs)]


def save_clusters(
    clusters: Sequence[Sequence[int]],
    instance: dict[str, Any],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_clusters(clusters, instance)

    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


# ---------------------------------------------------------------------------
# Configurazione e percorsi
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File JSON non trovato: {path}")

    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)

    if not isinstance(data, dict):
        raise TypeError(f"Il JSON deve contenere un oggetto: {path}")
    return data


def reject_unrendered_config(config_path: Path) -> None:
    text = config_path.read_text(encoding="utf-8")
    if "__" in text:
        raise ValueError(
            "La configurazione sembra contenere placeholder non renderizzati. "
            "Eseguire prima render_config.py."
        )


def resolve_config_path(value: str, project_root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def make_paths(
    config: dict[str, Any],
    project_root: Path,
    csv_override: Path | None,
) -> ExperimentPaths:
    try:
        clustering = config["clustering"]
        subqubo = config["subqubo_output"]
        dwave = config["dwave_output"]
        experiment_id = str(config["experiment"]["id"])

        cluster_dir = resolve_config_path(clustering["directory"], project_root)
        subqubo_dir = resolve_config_path(subqubo["directory"], project_root)
        dwave_dir = resolve_config_path(dwave["directory"], project_root)

        clusters = cluster_dir / clustering["clusters_file"]
        decomposition = subqubo_dir / subqubo["metadata_file"]
        subqubos = subqubo_dir / subqubo["arrays_file"]
        dwave_results = dwave_dir / dwave["metadata_file"]
        dwave_solutions = dwave_dir / dwave["arrays_file"]
    except KeyError as error:
        raise KeyError(f"Campo obbligatorio assente nella configurazione: {error}") from error

    if csv_override is None:
        csv_path = project_root / "baseline_tests" / experiment_id / "baseline_results.csv"
    else:
        csv_path = csv_override if csv_override.is_absolute() else project_root / csv_override

    return ExperimentPaths(
        clusters=clusters,
        decomposition=decomposition,
        subqubos=subqubos,
        dwave_results=dwave_results,
        dwave_solutions=dwave_solutions,
        csv=csv_path,
    )


# ---------------------------------------------------------------------------
# Sottoprocessi e archiviazione
# ---------------------------------------------------------------------------

def run_python_script(
    script: Path,
    config: Path,
    cwd: Path,
    log_path: Path,
    timeout: float | None,
) -> None:
    if not script.is_file():
        raise FileNotFoundError(f"Script non trovato: {script}")

    command = build_command(script, config)
    LOGGER.info("Eseguo: %s", " ".join(command))

    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as error:
        output = error.stdout or ""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")
        raise RuntimeError(
            f"Sottoprocesso fallito con codice {error.returncode}: {' '.join(command)}. "
            f"Log: {log_path}"
        ) from error
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")
        raise RuntimeError(
            f"Timeout del sottoprocesso dopo {timeout} secondi. Log: {log_path}"
        ) from error

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(completed.stdout or "", encoding="utf-8")


def run_archive_path(path: Path, run_id: int) -> Path:
    """Aggiunge _run_ID prima dell'intera sequenza di suffissi."""
    suffixes = "".join(path.suffixes)
    base_name = path.name[: -len(suffixes)] if suffixes else path.name
    return path.with_name(f"{base_name}_run_{run_id}{suffixes}")


def archive_file(source: Path, run_id: int, overwrite: bool) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"Output atteso non trovato: {source}")

    destination = run_archive_path(source, run_id)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"Output archiviato gia esistente: {destination}")
        destination.unlink()

    source.replace(destination)
    return destination


def remove_stale_outputs(paths: Iterable[Path]) -> None:
    """Rimuove output temporanei residui, evitando di leggere dati di run vecchie."""
    for path in paths:
        if path.exists():
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


def read_dwave_metrics(path: Path) -> dict[str, float]:
    return extract_dwave_metrics(load_json(path))


# ---------------------------------------------------------------------------
# CSV e ripresa
# ---------------------------------------------------------------------------

def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def successful_run_ids(csv_path: Path) -> set[int]:
    if not csv_path.is_file():
        return set()

    completed: set[int] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("status") == "success":
                try:
                    completed.add(int(row["run_id"]))
                except (KeyError, TypeError, ValueError):
                    continue
    return completed


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Esecuzione
# ---------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Genera clustering casuali bilanciati, costruisce le sotto-QUBO, "
            "esegue il solver D-Wave e raccoglie i risultati."
        )
    )
    parser.add_argument("--template", type=Path, required=True, help="Template JSON della baseline")
    parser.add_argument("--experiment-id", required=True, help="Identificatore univoco dell'esperimento")
    parser.add_argument("--solver-type", choices=("dwave", "neal", "exact"), default="neal")
    parser.add_argument("--num-reads", type=int, default=100)
    parser.add_argument("--annealing-time", type=float, default=20.0)
    parser.add_argument("--num-sweeps", type=int, default=1000)
    parser.add_argument("--sampler-seed", type=int, default=42)
    parser.add_argument("--exact-max-variables", type=int, default=16)
    parser.add_argument("--render-script", type=Path, default=Path("configs/render_config.py"))
    parser.add_argument("--resolved-config", type=Path, default=None, help="Percorso della configurazione renderizzata")
    parser.add_argument("--n", type=int, required=True, help="Numero di variabili QUBO")
    parser.add_argument("--k", type=int, required=True, help="Numero di cluster")
    parser.add_argument("--topology", required=True, help="Topologia dell'istanza")
    parser.add_argument("--instance-seed", type=int, required=True, help="Seed dell'istanza QUBO")
    parser.add_argument("--baseline-seed", type=int, required=True, help="Seed radice dei clustering random")
    parser.add_argument("--n-runs", type=int, default=5, help="Numero di baseline (default: 5)")
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Root del progetto")
    parser.add_argument("--build-script", type=Path, default=Path("build_subqubos_local.py"))
    parser.add_argument("--dwave-script", type=Path, default=Path("solve_dwave.py"))
    parser.add_argument("--csv", type=Path, default=None, help="Percorso CSV alternativo")
    parser.add_argument("--timeout", type=float, default=None, help="Timeout in secondi per ogni sottoprocesso")
    parser.add_argument("--overwrite", action="store_true", help="Sovrascrive gli output run_N esistenti; non svuota il CSV")
    parser.add_argument("--rerun", action="store_true", help="Riesegue anche le run segnate success nel CSV")
    parser.add_argument("--stop-on-error", action="store_true", help="Interrompe alla prima run fallita")
    parser.add_argument("--verbose", action="store_true", help="Logging dettagliato")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    project_root = args.project_root.expanduser().resolve()
    template_path = args.template.expanduser()
    if not template_path.is_absolute():
        template_path = project_root / template_path
    template_path = template_path.resolve()

    render_script = args.render_script.expanduser()
    if not render_script.is_absolute():
        render_script = project_root / render_script
    render_script = render_script.resolve()

    if args.resolved_config is None:
        config_path = (
            project_root
            / "baseline_tests"
            / args.experiment_id
            / f"baseline_config_{args.solver_type}.resolved.json"
        )
    else:
        config_path = args.resolved_config.expanduser()
        if not config_path.is_absolute():
            config_path = project_root / config_path
    config_path = config_path.resolve()

    if args.num_reads <= 0 or args.num_sweeps <= 0:
        raise ValueError("num_reads and num_sweeps must be positive")
    if args.annealing_time <= 0 or args.exact_max_variables <= 0:
        raise ValueError("annealing_time and exact_max_variables must be positive")

    if not template_path.is_file():
        raise FileNotFoundError(f"Template non trovato: {template_path}")
    if not render_script.is_file():
        raise FileNotFoundError(f"render_config.py non trovato: {render_script}")

    render_command = [
        sys.executable,
        str(render_script),
        "--template",
        str(template_path),
        "--output",
        str(config_path),
        "--set",
        f"EXPERIMENT_ID={args.experiment_id}",
        "--set",
        f"K={args.k}",
        "--set",
        f"NUM_READS={args.num_reads}",
        "--set",
        f"ANNEALING_TIME={args.annealing_time}",
        "--set",
        f"SOLVER_TYPE={args.solver_type}",
        "--set",
        f"NUM_SWEEPS={args.num_sweeps}",
        "--set",
        f"SAMPLER_SEED={args.sampler_seed}",
        "--set",
        f"EXACT_MAX_VARIABLES={args.exact_max_variables}",
    ]
    LOGGER.info("Render configurazione: %s", " ".join(render_command))
    subprocess.run(render_command, cwd=project_root, check=True)

    build_script = args.build_script.expanduser()
    if not build_script.is_absolute():
        build_script = project_root / build_script
    build_script = build_script.resolve()

    dwave_script = args.dwave_script.expanduser()
    if not dwave_script.is_absolute():
        dwave_script = project_root / dwave_script
    dwave_script = dwave_script.resolve()

    reject_unrendered_config(config_path)
    config = load_json(config_path)
    experiment_id = str(config.get("experiment", {}).get("id", "unknown_experiment"))
    if experiment_id != args.experiment_id:
        raise ValueError(
            f"Experiment ID renderizzato {experiment_id!r} diverso da {args.experiment_id!r}"
        )
    csv_override = args.csv
    if csv_override is None:
        csv_override = (
            Path("baseline_tests") / args.experiment_id
            / f"baseline_results_{args.solver_type}.csv"
        )
    paths = make_paths(config, project_root, csv_override)

    instance_cfg = config["instance"]
    instance_dir = resolve_config_path(instance_cfg["directory"], project_root)
    instance_metadata_path = instance_dir / instance_cfg["metadata_file"]
    instance = load_json(instance_metadata_path)
    for required_key in ("matrix_sha256", "initial_solution_sha256"):
        if required_key not in instance:
            raise KeyError(f"Chiave {required_key!r} assente in {instance_metadata_path}")

    for directory in {
        paths.clusters.parent,
        paths.decomposition.parent,
        paths.subqubos.parent,
        paths.dwave_results.parent,
        paths.dwave_solutions.parent,
        paths.csv.parent,
    }:
        directory.mkdir(parents=True, exist_ok=True)

    if args.n_runs <= 0:
        raise ValueError("n_runs deve essere positivo")

    run_seeds = generate_run_seeds(args.baseline_seed, args.n_runs)
    completed = successful_run_ids(paths.csv)
    failures = 0

    LOGGER.info("Esperimento: %s", experiment_id)
    LOGGER.info("CSV: %s", paths.csv)

    for run_id, cluster_seed in enumerate(run_seeds):
        archived_result = run_archive_path(paths.dwave_results, run_id)

        if not args.rerun and run_id in completed and archived_result.is_file():
            LOGGER.info("Run %d gia completata: salto", run_id)
            continue

        started = time.monotonic()
        clusters = random_balanced_clusters(args.n, args.k, cluster_seed)
        cluster_sizes = [len(cluster) for cluster in clusters]

        row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "n": args.n,
            "topology": args.topology,
            "instance_seed": args.instance_seed,
            "baseline_seed": args.baseline_seed,
            "solver_type": args.solver_type,
            "num_reads": args.num_reads,
            "num_sweeps": args.num_sweeps,
            "sampler_seed": args.sampler_seed,
            "exact_max_variables": args.exact_max_variables,
            "run_id": run_id,
            "cluster_seed": cluster_seed,
            "k": args.k,
            "cluster_sizes": json.dumps(cluster_sizes, separators=(",", ":")),
            "energy_gap": "",
            "normalized_hamming_distance": "",
            "clusters_file": "",
            "decomposition_file": "",
            "subqubos_file": "",
            "dwave_results_file": "",
            "dwave_solutions_file": "",
            "elapsed_seconds": "",
            "status": "failed",
            "error": "",
        }

        LOGGER.info(
            "Run %d/%d | cluster_seed=%d | sizes=%s",
            run_id + 1,
            args.n_runs,
            cluster_seed,
            cluster_sizes,
        )

        try:
            # Evita che file temporanei lasciati da una run fallita siano scambiati
            # per output appena prodotti. clusters.json viene riscritto subito dopo.
            remove_stale_outputs(
                [
                    paths.clusters,
                    paths.decomposition,
                    paths.subqubos,
                    paths.dwave_results,
                    paths.dwave_solutions,
                ]
            )
            save_clusters(clusters, instance, paths.clusters)

            logs_dir = paths.csv.parent / "logs"
            run_python_script(
                build_script,
                config_path,
                project_root,
                logs_dir / f"build_subqubo_run_{run_id}.log",
                args.timeout,
            )

            # Gli output del builder restano con i nomi configurati finche il
            # solver non termina, perche solve_dwave.py potrebbe doverli leggere.
            run_python_script(
                dwave_script,
                config_path,
                project_root,
                logs_dir / f"solve_dwave_run_{run_id}.log",
                args.timeout,
            )

            metrics = read_dwave_metrics(paths.dwave_results)

            archived_clusters = archive_file(paths.clusters, run_id, args.overwrite)
            archived_decomposition = archive_file(paths.decomposition, run_id, args.overwrite)
            archived_subqubos = archive_file(paths.subqubos, run_id, args.overwrite)
            archived_results = archive_file(paths.dwave_results, run_id, args.overwrite)
            archived_solutions = archive_file(paths.dwave_solutions, run_id, args.overwrite)

            row.update(
                {
                    "energy_gap": metrics["energy_gap"],
                    "normalized_hamming_distance": metrics[
                        "normalized_hamming_distance"
                    ],
                    "clusters_file": relative_or_absolute(archived_clusters, project_root),
                    "decomposition_file": relative_or_absolute(
                        archived_decomposition, project_root
                    ),
                    "subqubos_file": relative_or_absolute(archived_subqubos, project_root),
                    "dwave_results_file": relative_or_absolute(
                        archived_results, project_root
                    ),
                    "dwave_solutions_file": relative_or_absolute(
                        archived_solutions, project_root
                    ),
                    "status": "success",
                }
            )
            LOGGER.info("Run %d completata", run_id)

        except Exception as error:
            failures += 1
            row["error"] = f"{type(error).__name__}: {error}"
            LOGGER.exception("Run %d fallita", run_id)

        finally:
            row["elapsed_seconds"] = f"{time.monotonic() - started:.6f}"
            append_csv_row(paths.csv, row)

        if row["status"] == "failed" and args.stop_on_error:
            LOGGER.error("Interruzione richiesta dopo il primo errore")
            break

    if failures:
        LOGGER.warning("Esperimento terminato con %d run fallite", failures)
        return 1

    LOGGER.info("Esperimento terminato senza errori")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
