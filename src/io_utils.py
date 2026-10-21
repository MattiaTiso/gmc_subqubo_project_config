
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (project_root() / path).resolve()


def load_config(path: str | Path, required_sections: set[str]) -> tuple[dict, Path]:
    config_path = resolve_project_path(path)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    missing = required_sections - set(config)
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")
    return config, config_path


def copy_config(config_path: Path, output_directory: Path, output_name: str) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_directory / output_name)


def json_ready(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def save_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {'schema_version': SCHEMA_VERSION, **json_ready(payload)}
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def load_json(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version={data.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    return data


def save_npz(path: str | Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def matrix_sha256(matrix: np.ndarray) -> str:
    canonical = np.ascontiguousarray(matrix, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(canonical.dtype).encode())
    digest.update(str(canonical.shape).encode())
    digest.update(canonical.tobytes())
    return digest.hexdigest()


def vector_sha256(vector: np.ndarray) -> str:
    canonical = np.ascontiguousarray(vector, dtype=np.int8)
    digest = hashlib.sha256()
    digest.update(str(canonical.dtype).encode())
    digest.update(str(canonical.shape).encode())
    digest.update(canonical.tobytes())
    return digest.hexdigest()


def validate_clusters(clusters, n: int) -> list[list[int]]:
    normalized = [sorted(map(int, cluster)) for cluster in clusters]
    if any(not cluster for cluster in normalized):
        raise ValueError('Empty clusters are not allowed')
    flattened = [variable for cluster in normalized for variable in cluster]
    if sorted(flattened) != list(range(n)):
        raise ValueError('Clusters are not a disjoint partition of 0,...,n-1')
    return normalized


def encode_mapping(mapping: dict) -> list[dict]:
    return [
        {'source': json_ready(source), 'target': json_ready(target)}
        for source, target in mapping.items()
    ]


def balanced_clusters(
    clusters: list[list[int]],
    n: int,
) -> list[list[int]]:
    """Balance GMC clusters while preserving surplus blocks when possible.

    The preferred target size is ``ceil(n / k)``, where ``k`` is the
    number of input clusters. Target capacities are assigned in cluster-index
    order until all variables are covered. The final non-empty cluster can be
    smaller than the preferred size, and zero-capacity clusters are removed.

    Each original cluster initially retains as many variables as allowed by
    its target size. Its surplus variables are stored as one overflow block,
    preserving the association between overflow index and source cluster.

    Complete overflow blocks are reassigned first. At each iteration, the
    longest block that fits entirely into an incomplete destination cluster is
    selected. Exact fits are preferred; otherwise, the destination with the
    smallest sufficient remaining capacity is selected. Remaining ties are
    resolved using the lowest cluster index.

    When no complete overflow block fits, residual variables are distributed
    continuously by scanning overflow blocks in source-cluster index order and
    filling destination clusters in destination-index order.

    Logical variable identifiers are preserved. Therefore, physical qubits can
    subsequently be recovered through the existing global logical-to-physical
    mapping.

    Parameters
    ----------
    clusters
        GMC partition containing global logical variable indices.
    n
        Number of variables in the global QUBO. The clusters must form a
        disjoint partition of ``0, ..., n - 1``.

    Returns
    -------
    list[list[int]]
        Non-empty balanced clusters containing the original logical variable
        indices. The output can contain fewer clusters than the input.

    Raises
    ------
    ValueError
        If the arguments are invalid or the clusters are not a partition of
        ``0, ..., n - 1``.
    RuntimeError
        If an internal inconsistency occurs during redistribution.
    """
    if n <= 0:
        raise ValueError("n must be positive.")

    if not clusters:
        raise ValueError("At least one cluster is required.")

    number_of_clusters = len(clusters)

    variables = [
        int(variable)
        for cluster in clusters
        for variable in cluster
    ]
    expected_variables = list(range(n))

    if sorted(variables) != expected_variables:
        raise ValueError(
            "The input clusters must form a disjoint partition of the logical "
            "variables 0, ..., n - 1."
        )

    preferred_size = (
        n + number_of_clusters - 1
    ) // number_of_clusters
    remaining_variables = n
    target_sizes = []
    for _ in range(number_of_clusters):
        target_size = min(preferred_size, remaining_variables)
        target_sizes.append(target_size)
        remaining_variables -= target_size

    if remaining_variables != 0:
        raise RuntimeError(
            "Internal balancing error: target capacities do not cover all "
            "variables."
        )

    balanced: list[list[int]] = []
    overflow: list[list[int]] = []

    # Preserve as much of each original cluster as its target size permits.
    # overflow[i] remains associated with original cluster i.
    for cluster_index, cluster in enumerate(clusters):
        cluster_variables = [int(variable) for variable in cluster]
        target_size = target_sizes[cluster_index]
        balanced.append(cluster_variables[:target_size])
        overflow.append(cluster_variables[target_size:])

    # Phase 1: repeatedly move the longest complete overflow block that fits.
    while True:
        fitting_candidates = []

        for source_index, overflow_block in enumerate(overflow):
            if not overflow_block:
                continue

            valid_destinations = []

            for destination_index in range(number_of_clusters):
                if destination_index == source_index:
                    continue

                destination_capacity = (
                    target_sizes[destination_index]
                    - len(balanced[destination_index])
                )

                if destination_capacity >= len(overflow_block):
                    valid_destinations.append(destination_index)

            if valid_destinations:
                fitting_candidates.append(
                    (
                        len(overflow_block),
                        source_index,
                        valid_destinations,
                    )
                )

        if not fitting_candidates:
            break

        # Longest block first; for equal lengths, lowest source index first.
        fitting_candidates.sort(
            key=lambda candidate: (-candidate[0], candidate[1])
        )

        block_size, source_index, valid_destinations = fitting_candidates[0]

        # Exact fit first, then smallest sufficient residual capacity, then
        # lowest destination index.
        destination_index = min(
            valid_destinations,
            key=lambda index: (
                target_sizes[index]
                - len(balanced[index])
                - block_size,
                index,
            ),
        )

        balanced[destination_index].extend(overflow[source_index])
        overflow[source_index] = []

    # Phase 2: split residual blocks only when no complete block fits.
    destination_index = 0

    for source_index in range(number_of_clusters):
        while overflow[source_index]:
            while destination_index < number_of_clusters:
                destination_capacity = (
                    target_sizes[destination_index]
                    - len(balanced[destination_index])
                )

                if destination_capacity > 0:
                    break

                destination_index += 1

            if destination_index >= number_of_clusters:
                raise RuntimeError(
                    "Internal balancing error: no destination capacity remains "
                    "for overflow variables."
                )

            destination_capacity = (
                target_sizes[destination_index]
                - len(balanced[destination_index])
            )
            number_to_move = min(
                destination_capacity,
                len(overflow[source_index]),
            )

            balanced[destination_index].extend(
                overflow[source_index][:number_to_move]
            )
            del overflow[source_index][:number_to_move]

    if any(overflow_block for overflow_block in overflow):
        raise RuntimeError(
            "Internal balancing error: some overflow variables were not reassigned."
        )

    resulting_sizes = [len(cluster) for cluster in balanced]

    if resulting_sizes != target_sizes:
        raise RuntimeError(
            "Internal balancing error: resulting cluster sizes "
            f"{resulting_sizes} differ from target sizes {target_sizes}."
        )

    resulting_variables = [
        variable
        for cluster in balanced
        for variable in cluster
    ]

    if sorted(resulting_variables) != expected_variables:
        raise RuntimeError(
            "Internal balancing error: variables were lost, duplicated or "
            "modified during redistribution."
        )

    return [cluster for cluster in balanced if cluster]
