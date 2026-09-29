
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
