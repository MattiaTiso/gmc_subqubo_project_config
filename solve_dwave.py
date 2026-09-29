
#!/usr/bin/env python3
"""Solve saved sub-QUBOs directly on the fixed D-Wave QPU and concatenate them."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.io_utils import (
    copy_config,
    load_config,
    load_json,
    load_npz,
    matrix_sha256,
    resolve_project_path,
    save_json,
    save_npz,
    vector_sha256,
)
from src.subqubo import symmetric_matrix_to_qubo
from src.topology import assert_same_working_graph, validate_native_problem


def decode_logical_to_physical(records: list[dict]) -> dict[int, int]:
    """Decode the mapping serialized in instance.json."""
    mapping = {}
    for record in records:
        logical = int(record["source"])
        physical = record["target"]
        if not isinstance(physical, (int, np.integer)):
            raise TypeError(
                "Direct QPU sampling requires integer physical qubit labels; "
                f"received {physical!r}"
            )
        mapping[logical] = int(physical)
    return mapping


def local_qubo_to_physical(
    local_matrix: np.ndarray,
    global_variables: np.ndarray,
    logical_to_physical: dict[int, int],
):
    """Convert one local symmetric matrix to physical QPU biases."""
    local_linear, local_quadratic = symmetric_matrix_to_qubo(local_matrix)

    physical_linear = {
        logical_to_physical[int(global_variables[local])]: float(bias)
        for local, bias in local_linear.items()
    }
    physical_quadratic = {
        (
            logical_to_physical[int(global_variables[u])],
            logical_to_physical[int(global_variables[v])],
        ): float(bias)
        for (u, v), bias in local_quadratic.items()
    }

    # Variables with zero linear bias must still be present in the submitted BQM.
    all_physical_variables = [
        logical_to_physical[int(global_variable)]
        for global_variable in global_variables
    ]
    for physical_variable in all_physical_variables:
        physical_linear.setdefault(physical_variable, 0.0)

    return physical_linear, physical_quadratic


def sampleset_records(sampleset, physical_order: list[int]) -> list[dict]:
    """Serialize all unique returned samples, energies and occurrence counts."""
    records = []
    for datum in sampleset.data(
        fields=["sample", "energy", "num_occurrences"],
        sorted_by="energy",
    ):
        records.append(
            {
                "physical_sample": {
                    str(qubit): int(datum.sample[qubit])
                    for qubit in physical_order
                },
                "energy": float(datum.energy),
                "num_occurrences": int(datum.num_occurrences),
            }
        )
    return records


def evaluate_global_solution(
    solution: np.ndarray,
    global_matrix: np.ndarray,
    global_offset: float,
    planted: np.ndarray,
) -> dict:
    energy = float(solution @ global_matrix @ solution + global_offset)
    optimum_energy = float(planted @ global_matrix @ planted + global_offset)
    hamming_distance = int(np.count_nonzero(solution != planted))
    return {
        "global_energy": energy,
        "known_optimum_energy": optimum_energy,
        "energy_gap": energy - optimum_energy,
        "hamming_distance_from_planted": hamming_distance,
        "normalized_hamming_distance_from_planted": (
            hamming_distance / len(solution) if len(solution) else 0.0
        ),
        "matches_planted_solution": bool(np.array_equal(solution, planted)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config, config_path = load_config(
        args.config,
        {"experiment", "instance", "subqubo_output", "dwave", "dwave_output"},
    )
    instance_cfg = config["instance"]
    subqubo_cfg = config["subqubo_output"]
    dwave_cfg = config["dwave"]
    output_cfg = config["dwave_output"]

    instance_dir = resolve_project_path(instance_cfg["directory"])
    subqubo_dir = resolve_project_path(subqubo_cfg["directory"])
    output_dir = resolve_project_path(output_cfg["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    instance = load_json(instance_dir / instance_cfg["metadata_file"])
    instance_arrays = load_npz(instance_dir / instance_cfg["arrays_file"])
    decomposition = load_json(subqubo_dir / subqubo_cfg["metadata_file"])
    subqubo_arrays = load_npz(subqubo_dir / subqubo_cfg["arrays_file"])

    Q = np.asarray(instance_arrays["Q"], dtype=np.float64)
    planted = np.asarray(instance_arrays["planted"], dtype=np.int8)
    initial_solution = np.asarray(
        instance_arrays["initial_solution"], dtype=np.int8
    )

    if matrix_sha256(Q) != instance["matrix_sha256"]:
        raise RuntimeError("Global-QUBO checksum mismatch")
    if vector_sha256(initial_solution) != instance["initial_solution_sha256"]:
        raise RuntimeError("Initial-solution checksum mismatch")
    if decomposition["matrix_sha256"] != instance["matrix_sha256"]:
        raise RuntimeError("Decomposition belongs to another global QUBO")
    if (
        decomposition["initial_solution_sha256"]
        != instance["initial_solution_sha256"]
    ):
        raise RuntimeError("Decomposition used another initial solution")

    logical_to_physical = decode_logical_to_physical(
        instance["logical_to_physical"]
    )
    topology_metadata = instance["topology_metadata"]
    selected_solver = topology_metadata.get(
        "selected_solver_name", topology_metadata["solver_name"]
    )
    expected_graph_id = topology_metadata.get("graph_id")

    try:
        import dimod
        from dwave.system import DWaveSampler
    except ImportError as exc:
        raise RuntimeError(
            "dimod and dwave-system are required for quantum-annealer sampling"
        ) from exc

    sampling_parameters = dict(dwave_cfg.get("sampling_parameters", {}))
    sampler = DWaveSampler(solver=selected_solver, failover=False)

    cluster_results = []
    local_solutions: dict[int, np.ndarray] = {}
    total_client_wall_seconds = 0.0

    try:
        # A fallback solver is forbidden here: the physical mapping was created
        # for this exact solver and working graph.
        assert_same_working_graph(
            sampler,
            expected_solver=selected_solver,
            expected_graph_id=expected_graph_id,
        )

        for descriptor in decomposition["subqubos"]:
            cluster_id = int(descriptor["cluster_id"])
            local_matrix = np.asarray(
                subqubo_arrays[descriptor["matrix_key"]], dtype=np.float64
            )
            global_variables = np.asarray(
                subqubo_arrays[descriptor["variables_key"]], dtype=int
            )
            local_offset = float(descriptor["offset"])

            physical_linear, physical_quadratic = local_qubo_to_physical(
                local_matrix,
                global_variables,
                logical_to_physical,
            )
            validate_native_problem(
                physical_linear,
                physical_quadratic,
                sampler,
            )

            physical_order = [
                logical_to_physical[int(global_variable)]
                for global_variable in global_variables
            ]
            bqm = dimod.BinaryQuadraticModel(
                physical_linear,
                physical_quadratic,
                local_offset,
                dimod.BINARY,
            )

            start = time.perf_counter()
            sampleset = sampler.sample(bqm, **sampling_parameters)
            sampleset.resolve()
            wall_seconds = time.perf_counter() - start
            total_client_wall_seconds += wall_seconds

            records = sampleset_records(sampleset, physical_order)
            if not records:
                raise RuntimeError(f"No samples returned for cluster {cluster_id}")

            best_record = records[0]
            best_local = np.asarray(
                [
                    best_record["physical_sample"][str(qubit)]
                    for qubit in physical_order
                ],
                dtype=np.int8,
            )
            local_solutions[cluster_id] = best_local

            recomputed_local_energy = float(
                best_local @ local_matrix @ best_local + local_offset
            )
            if not np.isclose(
                recomputed_local_energy,
                best_record["energy"],
                rtol=1e-7,
                atol=1e-7,
            ):
                raise RuntimeError(
                    f"Energy mismatch for cluster {cluster_id}: "
                    f"local={recomputed_local_energy}, "
                    f"sampleset={best_record['energy']}"
                )

            cluster_results.append(
                {
                    "cluster_id": cluster_id,
                    "global_variables": global_variables.tolist(),
                    "physical_variables": physical_order,
                    "num_variables": len(global_variables),
                    "num_quadratic_interactions": len(physical_quadratic),
                    "best_local_solution": best_local.tolist(),
                    "best_energy": float(best_record["energy"]),
                    "best_num_occurrences": int(
                        best_record["num_occurrences"]
                    ),
                    "client_wall_seconds": wall_seconds,
                    "timing": sampleset.info.get("timing", {}),
                    "problem_id": sampleset.info.get("problem_id"),
                    "samples": records,
                }
            )
    finally:
        sampler.close()

    global_solution = np.empty(len(Q), dtype=np.int8)
    assigned = np.zeros(len(Q), dtype=bool)
    for descriptor in decomposition["subqubos"]:
        cluster_id = int(descriptor["cluster_id"])
        global_variables = np.asarray(
            subqubo_arrays[descriptor["variables_key"]], dtype=int
        )
        global_solution[global_variables] = local_solutions[cluster_id]
        assigned[global_variables] = True
    if not assigned.all():
        raise RuntimeError("The concatenated solution does not assign all variables")

    global_metrics = evaluate_global_solution(
        global_solution,
        Q,
        float(instance["offset"]),
        planted,
    )
    initial_metrics = evaluate_global_solution(
        initial_solution,
        Q,
        float(instance["offset"]),
        planted,
    )
    global_metrics["initial_global_energy"] = initial_metrics["global_energy"]
    global_metrics["energy_improvement_from_initial"] = (
        initial_metrics["global_energy"] - global_metrics["global_energy"]
    )

    result_name = output_cfg["metadata_file"]
    arrays_name = output_cfg["arrays_file"]
    save_npz(
        output_dir / arrays_name,
        global_solution=global_solution,
        planted_solution=planted,
        initial_solution=initial_solution,
    )
    save_json(
        output_dir / result_name,
        {
            "experiment_id": config["experiment"]["id"],
            "k": decomposition["k"],
            "matrix_sha256": instance["matrix_sha256"],
            "initial_solution_sha256": instance[
                "initial_solution_sha256"
            ],
            "solver_name": selected_solver,
            "graph_id": expected_graph_id,
            "sampling_parameters": sampling_parameters,
            "total_client_wall_seconds": total_client_wall_seconds,
            "cluster_results": cluster_results,
            "global_solution": global_solution.tolist(),
            "global_metrics": global_metrics,
            "gsp_status": (
                "not_computed: exact local ground energies are required; "
                "all QPU energies and occurrence counts were saved"
            ),
        },
    )
    copy_config(
        config_path,
        output_dir,
        f"dwave_config_k{decomposition['k']}.json",
    )


if __name__ == "__main__":
    main()
