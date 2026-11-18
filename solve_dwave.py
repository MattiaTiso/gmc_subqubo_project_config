
#!/usr/bin/env python3
"""Solve saved sub-QUBOs with D-Wave QPU, Neal, or an exact local solver."""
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
from src.topology import (
    find_solver_and_native_remapping,
    find_solver_for_existing_mapping,
    logical_edges_from_matrix,
    mapping_is_native,
    topology_type_from_metadata,
    validate_native_problem,
)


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
) -> tuple[dict[int, float], dict[tuple[int, int], float], list[int]]:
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

    return physical_linear, physical_quadratic, all_physical_variables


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
    parser.add_argument(
        "--run-id",
        type=int,
        default=None,
        help="Optional repetition index recorded in the result payload.",
    )
    args = parser.parse_args()

    config, config_path = load_config(
        args.config,
        {"experiment", "instance", "subqubo_output", "dwave", "dwave_output"},
    )
    instance_cfg = config["instance"]
    subqubo_cfg = config["subqubo_output"]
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

    backend = config["solver"]["type"]
    if backend not in {"dwave", "neal", "exact"}:
        raise ValueError(
            f"Unsupported solver backend {backend!r}; expected dwave, neal, or exact"
        )

    try:
        import dimod
    except ImportError as exc:
        raise RuntimeError("dimod is required for all solver backends") from exc

    logical_to_physical = None
    generation_solver = None
    generation_graph_id = None
    topology_type = None
    execution_solver = None
    execution_graph_id = None
    mapping_mode = None
    execution_mapping = None
    exact_max_variables = int(config["exact"].get("max_variables", 16)) if "exact" in config else 16

    if backend == "dwave":
        try:
            from dwave.system import DWaveSampler
        except ImportError as exc:
            raise RuntimeError("dwave-system is required for the dwave backend") from exc
        logical_to_physical = decode_logical_to_physical(
            instance["logical_to_physical"]
        )
        topology_metadata = instance["topology_metadata"]
        generation_solver = topology_metadata.get(
            "selected_solver_name", topology_metadata["solver_name"]
        )
        generation_graph_id = topology_metadata.get("graph_id")
        topology_type = topology_type_from_metadata(topology_metadata)
        sampling_parameters = dict(config["dwave"].get("sampling_parameters", {}))
        logical_nodes = set(range(Q.shape[0]))
        logical_edges = logical_edges_from_matrix(Q)

        direct_solver = find_solver_for_existing_mapping(
            topology_type,
            logical_to_physical,
            logical_edges,
            generation_solver,
        )
        print(f"[INFO] Direct solver selection: {direct_solver}\n") 
        if direct_solver is not None:
            sampler = DWaveSampler(solver=direct_solver["name"], failover=False)
            direct_mapping_is_valid = mapping_is_native(
                logical_nodes,
                logical_edges,
                logical_to_physical,
                sampler,
            )
            print(
                "[INFO] Using direct solver: \n"
                f"solver={direct_solver['name']!r}, topology={topology_type!r}\n"
                f"direct_mapping_is_valid={direct_mapping_is_valid}"
            )
        else:
            sampler = None
            direct_mapping_is_valid = False

        if direct_mapping_is_valid:
            execution_mapping = dict(logical_to_physical)
            mapping_mode = "reused_original_mapping"
        else:
            if sampler is not None:
                print(
                    "[WARNING] The solver selected by Ocean no longer passes "
                    "the final native-mapping validation; proceeding with "
                    "same-topology native remapping."
                )
                sampler.close()

            sampler, execution_mapping, remapped_solver = (
                find_solver_and_native_remapping(
                    topology_type,
                    logical_nodes,
                    logical_edges,
                )
            )
            direct_solver = remapped_solver
            mapping_mode = "native_remapping"

        execution_solver = sampler.solver.name
        execution_graph_id = sampler.properties.get("graph_id")
        print(
            "[INFO] QPU selection: "
            f"solver={execution_solver!r}, topology={topology_type!r}, "
            f"mapping_mode={mapping_mode!r}, "
            f"active_qubits={len(sampler.nodelist)}"
        )
    elif backend == "neal":
        try:
            import neal
        except ImportError as exc:
            raise RuntimeError(
                "dwave-neal is required for the neal backend; install it with pip install dwave-neal"
            ) from exc
        sampling_parameters = dict(config["neal"].get("sampling_parameters", {}))
        sampler = neal.SimulatedAnnealingSampler()
    else:
        oversized_clusters = []
        for descriptor in decomposition["subqubos"]:
            cluster_id = int(descriptor["cluster_id"])
            global_variables = np.asarray(
                subqubo_arrays[descriptor["variables_key"]],
                dtype=int,
            )
            num_variables = len(global_variables)
            if num_variables > exact_max_variables:
                oversized_clusters.append(
                    {
                        "cluster_id": cluster_id,
                        "num_variables": num_variables,
                    }
                )

        if oversized_clusters:
            description = ", ".join(
                f"cluster {item['cluster_id']}: "
                f"{item['num_variables']} variables"
                for item in oversized_clusters
            )
            print(
                "[SKIP] Exact backend not executed for "
                f"k={decomposition['k']}: at least one SubQUBO exceeds "
                f"the {exact_max_variables}-variable limit "
                f"({description})."
            )
            return

        sampling_parameters = {}
        sampler = dimod.ExactSolver()

    base_seed = sampling_parameters.get("seed")
    cluster_results = []
    local_solutions: dict[int, np.ndarray] = {}
    total_client_wall_seconds = 0.0

    try:
        for descriptor in decomposition["subqubos"]:
            cluster_id = int(descriptor["cluster_id"])
            local_matrix = np.asarray(
                subqubo_arrays[descriptor["matrix_key"]], dtype=np.float64
            )
            global_variables = np.asarray(
                subqubo_arrays[descriptor["variables_key"]], dtype=int
            )
            local_offset = float(descriptor["offset"])
            num_variables = len(global_variables)

            if backend == "dwave":
                linear, quadratic, physical_order = local_qubo_to_physical(
                    local_matrix,
                    global_variables,
                    execution_mapping,
                )
                bqm = dimod.BinaryQuadraticModel(
                    linear, quadratic, local_offset, dimod.BINARY
                )
                validate_native_problem(linear, quadratic, sampler)
                submitted_order = physical_order
                physical_variables = physical_order
                current_parameters = dict(sampling_parameters)
            else:
                linear, quadratic = symmetric_matrix_to_qubo(local_matrix)
                for variable in range(num_variables):
                    linear.setdefault(variable, 0.0)
                bqm = dimod.BinaryQuadraticModel(
                    linear, quadratic, local_offset, dimod.BINARY
                )
                submitted_order = list(range(num_variables))
                physical_variables = None
                current_parameters = dict(sampling_parameters)
                if backend == "neal" and base_seed is not None:
                    current_parameters["seed"] = int(base_seed) + cluster_id
            started = time.perf_counter()
            sampleset = sampler.sample(bqm, **current_parameters)
            if hasattr(sampleset, "resolve"):
                sampleset.resolve()
            client_wall_seconds = time.perf_counter() - started
            total_client_wall_seconds += client_wall_seconds

            if len(sampleset) == 0:
                raise RuntimeError(f"No samples returned for cluster {cluster_id}")
            best = sampleset.first
            best_local_solution = np.asarray(
                [int(best.sample[variable]) for variable in submitted_order],
                dtype=np.int8,
            )
            recomputed_energy = float(
                best_local_solution @ local_matrix @ best_local_solution
                + local_offset
            )
            if not np.isclose(
                recomputed_energy, float(best.energy), rtol=1e-7, atol=1e-7
            ):
                raise RuntimeError(
                    f"Energy mismatch for cluster {cluster_id}: "
                    f"local={recomputed_energy}, sampler={best.energy}"
                )

            local_solutions[cluster_id] = best_local_solution
            if backend == "exact":
                sample_records = [{
                    "sample": {
                        str(variable): int(best.sample[variable])
                        for variable in submitted_order
                    },
                    "energy": float(best.energy),
                    "num_occurrences": int(best.num_occurrences),
                }]
            else:
                sample_records = sampleset_records(sampleset, submitted_order)

            cluster_results.append(
                {
                    "cluster_id": cluster_id,
                    "global_variables": global_variables.tolist(),
                    "physical_variables": physical_variables,
                    "num_variables": num_variables,
                    "num_quadratic_interactions": len(quadratic),
                    "best_local_solution": best_local_solution.tolist(),
                    "best_energy": float(best.energy),
                    "best_num_occurrences": int(best.num_occurrences),
                    "client_wall_seconds": client_wall_seconds,
                    "timing": sampleset.info.get("timing", {}),
                    "problem_id": sampleset.info.get("problem_id"),
                    "sampling_parameters": current_parameters,
                    "samples": sample_records,
                }
            )
    finally:
        if hasattr(sampler, "close"):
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

    # Aggregate the physical QPU time reported per cluster. The values are
    # stored in microseconds by the Ocean timing dictionary.
    total_qpu_access_seconds = sum(
        float(cluster["timing"].get("qpu_access_time", 0.0))
        for cluster in cluster_results
    ) / 1e6
    total_qpu_programming_seconds = sum(
        float(cluster["timing"].get("qpu_programming_time", 0.0))
        for cluster in cluster_results
    ) / 1e6
    total_qpu_anneal_seconds = sum(
        float(cluster["timing"].get("qpu_sampling_time", 0.0))
        for cluster in cluster_results
    ) / 1e6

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
            "solver_backend": backend,
            "generation_solver_name": generation_solver,
            "generation_graph_id": generation_graph_id,
            "execution_solver_name": execution_solver,
            "execution_graph_id": execution_graph_id,
            "topology_type": topology_type,
            "mapping_mode": mapping_mode,
            "execution_logical_to_physical": (
                None if execution_mapping is None else [
                    {"source": int(logical), "target": int(physical)}
                    for logical, physical in sorted(execution_mapping.items())
                ]
            ),
            "sampling_parameters": sampling_parameters,
            "run_id": args.run_id,
            "total_client_wall_seconds": total_client_wall_seconds,
            "total_qpu_access_seconds": total_qpu_access_seconds,
            "total_qpu_programming_seconds": total_qpu_programming_seconds,
            "total_qpu_anneal_seconds": total_qpu_anneal_seconds,
            "cluster_results": cluster_results,
            "global_solution": global_solution.tolist(),
            "global_metrics": global_metrics,
            "gsp_status": (
                "computed_exactly_per_subqubo" if backend == "exact" else
                "not_computed: exact local ground energies are required"
            ),
        },
    )
    copy_config(
        config_path,
        output_dir,
        f"solver_config_k{decomposition['k']}_{backend}.json",
    )


if __name__ == "__main__":
    main()
