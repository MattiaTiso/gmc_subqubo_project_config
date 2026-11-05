
"""D-Wave working-graph acquisition with dynamic solver discovery."""
from __future__ import annotations

from collections import deque
from typing import Hashable, Mapping

import networkx as nx
import numpy as np


def node_sort_key(node: Hashable) -> tuple[str, str]:
    return type(node).__name__, repr(node)


def select_connected_subgraph(graph: nx.Graph, n: int, seed: int) -> nx.Graph:
    if n <= 0:
        raise ValueError("n must be positive")

    components = [
        list(component)
        for component in nx.connected_components(graph)
        if len(component) >= n
    ]
    if not components:
        raise ValueError(f"No connected component contains at least {n} nodes")

    rng = np.random.default_rng(seed)
    component = components[int(rng.integers(len(components)))]
    rng.shuffle(component)
    start = component[0]

    selected: list[Hashable] = []
    seen = {start}
    queue: deque[Hashable] = deque([start])

    while queue and len(selected) < n:
        node = queue.popleft()
        selected.append(node)
        neighbors = [v for v in graph.neighbors(node) if v not in seen]
        rng.shuffle(neighbors)
        seen.update(neighbors)
        queue.extend(neighbors)

    if len(selected) != n:
        raise RuntimeError("Unable to select the requested connected subgraph")
    return graph.subgraph(selected).copy()


def build_mappings(
    physical_graph: nx.Graph,
) -> tuple[dict[int, Hashable], dict[Hashable, int]]:
    physical_nodes = sorted(physical_graph.nodes, key=node_sort_key)
    logical_to_physical = dict(enumerate(physical_nodes))
    physical_to_logical = {
        physical: logical
        for logical, physical in logical_to_physical.items()
    }
    return logical_to_physical, physical_to_logical


def _solver_name(solver) -> str:
    """Support current and older cloud-client solver name attributes."""
    return str(getattr(solver, "name", getattr(solver, "id", "")))


def _solver_load(solver) -> float:
    load = getattr(solver, "avg_load", None)
    return float(load) if load is not None else float("inf")


def _solver_qubits(solver) -> int:
    count = getattr(solver, "num_active_qubits", None)
    if count is not None:
        return int(count)
    properties = getattr(solver, "properties", {}) or {}
    return int(properties.get("num_qubits", 0) or 0)


def list_available_advantage_solvers() -> list[dict]:
    """Query the solvers available to the configured Leap token.

    Only online QPU solvers whose name starts with ``Advantage`` are retained,
    which includes both Advantage and Advantage2 systems. The returned list is
    sorted by increasing average load, then decreasing active-qubit count, and
    finally by solver name for deterministic fallback selection.
    """
    try:
        from dwave.cloud import Client
    except ImportError as exc:
        raise RuntimeError("dwave-cloud-client is required for solver discovery") from exc

    with Client.from_config(client="qpu") as client:
        qpu_solvers = client.get_solvers(
            refresh=True,
            qpu=True,
            online=True,
            order_by=None,
        )

    advantage_solvers = [
        solver
        for solver in qpu_solvers
        if _solver_name(solver).lower().startswith("advantage")
    ]
    advantage_solvers.sort(
        key=lambda solver: (
            _solver_load(solver),
            -_solver_qubits(solver),
            _solver_name(solver),
        )
    )

    return [
        {
            "name": _solver_name(solver),
            "avg_load": None
            if _solver_load(solver) == float("inf")
            else _solver_load(solver),
            "num_active_qubits": _solver_qubits(solver),
            "topology": (getattr(solver, "properties", {}) or {}).get("topology"),
        }
        for solver in advantage_solvers
    ]


def choose_advantage_solver(requested_solver_name: str | None) -> tuple[str, dict]:
    """Use the requested available solver, otherwise choose the first fallback."""
    available = list_available_advantage_solvers()
    if not available:
        raise RuntimeError(
            "No online Advantage or Advantage2 QPU is available to the configured token"
        )

    available_names = [solver["name"] for solver in available]
    if requested_solver_name in available_names:
        selected = requested_solver_name
        used_fallback = False
    else:
        selected = available_names[0]
        used_fallback = True

    selection_metadata = {
        "requested_solver_name": requested_solver_name,
        "selected_solver_name": selected,
        "used_solver_fallback": used_fallback,
        "available_advantage_solvers": available,
        "selection_policy": (
            "requested solver when online and token-accessible; otherwise first "
            "online Advantage/Advantage2 solver ordered by avg_load ascending, "
            "active-qubit count descending, and name ascending"
        ),
    }
    return selected, selection_metadata


def acquire_qpu_instance_graph(
    n: int,
    seed: int,
    solver_name: str | None = None,
):
    """Discover a usable Advantage QPU, then acquire its current working graph.

    The JSON configuration remains unchanged. ``solver_name`` is interpreted as
    a preference rather than an unconditional requirement. If it is not among
    the online QPUs available to the configured token, the first dynamically
    selected Advantage/Advantage2 solver is used instead.
    """
    try:
        from dwave.system import DWaveSampler
    except ImportError as exc:
        raise RuntimeError("dwave-system is required for QPU access") from exc

    selected_name, selection_metadata = choose_advantage_solver(solver_name)
    sampler = DWaveSampler(
        solver=selected_name,
        failover=False,
    )

    try:
        working_graph = sampler.to_networkx_graph()
        selected_graph = select_connected_subgraph(working_graph, n, seed)
    except Exception:
        sampler.close()
        raise

    metadata = {
        **selection_metadata,
        "solver_name": sampler.solver.name,
        "graph_id": sampler.properties.get("graph_id"),
        "topology": sampler.properties.get("topology"),
        "active_qubits": len(sampler.nodelist),
        "active_couplers": len(sampler.edgelist),
        "selected_qubits": selected_graph.number_of_nodes(),
        "selected_couplers": selected_graph.number_of_edges(),
    }
    return sampler, selected_graph, metadata


def assert_same_working_graph(
    sampler,
    expected_solver: str,
    expected_graph_id,
) -> None:
    if sampler.solver.name != expected_solver:
        raise RuntimeError(
            f"Solver changed: expected {expected_solver!r}, "
            f"got {sampler.solver.name!r}"
        )
    current_graph_id = sampler.properties.get("graph_id")
    if current_graph_id != expected_graph_id:
        raise RuntimeError(
            f"Working graph changed: expected {expected_graph_id!r}, "
            f"got {current_graph_id!r}"
        )


def validate_native_problem(
    physical_linear: Mapping[Hashable, float],
    physical_quadratic: Mapping[tuple[Hashable, Hashable], float],
    sampler,
) -> None:
    active_nodes = set(sampler.nodelist)
    active_edges = {frozenset(edge) for edge in sampler.edgelist}
    used_nodes = set(physical_linear)
    used_nodes.update(node for edge in physical_quadratic for node in edge)
    missing_nodes = used_nodes - active_nodes
    missing_edges = {
        (u, v)
        for u, v in physical_quadratic
        if u != v and frozenset((u, v)) not in active_edges
    }
    if missing_nodes or missing_edges:
        raise RuntimeError(
            f"Problem is not native: missing_nodes={missing_nodes}, "
            f"missing_edges={missing_edges}"
        )


def topology_type_from_metadata(topology_metadata: Mapping) -> str:
    """Return the normalized topology type stored with a generated instance."""
    topology = topology_metadata.get("topology")
    if isinstance(topology, Mapping) and topology.get("type"):
        return str(topology["type"]).lower()
    for key in ("topology_type", "type"):
        if topology_metadata.get(key):
            return str(topology_metadata[key]).lower()
    raise KeyError("Instance metadata does not contain a topology type")


def logical_edges_from_matrix(
    matrix: np.ndarray,
    atol: float = 0.0,
) -> set[tuple[int, int]]:
    """Return undirected logical edges with a nonzero quadratic interaction."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("QUBO matrix must be square")
    return {
        (i, j)
        for i in range(matrix.shape[0])
        for j in range(i + 1, matrix.shape[1])
        if abs(float(matrix[i, j])) > atol
        or abs(float(matrix[j, i])) > atol
    }


def _normalized_coupler(u: Hashable, v: Hashable) -> tuple[Hashable, Hashable]:
    return tuple(sorted((u, v), key=node_sort_key))


def physical_requirements(
    logical_to_physical: Mapping[int, Hashable],
    logical_edges: set[tuple[int, int]],
) -> tuple[set[Hashable], set[tuple[Hashable, Hashable]]]:
    """Translate logical nodes and edges through the stored native mapping."""
    required_qubits = set(logical_to_physical.values())
    required_couplers = {
        _normalized_coupler(logical_to_physical[u], logical_to_physical[v])
        for u, v in logical_edges
    }
    return required_qubits, required_couplers


def _solver_summary(solver) -> dict:
    properties = getattr(solver, "properties", {}) or {}
    return {
        "name": _solver_name(solver),
        "graph_id": getattr(solver, "graph_id", None)
        or properties.get("graph_id"),
        "topology": properties.get("topology"),
        "num_active_qubits": _solver_qubits(solver),
        "avg_load": None
        if _solver_load(solver) == float("inf")
        else _solver_load(solver),
    }


def _ordered_qpu_solvers(
    topology_type: str,
    minimum_active_qubits: int,
):
    """Return online QPUs ordered by active-qubit count."""

    try:
        from dwave.cloud import Client
    except ImportError as exc:
        raise RuntimeError(
            "dwave-cloud-client is required "
            "for solver discovery"
        ) from exc

    print(
        "[INFO] Querying Ocean solver catalog: "
        f"topology={topology_type!r}, "
        f"minimum_active_qubits="
        f"{minimum_active_qubits}"
    )

    with Client.from_config(
        client="qpu",
    ) as client:
        solvers = client.get_solvers(
            refresh=False,
            qpu=True,
            online=True,
            topology__type=topology_type,
            num_active_qubits__gte=(
                minimum_active_qubits
            ),
            order_by="num_active_qubits",
        )

    print(
        "[INFO] Matching online QPUs:",
        [
            (
                _solver_name(solver),
                _solver_qubits(solver),
            )
            for solver in solvers
        ],
    )

    return solvers


def find_solver_for_existing_mapping(
    topology_type: str,
    logical_to_physical: Mapping[
        int,
        Hashable,
    ],
    logical_edges: set[
        tuple[int, int]
    ],
    preferred_solver_name: str | None = None,
) -> dict | None:
    """Find a QPU supporting the stored mapping.

    Solver discovery is intentionally lightweight.
    Qubit and coupler compatibility are checked
    locally against each returned solver graph.
    """

    try:
        from dwave.system import DWaveSampler
    except ImportError as exc:
        raise RuntimeError(
            "dwave-system is required "
            "for QPU access"
        ) from exc

    logical_nodes = set(
        logical_to_physical
    )
    print("[INFO] Checking stored mapping against online QPUs: ")
    solver_records = _ordered_qpu_solvers(
        topology_type=topology_type,
        minimum_active_qubits=len(
            logical_nodes
        ),
    )
    print(
        "[INFO] Found matching QPUs:",
        [
            (
                _solver_name(solver),
                _solver_qubits(solver),
            )
            for solver in solver_records
        ],
    )
    

    if preferred_solver_name is not None:
        print(f"[INFO] Preferred solver: {preferred_solver_name} in solver list\n") if preferred_solver_name in [_solver_name(s) for s in solver_records] else print(f"[INFO] Preferred solver: {preferred_solver_name} not found in solver list\n")
        solver_records.sort(
            key=lambda solver: (
                _solver_name(solver)
                != preferred_solver_name,
                _solver_qubits(solver),
                _solver_load(solver),
            )
        )

    for solver_record in solver_records:
        solver_name = _solver_name(
            solver_record
        )

        print(
            "[INFO] Checking stored mapping on:",
            solver_name,
        )

        sampler = DWaveSampler(
            solver=solver_name,
            failover=False,
        )

        try:
            valid = mapping_is_native(
                logical_nodes,
                logical_edges,
                logical_to_physical,
                sampler,
            )

            metadata = {
                "name": solver_name,
                "graph_id": (
                    sampler.properties.get(
                        "graph_id"
                    )
                ),
                "topology": (
                    sampler.properties.get(
                        "topology"
                    )
                ),
                "num_active_qubits": len(
                    sampler.nodelist
                ),
            }
        finally:
            sampler.close()

        if valid:
            print(
                "[INFO] Stored mapping is native "
                f"on {solver_name!r}"
            )
            return metadata

        print(
            "[INFO] Stored mapping is not native "
            f"on {solver_name!r}"
        )

    return None


def list_same_topology_solvers(
    topology_type: str,
    minimum_active_qubits: int,
) -> list[dict]:
    """List same-topology QPUs, smallest adequate working graph first."""
    solvers = _ordered_qpu_solvers(
        topology__type=topology_type,
        num_active_qubits__gte=minimum_active_qubits,
    )
    return [_solver_summary(solver) for solver in solvers]


def mapping_is_native(
    logical_nodes: set[int],
    logical_edges: set[tuple[int, int]],
    logical_to_physical: Mapping[int, Hashable],
    sampler,
) -> bool:
    """Return whether a mapping is complete, injective, and edge preserving."""
    if set(logical_to_physical) != logical_nodes:
        return False
    physical_nodes = list(logical_to_physical.values())
    if len(set(physical_nodes)) != len(physical_nodes):
        return False
    if not set(physical_nodes).issubset(set(sampler.nodelist)):
        return False
    active_edges = {frozenset(edge) for edge in sampler.edgelist}
    return all(
        frozenset((logical_to_physical[u], logical_to_physical[v])) in active_edges
        for u, v in logical_edges
    )


def find_native_remapping(
    logical_nodes: set[int],
    logical_edges: set[tuple[int, int]],
    sampler,
    attempts: int = 16,
) -> dict[int, Hashable]:
    """Find a chain-free native mapping on the selected QPU.

    minorminer receives NetworkX graphs, as required by its API. A candidate is
    accepted only when every logical variable maps to exactly one physical
    qubit, so no minor embedding is introduced.
    """
    try:
        import minorminer
    except ImportError as exc:
        raise RuntimeError("minorminer is required for native remapping") from exc

    if attempts <= 0:
        raise ValueError("attempts must be positive")

    source_graph = nx.Graph()
    source_graph.add_nodes_from(logical_nodes)
    source_graph.add_edges_from(logical_edges)

    target_graph = nx.Graph()
    target_graph.add_nodes_from(sampler.nodelist)
    target_graph.add_edges_from(sampler.edgelist)

    if source_graph.number_of_nodes() > target_graph.number_of_nodes():
        raise RuntimeError(
            "The logical graph has more nodes than the selected QPU working "
            f"graph: {source_graph.number_of_nodes()} > "
            f"{target_graph.number_of_nodes()}"
        )

    chain_embeddings_found = 0
    incomplete_embeddings = 0

    for random_seed in range(attempts):
        candidate = minorminer.find_embedding(
            source_graph,
            target_graph,
            random_seed=random_seed,
            max_no_improvement=20,
            chainlength_patience=20,
            tries=1,
        )

        if not candidate or set(candidate) != logical_nodes:
            incomplete_embeddings += 1
            continue

        if any(len(chain) != 1 for chain in candidate.values()):
            chain_embeddings_found += 1
            continue

        mapping = {
            int(logical): chain[0]
            for logical, chain in candidate.items()
        }
        if mapping_is_native(
            logical_nodes,
            logical_edges,
            mapping,
            sampler,
        ):
            return mapping

        incomplete_embeddings += 1

    raise RuntimeError(
        "No chain-free native remapping was found on solver "
        f"{sampler.solver.name!r} after {attempts} attempts. "
        "Complete embeddings requiring chains: "
        f"{chain_embeddings_found}; incomplete or missing embeddings: "
        f"{incomplete_embeddings}."
    )


def find_solver_and_native_remapping(
    topology_type: str,
    logical_nodes: set[int],
    logical_edges: set[tuple[int, int]],
):
    """Try same-topology QPUs in increasing active-qubit-count order."""
    try:
        from dwave.system import DWaveSampler
    except ImportError as exc:
        raise RuntimeError("dwave-system is required for QPU access") from exc

    failures: list[str] = []
    candidates = list_same_topology_solvers(topology_type, len(logical_nodes))
    for metadata in candidates:
        sampler = DWaveSampler(solver=metadata["name"], failover=False)
        try:
            mapping = find_native_remapping(logical_nodes, logical_edges, sampler)
            return sampler, mapping, metadata
        except RuntimeError as exc:
            failures.append(f"{metadata['name']}: {exc}")
            sampler.close()

    detail = "; ".join(failures) if failures else "no matching online QPU"
    raise RuntimeError(
        "No same-topology QPU admitted a chain-free native remapping: " + detail
    )
