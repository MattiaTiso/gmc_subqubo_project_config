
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
