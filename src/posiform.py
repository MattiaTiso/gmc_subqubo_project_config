
from __future__ import annotations
import networkx as nx
import numpy as np


def literal_node(variable, value): return 2 * variable + value


def sat_with_forces(n, clauses, forces=()):
    graph = nx.DiGraph(); graph.add_nodes_from(range(2*n))
    for i,j,fi,fj in clauses:
        ai,aj = literal_node(i,1-fi), literal_node(j,1-fj)
        graph.add_edge(ai ^ 1, aj); graph.add_edge(aj ^ 1, ai)
    for i,value in forces:
        a=literal_node(i,value); graph.add_edge(a ^ 1,a)
    comp={node:cid for cid,nodes in enumerate(nx.strongly_connected_components(graph)) for node in nodes}
    return all(comp[2*i] != comp[2*i+1] for i in range(n))


def planted_is_unique(clauses, planted):
    return all(not sat_with_forces(len(planted),clauses,[(i,1-int(planted[i]))]) for i in range(len(planted)))


def generate_unique_clauses(
    graph: nx.Graph,
    planted: np.ndarray,
    seed: int,
    check_interval: int = 100,
    verbose: bool = True,
):
    """Generate non-duplicate planted clauses until the optimum is unique.

    All admissible planted clauses are generated in advance and shuffled.
    Clauses are then added without replacement. Uniqueness is checked only
    after a batch of clauses, avoiding the expensive check after every clause.
    """
    import time

    n = len(planted)

    if set(graph.nodes) != set(range(n)):
        raise ValueError(
            "Logical graph nodes must be exactly 0,...,n-1."
        )

    if n <= 1:
        raise ValueError(
            "At least two variables are required."
        )

    if not nx.is_connected(graph):
        raise ValueError(
            "The logical graph must be connected."
        )

    if check_interval <= 0:
        raise ValueError(
            "check_interval must be positive."
        )

    edges = list(graph.edges)

    if not edges:
        raise ValueError(
            "The logical graph has no edges."
        )

    # For every edge, three of the four possible assignments can be
    # forbidden without excluding the planted assignment.
    candidates = []

    for i, j in edges:
        planted_pair = (
            int(planted[i]),
            int(planted[j]),
        )

        for forbidden_i, forbidden_j in (
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        ):
            forbidden_pair = (
                forbidden_i,
                forbidden_j,
            )

            if forbidden_pair != planted_pair:
                candidates.append(
                    (
                        int(i),
                        int(j),
                        forbidden_i,
                        forbidden_j,
                    )
                )

    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)

    clauses = []
    start = time.perf_counter()

    if verbose:
        print(
            f"Generating planted clauses: "
            f"n={n}, edges={len(edges)}, "
            f"unique candidates={len(candidates)}"
        )

    for candidate_index, clause in enumerate(
        candidates,
        start=1,
    ):
        clauses.append(clause)

        should_check = (
            candidate_index % check_interval == 0
            or candidate_index == len(candidates)
        )

        if not should_check:
            continue

        elapsed = time.perf_counter() - start

        if verbose:
            print(
                f"  clauses={len(clauses)}/"
                f"{len(candidates)}, "
                f"elapsed={elapsed:.2f} s"
            )

        if planted_is_unique(
            clauses,
            planted,
        ):
            if verbose:
                print(
                    f"Unique planted solution obtained "
                    f"with {len(clauses)} clauses "
                    f"in {elapsed:.2f} s."
                )

            return clauses

    raise RuntimeError(
        "The planted solution did not become unique even after "
        "using all available non-duplicate planted clauses."
    )

def clauses_to_qubo(n,clauses):
    linear={i:0 for i in range(n)}; quadratic={}; offset=0
    for i,j,fi,fj in clauses:
        ai,bi=(1,-1) if fi==0 else (0,1); aj,bj=(1,-1) if fj==0 else (0,1)
        offset += ai*aj; linear[i]+=bi*aj; linear[j]+=ai*bj
        edge=(min(i,j),max(i,j)); quadratic[edge]=quadratic.get(edge,0)+bi*bj
    return ({i:b for i,b in linear.items() if b},{e:b for e,b in quadratic.items() if b},offset)


def qubo_to_symmetric_matrix(linear,quadratic,n):
    Q=np.zeros((n,n),dtype=np.float64)
    for i,b in linear.items(): Q[i,i]+=float(b)
    for (i,j),b in quadratic.items():
        if i==j: Q[i,i]+=float(b)
        else: Q[i,j]+=0.5*float(b); Q[j,i]+=0.5*float(b)
    return Q


def generate_posiform(graph,seed):
    n=graph.number_of_nodes(); planted=np.random.default_rng(seed).integers(0,2,n,dtype=np.int8)
    clauses=generate_unique_clauses(graph,planted,seed); linear,quadratic,offset=clauses_to_qubo(n,clauses)
    Q=qubo_to_symmetric_matrix(linear,quadratic,n)
    if not np.isclose(planted@Q@planted+offset,0): raise RuntimeError('Invalid planted energy')
    return {'Q':Q,'planted':planted,'linear':linear,'quadratic':quadratic,'offset':offset,'clauses':clauses}

def qubo_density(
    matrix: np.ndarray,
    tolerance: float = 0.0,
) -> dict:
    """Return density statistics for a symmetric QUBO matrix."""

    Q = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(
            "QUBO matrix must be square"
        )

    if not np.allclose(Q, Q.T):
        raise ValueError(
            "QUBO matrix must be symmetric"
        )

    if tolerance < 0:
        raise ValueError(
            "tolerance must be nonnegative"
        )

    n = Q.shape[0]

    nonzero_mask = np.abs(Q) > tolerance

    nonzero_entries = int(
        np.count_nonzero(nonzero_mask)
    )

    total_entries = int(n * n)

    nonzero_diagonal = int(
        np.count_nonzero(
            np.diag(nonzero_mask)
        )
    )

    upper_interactions = np.triu(
        nonzero_mask,
        k=1,
    )

    nonzero_interactions = int(
        np.count_nonzero(
            upper_interactions
        )
    )

    possible_interactions = int(
        n * (n - 1) // 2
    )

    return {
        "definition": (
            "matrix_density = nnz(Q) / n^2, "
            "including diagonal"
        ),
        "tolerance": float(tolerance),

        "matrix_density": (
            nonzero_entries / total_entries
            if total_entries
            else 0.0
        ),

        "nonzero_entries": nonzero_entries,
        "total_entries": total_entries,

        "nonzero_diagonal_entries":
            nonzero_diagonal,

        "interaction_density": (
            nonzero_interactions
            / possible_interactions
            if possible_interactions
            else 0.0
        ),

        "nonzero_interactions":
            nonzero_interactions,

        "possible_interactions":
            possible_interactions,
    }