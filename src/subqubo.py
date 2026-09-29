
from __future__ import annotations
import numpy as np


def symmetric_matrix_to_qubo(
    matrix: np.ndarray,
) -> tuple[
    dict[int, float],
    dict[tuple[int, int], float],
]:
    """Convert a symmetric QUBO matrix into canonical QUBO coefficients.

    The input matrix follows the convention:

        E(x) = x.T @ matrix @ x + offset

    Linear biases are stored on the diagonal. Since the matrix is symmetric,
    an interaction between variables i and j is represented by both
    matrix[i, j] and matrix[j, i]. The canonical quadratic coefficient is
    therefore their sum.

    Parameters
    ----------
    matrix
        Symmetric QUBO matrix with shape (n, n).

    Returns
    -------
    linear
        Dictionary mapping each local variable to its linear bias.

    quadratic
        Dictionary mapping each pair (i, j), with i < j, to its quadratic
        interaction bias.
    """
    Q = np.asarray(matrix, dtype=np.float64)

    if Q.ndim != 2:
        raise ValueError(
            "The QUBO matrix must be two-dimensional."
        )

    if Q.shape[0] != Q.shape[1]:
        raise ValueError(
            f"The QUBO matrix must be square, received shape {Q.shape}."
        )

    if not np.all(np.isfinite(Q)):
        raise ValueError(
            "The QUBO matrix contains non-finite values."
        )

    if not np.allclose(Q, Q.T):
        raise ValueError(
            "The QUBO matrix must be symmetric."
        )

    n = Q.shape[0]

    linear = {
        i: float(Q[i, i])
        for i in range(n)
        if Q[i, i] != 0.0
    }

    quadratic = {
        (i, j): float(Q[i, j] + Q[j, i])
        for i in range(n)
        for j in range(i + 1, n)
        if Q[i, j] + Q[j, i] != 0.0
    }

    return linear, quadratic


def build_conditioned_subqubo(Q,cluster,x0,offset=0.0):
    Q=np.asarray(Q,dtype=np.float64); x0=np.asarray(x0,dtype=np.int8); n=len(Q)
    C=np.asarray(sorted(map(int,cluster)),dtype=int); O=np.setdiff1d(np.arange(n),C); S=Q[np.ix_(C,C)].copy()
    if len(O):
        S[np.diag_indices_from(S)] += 2.0*Q[np.ix_(C,O)]@x0[O]
        local_offset=float(offset+x0[O]@Q[np.ix_(O,O)]@x0[O])
    else: local_offset=float(offset)
    return {'global_variables':C,'matrix':S,'offset':local_offset,'local_to_global':{i:int(v) for i,v in enumerate(C)}}


def build_all_subqubos(Q,clusters,x0,offset=0.0):
    snapshot=np.asarray(x0,dtype=np.int8).copy()
    return [{**build_conditioned_subqubo(Q,c,snapshot,offset),'cluster_id':i} for i,c in enumerate(clusters)]
