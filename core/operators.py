"""
Pauli operator basis used to represent qubit channels.
The normalized basis satisfies Tr(sigma_i^dagger sigma_j) = delta_ij.
"""

import numpy as np
from scipy.linalg import sqrtm


sigma_0 = np.eye(2, dtype=complex)
sigma_1 = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_3 = np.array([[1, 0], [0, -1]], dtype=complex)
sigma_basis = np.array([sigma_0, sigma_1, sigma_2, sigma_3])
normalized_sigma_basis = (1 / np.sqrt(2)) * sigma_basis


def computational_operator_basis():
    """
    Construct the operator basis |i><j| from the computational eigenbasis.

    Returns:
        Array of four 2x2 matrices ordered as |0><0|, |0><1|,
        |1><0|, and |1><1|.
    """
    state_basis = np.array(([[1], [0]], [[0], [1]]), dtype=complex)
    tau_basis = np.zeros((4, 2, 2), dtype=complex)
    step = 0
    for i in range(2):
        for j in range(2):
            tau_basis[step] = state_basis[i] @ state_basis[j].conj().T
            step += 1
    return tau_basis


tau_basis = computational_operator_basis()


def commutator(a, b):
    """
    Calculates the commutator of two matrices.

    Args:
        a, b: quadratic matrices shape(m x m).

    Returns:
        Matrix commutator [a, b] = ab - ba.
    """
    return a @ b - b @ a


def trace_distance(a, b):
    """
    Calculates the trace distance between two matrices.

    Args:
        a, b: quadratic matrices shape(m x m).

    Returns:
        Trace distance.
    """
    return 0.5 * np.trace(sqrtm((a - b).T.conj() @ (a - b)))
