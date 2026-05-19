"""
Analytical helpers for constructing thermalization channels from the master equation.
"""

import numpy as np
from scipy.linalg import expm

from TFG.core.config import DEFAULT_CONFIG
from TFG.core.operators import commutator, normalized_sigma_basis, tau_basis
from TFG.core.thermal import hamiltonian, n_distribution


def master_equation_operator(density_matrix, config=DEFAULT_CONFIG):
    """
    Evaluate the thermalization operator $Lambda[rho]$ on a single-qubit density matrix.

    Args:
        density_matrix: input density operator

    Returns:
        generator action applied to density_matrix
    """
    n = n_distribution(config=config)
    generator_coefficients = 0.25 * config.gamma * np.array(
        [
            [0, 0, 0, 0],
            [0, 2 * n + 1, -1j, 0],
            [0, 1j, 2 * n + 1, 0],
            [0, 0, 0, 0],
        ],
        dtype=complex,
    )

    master_eq = -1j * commutator(hamiltonian(config), density_matrix)
    for i in range(4):
        for j in range(4):
            master_eq += generator_coefficients[i, j] * 0.5 * (
                commutator(normalized_sigma_basis[i], density_matrix @ normalized_sigma_basis[j])
                + commutator(normalized_sigma_basis[i] @ density_matrix, normalized_sigma_basis[j])
            )

    return master_eq


def liouvillian_matrix(config=DEFAULT_CONFIG):
    """
    Construct the Liouvillian in the normalized Pauli basis.
    """
    liouvillian = np.zeros((4, 4), dtype=complex)
    for row in range(4):
        for col in range(4):
            liouvillian[row, col] = np.trace(
                normalized_sigma_basis[row]
                @ master_equation_operator(normalized_sigma_basis[col], config=config)
            )
    return liouvillian


def discrete_propagator(liouvillian, t):
    """
    Build the first-order Taylor expansion of the propagator F = I + L t.
    """
    return np.eye(4, dtype=complex) + liouvillian * t


def continuous_propagator(liouvillian, t):
    """
    Build the exact continuous propagator F = exp(L t).
    """
    return expm(liouvillian * t)

def choi_matrix(propagator):
    """
    Construct the Choi matrix associated with a superoperator.
    """
    choi_matrix = np.zeros((4, 4), dtype=complex)
    for a in range(4):
        for b in range(4):
            entry = 0.0
            for r in range(4):
                for s in range(4):
                    entry += propagator[s, r] * np.trace(
                        normalized_sigma_basis[r]
                        @ tau_basis[a].T
                        @ normalized_sigma_basis[s]
                        @ tau_basis[b]
                    )
            choi_matrix[a, b] = entry
    return choi_matrix


def kraus_creation(choi):
    """
    Extract Kraus operators from a Choi matrix via eigendecomposition.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(choi)
    eigenvalues[np.abs(eigenvalues) < 1e-15] = 0
    eigenvectors[np.abs(eigenvectors) < 1e-15] = 0

    kraus_operators = []
    for index in range(4):
        vector = np.sqrt(eigenvalues[index]) * eigenvectors[:, index]
        operator = np.zeros((2, 2), dtype=complex)
        for basis_index in range(4):
            operator += vector[basis_index] * tau_basis[basis_index]
        kraus_operators.append(operator)

    return np.array(kraus_operators)
