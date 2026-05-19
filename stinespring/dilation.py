"""
Linear-algebra construction of the Stinespring dilation.

This module contains only matrix-level operations: completing the Stinespring
isometry to a unitary and applying that unitary exactly to obtain the reduced
system state.
"""

import numpy as np
from qiskit.quantum_info import DensityMatrix, partial_trace

from TFG.pipeline.layout import ENVIRONMENT_QUBITS, ENVIRONMENT_STATE


def complete_to_unitary(matrix, fixed_columns, tol=1e-10):
    """
    Complete a square matrix to a unitary while preserving selected columns.

    Args:
        matrix: square matrix whose selected columns are already fixed
        fixed_columns: iterable of column indices to preserve during completion
        tol: numerical tolerance used to reject nearly dependent vectors

    Returns:
        unitary completion of matrix with the selected columns preserved
    """
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")

    dimension = matrix.shape[0]
    fixed_columns = list(dict.fromkeys(fixed_columns))
    if any(column < 0 or column >= dimension for column in fixed_columns):
        raise ValueError("fixed_columns contains an out-of-range index.")

    completed = np.zeros_like(matrix, dtype=complex)
    orthonormal_columns = []

    def orthogonalize(vector):
        candidate = vector.astype(complex, copy=True)
        for basis_vector in orthonormal_columns:
            candidate -= np.vdot(basis_vector, candidate) * basis_vector
        norm = np.linalg.norm(candidate)
        if norm <= tol:
            return None
        return candidate / norm

    for column in fixed_columns:
        candidate = orthogonalize(matrix[:, column])
        if candidate is None:
            raise ValueError("Selected fixed columns are linearly dependent.")
        completed[:, column] = candidate
        orthonormal_columns.append(candidate)

    canonical_basis = np.eye(dimension, dtype=complex)
    for column in range(dimension):
        if column in fixed_columns:
            continue

        candidate = orthogonalize(matrix[:, column])
        if candidate is None:
            for basis_vector in canonical_basis.T:
                candidate = orthogonalize(basis_vector)
                if candidate is not None:
                    break

        if candidate is None:
            raise ValueError("Failed to construct a full unitary completion.")

        completed[:, column] = candidate
        orthonormal_columns.append(candidate)

    completed[np.abs(completed) <= tol] = 0.0
    return np.real_if_close(completed, tol=1000)


def build_stinespring_unitary(kraus_operators):
    """
    Construct the explicit 8x8 Stinespring unitary for four 2x2 Kraus operators.

    Args:
        kraus_operators: array of four Kraus operators with shape (4, 2, 2)

    Returns:
        8x8 unitary matrix acting on two environment qubits and one system qubit
    """
    kraus_operators = np.asarray(kraus_operators, dtype=complex)
    total_dimension = 8
    system_dimension = 2
    stinespring_isometry = np.zeros((total_dimension, system_dimension), dtype=complex)

    for kraus_index in range(4):
        for row in range(2):
            for col in range(2):
                stinespring_isometry[4 * row + kraus_index, col] = (
                    kraus_operators[kraus_index][row, col]
                )

    partial_unitary = np.zeros((total_dimension, total_dimension), dtype=complex)
    fixed_columns = [0, 4]
    partial_unitary[:, fixed_columns[0]] = stinespring_isometry[:, 0]
    partial_unitary[:, fixed_columns[1]] = stinespring_isometry[:, 1]

    return complete_to_unitary(partial_unitary, fixed_columns=fixed_columns)


def exact_output_state(unitary, input_state):
    """
    Apply the Stinespring unitary exactly and trace out the environment.

    Args:
        unitary: 8x8 Stinespring unitary
        input_state: 2x2 system density matrix

    Returns:
        reduced 2x2 system density matrix after the channel action
    """
    joint_state = DensityMatrix(np.kron(np.asarray(input_state, dtype=complex), ENVIRONMENT_STATE))
    output_state = DensityMatrix(unitary @ joint_state.data @ unitary.conj().T)
    return partial_trace(output_state, list(ENVIRONMENT_QUBITS)).data
