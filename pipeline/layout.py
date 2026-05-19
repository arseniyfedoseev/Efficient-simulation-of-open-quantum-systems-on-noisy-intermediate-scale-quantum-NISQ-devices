"""
Qubit layout and basis-state conventions for the project.

The three-qubit circuit uses q0 and q1 as environment qubits and q2 as the
system qubit. Qiskit labels basis states as |q2 q1 q0>, so exact density-matrix
simulations assemble the joint state as rho_system tensor rho_environment to
match the unitary matrix used by the circuit.
"""

import numpy as np


GROUND_STATE = np.array([[1, 0], [0, 0]], dtype=complex)
EXCITED_STATE = np.array([[0, 0], [0, 1]], dtype=complex)
ENVIRONMENT_STATE = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)
SYSTEM_QUBIT = 2
ENVIRONMENT_QUBITS = (0, 1)

