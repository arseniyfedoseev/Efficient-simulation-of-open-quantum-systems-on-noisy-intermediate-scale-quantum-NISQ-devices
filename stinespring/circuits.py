"""Circuit builders for Stinespring unitary execution and system measurement."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from pipeline.layout import SYSTEM_QUBIT


def build_unitary_circuit(unitary):
    """Build a three-qubit circuit that applies the given 8x8 unitary."""
    circuit = QuantumCircuit(3)
    circuit.append(UnitaryGate(np.asarray(unitary, dtype=complex)), [0, 1, 2])
    return circuit


def build_measurement_circuit(unitary_circuit, input_state):
    """
    Prepare the system input state, apply the unitary circuit, and measure the system qubit.
    Args:
        unitary_circuit: three-qubit circuit implementing the Stinespring unitary
        input_state: either 0 or 1 for the computational-basis system input
    Returns:
        circuit with a single classical bit measuring the system qubit
    """
    measured_circuit = QuantumCircuit(unitary_circuit.num_qubits, 1)
    if input_state == 1:
        measured_circuit.x(SYSTEM_QUBIT)
    measured_circuit.compose(unitary_circuit, inplace=True)
    measured_circuit.measure(SYSTEM_QUBIT, 0)
    return measured_circuit
