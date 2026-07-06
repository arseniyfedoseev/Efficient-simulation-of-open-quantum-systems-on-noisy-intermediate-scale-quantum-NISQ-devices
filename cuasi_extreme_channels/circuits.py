import numpy as np
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit


def quasiextreme_unitary_circuit(alpha, beta, measure_system=True):
    """
    Build the two-qubit quasiextreme branch circuit.
    Args:
        alpha: branch parameter
        beta: branch parameter
        measure_system: whether to measure the system qubit
    Returns:
        two-qubit circuit implementing one quasiextreme branch
    """
    theta1 = 0.5 * (beta - alpha + np.pi / 2)
    theta2 = 0.5 * (beta + alpha - np.pi / 2)
    q = QuantumRegister(2, "q")
    c = ClassicalRegister(2 if measure_system else 1, "c")
    circuit = QuantumCircuit(q, c)
    system = 0
    ancilla = 1
    circuit.ry(2 * theta1, ancilla)
    circuit.cx(system, ancilla)
    circuit.ry(2 * theta2, ancilla)
    circuit.measure(ancilla, c[0])
    with circuit.if_test((c[0], 1)):
        circuit.x(system)
    if measure_system:
        circuit.measure(system, c[1])
    return circuit


def qe_gain_circuit(damp_probability):
    """
    Build the quasiextreme gain branch.
    Args:
        damp_probability: short-time damping parameter
    Returns:
        two-qubit branch circuit
    """
    return quasiextreme_unitary_circuit(0.0, np.arcsin(np.sqrt(damp_probability)))


def qe_damp_circuit(damp_probability):
    """
    Build the quasiextreme damping branch.
    Args:
        damp_probability: short-time damping parameter
    Returns:
        two-qubit branch circuit
    """
    return quasiextreme_unitary_circuit(np.arcsin(np.sqrt(damp_probability)), 0.0)


def quasiextreme_unitary_circuit_flagged(alpha, beta, q, flag):
    """
    Build a flagged quasiextreme branch circuit.
    Args:
        alpha: branch parameter
        beta: branch parameter
        q: quantum register with system and ancilla qubits
        flag: classical flag register storing the ancilla measurement
    Returns:
        flagged quasiextreme branch circuit
    """
    theta1 = 0.5 * (beta - alpha + np.pi / 2)
    theta2 = 0.5 * (beta + alpha - np.pi / 2)
    circuit = QuantumCircuit(q, flag)
    system = q[0]
    ancilla = q[1]
    circuit.ry(2 * theta1, ancilla)
    circuit.cx(system, ancilla)
    circuit.ry(2 * theta2, ancilla)
    circuit.measure(ancilla, flag[0])
    with circuit.if_test((flag, 1)):
        circuit.x(system)
    circuit.reset(ancilla)
    return circuit


def qe_gain_circuit_flagged(damp_probability, q, flag):
    """
    Build the flagged quasiextreme gain branch.
    Args:
        damp_probability: short-time damping parameter
        q: quantum register with system and ancilla qubits
        flag: classical flag register storing the ancilla measurement
    Returns:
        flagged quasiextreme branch circuit
    """
    return quasiextreme_unitary_circuit_flagged(0.0, np.arcsin(np.sqrt(damp_probability)), q, flag)


def qe_damp_circuit_flagged(damp_probability, q, flag):
    """
    Build the flagged quasiextreme damping branch.
    Args:
        damp_probability: short-time damping parameter
        q: quantum register with system and ancilla qubits
        flag: classical flag register storing the ancilla measurement
    Returns:
        flagged quasiextreme branch circuit
    """
    return quasiextreme_unitary_circuit_flagged(np.arcsin(np.sqrt(damp_probability)), 0.0, q, flag)


def build_branch_input_circuits(qc_branch):
    """
    Build branch circuits for the computational-basis inputs |0> and |1>.
    Args:
        qc_branch: branch circuit acting on system and ancilla qubits
    Returns:
        tuple (qc0, qc1) for inputs |0> and |1>
    """
    qc0 = QuantumCircuit(2, 2)
    qc0.compose(qc_branch, inplace=True)
    qc1 = QuantumCircuit(2, 2)
    qc1.x(0)
    qc1.compose(qc_branch, inplace=True)
    return qc0, qc1

