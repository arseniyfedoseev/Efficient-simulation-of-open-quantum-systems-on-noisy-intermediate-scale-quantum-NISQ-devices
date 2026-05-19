import numpy as np

from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit

from TFG.core.circuit_timing import prepare_circuit_for_execution, estimate_circuit_time

from TFG.pipeline.sampling import run_executable_counts, diagonal_density_matrix_from_counts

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


def qe_heating_circuit(damp_probability):
    """
    Build the quasiextreme branch that heats the system.
    Args:
        damp_probability: short-time damping parameter
    Returns:
        two-qubit branch circuit
    """
    return quasiextreme_unitary_circuit(0.0, np.arcsin(np.sqrt(damp_probability)))


def qe_cooling_circuit(damp_probability):
    """
    Build the quasiextreme branch that cools the system.
    Args:
        damp_probability: short-time damping parameter
    Returns:
        two-qubit branch circuit
    """
    return quasiextreme_unitary_circuit(np.arcsin(np.sqrt(damp_probability)), 0.0)
def quasiextreme_unitary_circuit_flagged(alpha, beta, q, flag):
    """
    Build the flagged quasiextreme circuit used in trajectory simulations.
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
def qe_heating_circuit_flagged(damp_probability, q, flag):
    """
    Build the flagged quasiextreme branch that heats the system.
    Args:
        damp_probability: short-time damping parameter
        q: quantum register with system and ancilla qubits
        flag: classical flag register storing the ancilla measurement
    Returns:
        flagged quasiextreme branch circuit
    """
    return quasiextreme_unitary_circuit_flagged(0.0, np.arcsin(np.sqrt(damp_probability)), q, flag)
def qe_cooling_circuit_flagged(damp_probability, q, flag):
    """
    Build the flagged quasiextreme branch that cools the system.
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
def average_prefix_trajectory(circuit_batches, backend, shots):
    """
    Average sampled diagonal states over repeated trajectory realizations.
    Args:
        circuit_batches: iterable of lists of prefix circuits
        backend: Qiskit backend
        shots: number of shots per circuit
    Returns:
        tuple of (averaged states, timing list, circuit metrics list)
    """
    circuit_batches = list(circuit_batches)
    if not circuit_batches:
        return [], [], [], []
    n_steps = len(circuit_batches[0])
    averaged_states = [np.zeros((2, 2), dtype=complex) for _ in range(n_steps)]
    trajectory_states = []
    timing_per_circuit = []
    circuit_metrics_per_circuit = []
    for circuits in circuit_batches:
        current_trajectory_states = []
        for index, circuit in enumerate(circuits):
            executable_circuit, circuit_metrics = prepare_circuit_for_execution(
                circuit,
                backend,
                optimization_level=1,
                allow_raw_fallback=False,
            )
            if not circuit_metrics["is_executable"]:
                raise RuntimeError(
                    f"SK trajectory circuit is not ISA-compatible for backend {backend.name}. "
                    f"Preparation method: {circuit_metrics['prep_method']}."
                )
            timing_per_circuit.append(estimate_circuit_time(executable_circuit, backend, shots=shots))
            circuit_metrics_per_circuit.append(circuit_metrics)
            counts = run_executable_counts(backend, executable_circuit, shots, register_name="out")
            sampled_state = diagonal_density_matrix_from_counts(counts)
            current_trajectory_states.append(sampled_state)
            averaged_states[index] += sampled_state
        trajectory_states.append(current_trajectory_states)
    normalization = float(len(circuit_batches))
    averaged_states = [state / normalization for state in averaged_states]
    return averaged_states, trajectory_states, timing_per_circuit, circuit_metrics_per_circuit
