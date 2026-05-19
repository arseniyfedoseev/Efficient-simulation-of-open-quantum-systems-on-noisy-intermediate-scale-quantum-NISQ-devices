"""
Backend preparation and sampling helpers for Stinespring circuits.
"""

from qiskit import transpile

from TFG.core.circuit_timing import describe_circuit
from TFG.pipeline.sampling import run_executable_counts, diagonal_density_matrix_from_counts
from TFG.stinespring.circuits import build_measurement_circuit


def prepare_measurement_circuit(backend, unitary_circuit, input_state):
    """
    Transpile the Stinespring measurement circuit for a backend.

    Args:
        backend: Qiskit backend
        unitary_circuit: three-qubit circuit implementing the Stinespring unitary
        input_state: either 0 or 1 for the computational-basis system input

    Returns:
        tuple of (transpiled circuit, circuit metrics)
    """
    measured_circuit = build_measurement_circuit(unitary_circuit, input_state)
    executable_circuit = transpile(
        measured_circuit,
        backend=backend,
        optimization_level=0,
        unitary_synthesis_method="aqc",
    )
    circuit_metrics = describe_circuit(executable_circuit)
    circuit_metrics["prep_method"] = "stinespring_aqc_transpile"
    circuit_metrics["is_executable"] = True
    return executable_circuit, circuit_metrics


def sample_output_state(backend, unitary_circuit, shots, input_state):
    """
    Sample the reduced output state for one computational-basis system input.

    Args:
        backend: Qiskit backend
        unitary_circuit: three-qubit circuit implementing the Stinespring unitary
        shots: number of measurement shots
        input_state: either 0 or 1 for the computational-basis system input

    Returns:
        tuple of (diagonal output density matrix, transpiled measurement circuit)
    """
    sampled_state, executable_circuit, _ = sample_output_state_with_circuit_metrics(
        backend,
        unitary_circuit,
        shots,
        input_state,
    )
    return sampled_state, executable_circuit


def sample_output_state_with_circuit_metrics(backend, unitary_circuit, shots, input_state):
    """
    Sample one computational-basis input and keep the prepared-circuit metrics.

    Args:
        backend: Qiskit backend
        unitary_circuit: three-qubit circuit implementing the Stinespring unitary
        shots: number of measurement shots
        input_state: either 0 or 1 for the computational-basis system input

    Returns:
        tuple of (diagonal output density matrix, transpiled circuit, circuit metrics)
    """
    counts, executable_circuit, circuit_metrics = sample_output_counts_with_circuit_metrics(
        backend,
        unitary_circuit,
        shots,
        input_state,
    )
    return diagonal_density_matrix_from_counts(counts), executable_circuit, circuit_metrics


def sample_output_counts(backend, unitary_circuit, shots, input_state):
    """
    Sample output counts for one computational-basis system input.

    Args:
        backend: Qiskit backend
        unitary_circuit: three-qubit circuit implementing the Stinespring unitary
        shots: number of measurement shots
        input_state: either 0 or 1 for the computational-basis system input

    Returns:
        tuple of (counts dictionary, transpiled measurement circuit)
    """
    counts, executable_circuit, _ = sample_output_counts_with_circuit_metrics(
        backend,
        unitary_circuit,
        shots,
        input_state,
    )
    return counts, executable_circuit


def sample_output_counts_with_circuit_metrics(backend, unitary_circuit, shots, input_state):
    """
    Sample output counts and return the prepared-circuit metrics as well.

    Args:
        backend: Qiskit backend
        unitary_circuit: three-qubit circuit implementing the Stinespring unitary
        shots: number of measurement shots
        input_state: either 0 or 1 for the computational-basis system input

    Returns:
        tuple of (counts dictionary, transpiled measurement circuit, circuit metrics)
    """
    executable_circuit, circuit_metrics = prepare_measurement_circuit(
        backend,
        unitary_circuit,
        input_state,
    )
    counts = run_executable_counts(backend, executable_circuit, shots)
    return counts, executable_circuit, circuit_metrics
