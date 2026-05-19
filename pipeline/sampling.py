import numpy as np

from qiskit_ibm_runtime import SamplerV2


def counts_from_sampler_pub(pub_result, circuit, register_name=None):
    """
    Extract counts from a SamplerV2 public result object.

    Args:
        pub_result: single SamplerV2 result entry
        circuit: circuit whose classical register names identify the counts payload
        register_name: optional classical register name to read explicitly

    Returns:
        counts dictionary for the selected classical register
    """
    if register_name is not None:
        if hasattr(pub_result.data, register_name):
            register_data = getattr(pub_result.data, register_name)
            if hasattr(register_data, "get_counts"):
                return register_data.get_counts()
        raise RuntimeError(
            f"Sampler result does not contain counts for classical register '{register_name}'."
        )

    for classical_register in circuit.cregs:
        if hasattr(pub_result.data, classical_register.name):
            register_data = getattr(pub_result.data, classical_register.name)
            if hasattr(register_data, "get_counts"):
                return register_data.get_counts()

    raise RuntimeError("Sampler result does not contain counts for any circuit classical register.")


def diagonal_density_matrix_from_counts(counts):
    """
    Estimate a diagonal single-qubit density matrix from measurement counts.

    Args:
        counts: dictionary of measurement counts keyed by bitstrings

    Returns:
        diagonal density matrix as an array of shape (2, 2)
    """
    total = sum(counts.values())
    if total == 0:
        raise ValueError("Counts are empty.")

    normalized_counts = {}
    for bitstring, count in counts.items():
        key = bitstring.replace(" ", "")
        normalized_counts[key] = normalized_counts.get(key, 0) + count

    p0 = normalized_counts.get("0", 0) / total
    p1 = normalized_counts.get("1", 0) / total

    return np.array(
        [
            [p0, 0.0],
            [0.0, p1],
        ],
        dtype=complex,
    )


def run_executable_counts(backend, executable_circuit, shots, register_name=None):
    """
    Run a transpiled measurement circuit and extract counts.

    Args:
        backend: Qiskit backend
        executable_circuit: transpiled circuit ready for execution
        shots: number of measurement shots
        register_name: optional classical register name to read explicitly

    Returns:
        counts dictionary returned by the sampler
    """
    sampler = SamplerV2(mode=backend)
    result = sampler.run([executable_circuit], shots=shots).result()[0]
    return counts_from_sampler_pub(result, executable_circuit, register_name=register_name)
