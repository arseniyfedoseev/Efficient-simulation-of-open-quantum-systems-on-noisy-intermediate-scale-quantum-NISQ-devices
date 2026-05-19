import numpy as np

from qiskit_ibm_runtime import SamplerV2

from TFG.core.circuit_timing import prepare_circuit_for_execution

from TFG.pipeline.sampling import counts_from_sampler_pub

from TFG.solovay_kitaev.circuits import build_branch_input_circuits

def counts_to_system_probs(counts, shots):
    """
    Convert measurement counts to output populations of the system qubit.
    Args:
        counts: measurement-count dictionary
        shots: total number of shots represented by counts
    Returns:
        array [p0, p1] of system output populations
    """
    p0 = 0
    p1 = 0
    for bitstring, count in counts.items():
        bitstring = bitstring.replace(" ", "")
        system_bit = int(bitstring[0])
        if system_bit == 0:
            p0 += count
        else:
            p1 += count
    return np.array([p0 / shots, p1 / shots], dtype=float)
def run_branch_on_basis_states(backend, qc_branch, shots=4096):
    """
    Sample a branch circuit on both computational-basis inputs.
    Args:
        backend: Qiskit backend
        qc_branch: branch circuit
        shots: number of shots per input state
    Returns:
        tuple of output-population vectors for inputs |0> and |1>
    """
    qc0, qc1 = build_branch_input_circuits(qc_branch)
    executable_0, metrics_0 = prepare_circuit_for_execution(
        qc0,
        backend,
        optimization_level=1,
        allow_raw_fallback=False,
    )
    executable_1, metrics_1 = prepare_circuit_for_execution(
        qc1,
        backend,
        optimization_level=1,
        allow_raw_fallback=False,
    )
    if not metrics_0["is_executable"] or not metrics_1["is_executable"]:
        raise RuntimeError(
            f"SK branch circuit is not ISA-compatible for backend {backend.name}."
        )
    sampler = SamplerV2(mode=backend)
    result = sampler.run([executable_0, executable_1], shots=shots).result()
    counts_0 = counts_from_sampler_pub(result[0], executable_0, register_name="c")
    counts_1 = counts_from_sampler_pub(result[1], executable_1, register_name="c")
    return counts_to_system_probs(counts_0, shots), counts_to_system_probs(counts_1, shots)
