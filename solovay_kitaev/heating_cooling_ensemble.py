"""
Exact weighted ensemble reconstruction for deterministic heating/cooling sequences.
"""

from itertools import product
from pathlib import Path

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from TFG.core.channels import damping_parameters
from TFG.core.config import DEFAULT_CONFIG
from TFG.solovay_kitaev.circuits import qe_cooling_circuit_flagged, qe_heating_circuit_flagged
from TFG.solovay_kitaev.ensemble import (
    build_exact_ensemble_result,
    export_qasm2_sequences,
    mix_sequence_results,
    prepare_sequence_circuits,
    run_sequence_circuits,
)

MODULE_DIR = Path(__file__).resolve().parent


def build_hc_sequence_circuit(sequence, damp_probability):
    """
    Build the final circuit for one deterministic heating/cooling sequence.

    Args:
        sequence: string over {"H", "C"}
        damp_probability: branch parameter

    Returns:
        circuit that starts from |0> and measures the system after all branches
    """
    q = QuantumRegister(2, "q")
    flag = ClassicalRegister(1, "flag")
    out = ClassicalRegister(1, "out")

    circuit = QuantumCircuit(q, flag, out)
    qc_heating = qe_heating_circuit_flagged(damp_probability, q, flag)
    qc_cooling = qe_cooling_circuit_flagged(damp_probability, q, flag)

    for branch in sequence:
        if branch == "H":
            circuit.compose(qc_heating, inplace=True)
        elif branch == "C":
            circuit.compose(qc_cooling, inplace=True)
        else:
            raise ValueError(f"Unsupported branch '{branch}'.")

    circuit.measure(q[0], out[0])
    return circuit


def enumerate_hc_sequences(n_steps):
    """
    Enumerate all heating/cooling words of length n_steps.
    """
    return ["".join(sequence) for sequence in product(("C", "H"), repeat=int(n_steps))]


def sequence_probability(sequence, n_be):
    """
    Probability of a heating/cooling sequence under the stochastic branch rule.
    """
    count_cooling = sequence.count("C")
    count_heating = len(sequence) - count_cooling
    return (n_be ** count_cooling) * ((1.0 - n_be) ** count_heating)


def solovay_kitaev_HC_ensemble(
    backend,
    shots=4096,
    qasm_export=False,
    qasm_output_path=None,
    config=DEFAULT_CONFIG,
):
    """
    Build, execute, and mix all final heating/cooling circuits for fixed steps.

    Args:
        backend: Qiskit backend
        shots: number of shots per sequence circuit
        qasm_export: whether to export raw sequence circuits to OpenQASM 2.0
        qasm_output_path: optional text file path for OpenQASM 2.0 export

    Returns:
        dictionary with per-sequence final states and the weighted mixed state
    """
    steps = int(config.n_steps)
    time_step = 10 ** config.time_step_exponent
    damp_probability, n_be = damping_parameters(time_step, config=config)
    sequences = enumerate_hc_sequences(steps)
    raw_circuits = [build_hc_sequence_circuit(sequence, damp_probability) for sequence in sequences]
    if qasm_export:
        if qasm_output_path is None:
            qasm_output_path = MODULE_DIR / "sk_hc_exact_qasm2.txt"
        qasm_output_path = export_qasm2_sequences(raw_circuits, sequences, qasm_output_path)

    executable_circuits, timing_per_circuit = prepare_sequence_circuits(
        raw_circuits,
        backend,
        shots,
        label="SK heating/cooling exact sequence",
    )
    results = run_sequence_circuits(executable_circuits, backend, shots)
    mixed_state, sequence_data = mix_sequence_results(
        sequences,
        executable_circuits,
        results,
        probability_fn=lambda sequence: sequence_probability(sequence, n_be),
        config=config,
    )

    return build_exact_ensemble_result(
        backend=backend,
        mixed_state=mixed_state,
        sequence_data=sequence_data,
        qasm_output_path=qasm_output_path,
        timing_per_circuit=timing_per_circuit,
        config=config,
    )
