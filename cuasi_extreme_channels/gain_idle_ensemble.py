"""Exact weighted ensemble reconstruction for deterministic gain/idle sequences."""

from itertools import product
from pathlib import Path
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from core.channels import damping_parameters
from core.config import DEFAULT_CONFIG
from cuasi_extreme_channels.circuits import qe_gain_circuit_flagged
from cuasi_extreme_channels.ensemble import (
    build_exact_ensemble_result,
    export_qasm2_sequences,
    mix_sequence_results,
    prepare_sequence_circuits,
    run_sequence_circuits,
)

MODULE_DIR = Path(__file__).resolve().parent


def build_gain_idle_sequence_circuit(sequence, damp_probability, backend):
    """
    Build the final circuit for one deterministic gain/idle sequence.
    Args:
        sequence: string over {"G", "I"}
        damp_probability: branch parameter
        backend: backend used to derive idle duration from T1
    Returns:
        circuit that starts from |0> and measures the system after all branches
    """
    q = QuantumRegister(2, "q")
    flag = ClassicalRegister(1, "flag")
    out = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(q, flag, out)
    qc_gain = qe_gain_circuit_flagged(damp_probability, q, flag)
    if damp_probability >= 1.0:
        raise ValueError(
            "Gain/idle branch requires damp_probability < 1 to compute "
            "idle_time = -T1 * log(1 - damp_probability). Reduce gamma, dt, or temperature."
        )
    try:
        t1 = backend.qubit_properties(0).t1
    except NotImplementedError as error:
        raise RuntimeError(
            f"Backend {backend.name} does not expose T1, so the idle branch cannot be calibrated."
        ) from error
    idle_time = -t1 * np.log(1 - damp_probability)
    for branch in sequence:
        if branch == "G":
            circuit.compose(qc_gain, inplace=True)
        elif branch == "I":
            circuit.delay(idle_time, q[0], unit="s")
        else:
            raise ValueError(f"Unsupported branch '{branch}'.")
    circuit.measure(q[0], out[0])
    return circuit


def enumerate_gain_idle_sequences(n_steps):
    """Enumerate all gain/idle words of length n_steps."""
    return ["".join(sequence) for sequence in product(("I", "G"), repeat=int(n_steps))]


def sequence_probability_gain_idle(sequence, n_be):
    """Probability of a gain/idle sequence under the branch weights."""
    count_idle = sequence.count("I")
    count_gain = len(sequence) - count_idle
    return (n_be ** count_idle) * ((1.0 - n_be) ** count_gain)


def gain_idle_ensemble(
    backend,
    shots=4096,
    qasm_export=False,
    qasm_output_path=None,
    config=DEFAULT_CONFIG,
):
    """
    Build, execute, and mix all final gain/idle circuits for fixed steps.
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
    sequences = enumerate_gain_idle_sequences(steps)
    raw_circuits = [build_gain_idle_sequence_circuit(sequence, damp_probability, backend) for sequence in sequences]
    if qasm_export:
        if qasm_output_path is None:
            qasm_output_path = MODULE_DIR / "ce_gain_idle_exact_qasm2.txt"
        qasm_output_path = export_qasm2_sequences(raw_circuits, sequences, qasm_output_path)
    executable_circuits, timing_per_circuit = prepare_sequence_circuits(
        raw_circuits,
        backend,
        shots,
        label="CE gain/idle exact sequence",
    )
    results = run_sequence_circuits(executable_circuits, backend, shots)
    mixed_state, sequence_data = mix_sequence_results(
        sequences,
        executable_circuits,
        results,
        probability_fn=lambda sequence: sequence_probability_gain_idle(sequence, n_be),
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
