"""
Shared helpers for exact weighted Solovay-Kitaev sequence ensembles.
"""

from pathlib import Path

import numpy as np
from qiskit import qasm2
from qiskit_ibm_runtime import SamplerV2

from TFG.core.circuit_timing import estimate_circuit_time, prepare_circuit_for_execution
from TFG.core.config import DEFAULT_CONFIG
from TFG.core.thermal import estimate_temperature
from TFG.pipeline.sampling import counts_from_sampler_pub, diagonal_density_matrix_from_counts


def export_qasm2_sequences(raw_circuits, sequences, output_path):
    """
    Export sequence circuits to a single text file in OpenQASM 2.0 format.
    """
    output_path = Path(output_path)
    blocks = []
    for sequence, circuit in zip(sequences, raw_circuits):
        blocks.append(f"=== sequence: {sequence} ===")
        blocks.append(qasm2.dumps(circuit).strip())
        blocks.append("")
    output_path.write_text("\n".join(blocks), encoding="utf-8")
    return output_path


def prepare_sequence_circuits(raw_circuits, backend, shots, label):
    """
    Prepare sequence circuits for backend execution and estimate circuit timing.
    """
    executable_circuits = []
    timing_per_circuit = []

    for circuit in raw_circuits:
        executable_circuit, metrics = prepare_circuit_for_execution(
            circuit,
            backend,
            optimization_level=1,
            allow_raw_fallback=False,
        )
        if not metrics["is_executable"]:
            raise RuntimeError(
                f"{label} circuit is not ISA-compatible for backend {backend.name}. "
                f"Preparation method: {metrics['prep_method']}."
            )
        executable_circuits.append(executable_circuit)
        timing_per_circuit.append(estimate_circuit_time(executable_circuit, backend, shots=shots))

    return executable_circuits, timing_per_circuit


def run_sequence_circuits(executable_circuits, backend, shots):
    """
    Run prepared sequence circuits with a single SamplerV2 batch.
    """
    sampler = SamplerV2(mode=backend)
    return sampler.run(executable_circuits, shots=shots).result()


def mix_sequence_results(
    sequences,
    executable_circuits,
    results,
    probability_fn,
    config=DEFAULT_CONFIG,
):
    """
    Build per-sequence data and the weighted mixed final state.
    """
    mixed_state = np.zeros((2, 2), dtype=complex)
    sequence_data = []

    for sequence, executable_circuit, result in zip(
        sequences,
        executable_circuits,
        results,
    ):
        counts = counts_from_sampler_pub(result, executable_circuit, register_name="out")
        density_matrix = diagonal_density_matrix_from_counts(counts)
        weight = probability_fn(sequence)
        mixed_state += weight * density_matrix
        sequence_data.append(
            {
                "sequence": sequence,
                "weight": weight,
                "temperature": estimate_temperature(density_matrix, config=config),
                "p_excited": float(np.real(density_matrix[1, 1])),
            }
        )

    return mixed_state, sequence_data


def build_exact_ensemble_result(
    backend,
    mixed_state,
    sequence_data,
    qasm_output_path,
    timing_per_circuit,
    config=DEFAULT_CONFIG,
):
    """
    Assemble the public exact-ensemble result dictionary.
    """
    mixed_temperature = estimate_temperature(mixed_state, config=config)
    mixed_p_excited = float(np.real(mixed_state[1, 1]))
    return {
        "backend": backend,
        "mixed_temperature": mixed_temperature,
        "mixed_p_excited": mixed_p_excited,
        "sequence_data": sequence_data,
        "total_sequence_weight": sum(item["weight"] for item in sequence_data),
        "qasm_output_path": str(qasm_output_path) if qasm_output_path is not None else None,
        "timing_per_circuit": timing_per_circuit,
    }
