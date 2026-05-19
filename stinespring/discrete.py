"""
Discrete-time Stinespring thermalization from repeated short-time channel steps.
"""

import numpy as np

from TFG.core.circuit_timing import estimate_circuit_time
from TFG.core.config import DEFAULT_CONFIG
from TFG.core.channels import thermal_kraus_operators
from TFG.core.thermal import estimate_temperature
from TFG.pipeline.sampling import run_executable_counts, diagonal_density_matrix_from_counts
from TFG.stinespring.channels import exact_basis_channel, iterate_diagonal_channel
from TFG.stinespring.circuits import build_unitary_circuit
from TFG.stinespring.dilation import build_stinespring_unitary
from TFG.stinespring.execution import prepare_measurement_circuit
from TFG.pipeline.layout import GROUND_STATE


def discrete_exact_states(config=DEFAULT_CONFIG):
    """
    Evaluate the exact discrete Stinespring states.
    """
    time_step = 10 ** config.time_step_exponent
    kraus_operators = thermal_kraus_operators(time_step, config=config)
    unitary = build_stinespring_unitary(kraus_operators)
    basis_channel = exact_basis_channel(unitary)
    states = iterate_diagonal_channel(
        GROUND_STATE,
        basis_channel["output_state_0"],
        basis_channel["output_state_1"],
        config.n_steps,
    )

    x = np.linspace(0, config.n_steps * time_step, config.n_steps + 1)
    return x, states


def discrete_exact_temperature_trajectory(config=DEFAULT_CONFIG):
    """
    Evaluate the exact discrete Stinespring temperature trajectory.
    """
    x, states = discrete_exact_states(config=config)
    y = np.array([estimate_temperature(state, config=config) for state in states], dtype=float)
    return {
        "th_state_temperature": config.temperature,
        "x": x,
        "y": y,
    }


def discrete_qiskit_states(backend, shots, config=DEFAULT_CONFIG):
    """
    Evaluate the sampled discrete Stinespring states.

    Args:
        backend: Qiskit backend used for circuit preparation and sampling
        shots: number of measurement shots per sampled basis input

    Returns:
        tuple of (time grid, list of sampled system density matrices, timing, circuit metrics)
    """
    time_step = 10 ** config.time_step_exponent
    kraus_operators = thermal_kraus_operators(time_step, config=config)
    unitary = build_stinespring_unitary(kraus_operators)
    unitary_circuit = build_unitary_circuit(unitary)
    executable_0, metrics_0 = prepare_measurement_circuit(backend, unitary_circuit, input_state=0)
    executable_1, metrics_1 = prepare_measurement_circuit(backend, unitary_circuit, input_state=1)

    states = [GROUND_STATE.copy()]
    current_state = states[0]

    for _ in range(config.n_steps):
        p0 = np.real(current_state[0, 0])
        shots_0 = int(round(p0 * shots))
        shots_0 = max(0, min(shots, shots_0))
        shots_1 = shots - shots_0

        aggregated_counts = {"0": 0, "1": 0}

        if shots_0 > 0:
            counts_0 = run_executable_counts(backend, executable_0, shots_0)
            for bitstring, count in counts_0.items():
                key = bitstring.replace(" ", "")
                aggregated_counts[key] = aggregated_counts.get(key, 0) + count

        if shots_1 > 0:
            counts_1 = run_executable_counts(backend, executable_1, shots_1)
            for bitstring, count in counts_1.items():
                key = bitstring.replace(" ", "")
                aggregated_counts[key] = aggregated_counts.get(key, 0) + count

        current_state = diagonal_density_matrix_from_counts(aggregated_counts)
        states.append(current_state)

    x = np.linspace(0, config.n_steps * time_step, config.n_steps + 1)

    return x, states, {
        "input_0": estimate_circuit_time(executable_0, backend, shots=shots),
        "input_1": estimate_circuit_time(executable_1, backend, shots=shots),
    }, {
        "input_0": metrics_0,
        "input_1": metrics_1,
    }


def discrete_qiskit_temperature_trajectory(backend, shots=10000, config=DEFAULT_CONFIG):
    """
    Evaluate the sampled discrete Stinespring temperature trajectory.

    Args:
        backend
        shots: number of measurement shots per sampled basis input

    Returns:
        dictionary with the sampled temperature trajectory plus circuit metrics
    """
    x, states, timing, circuit_metrics = discrete_qiskit_states(backend, shots, config=config)
    y_q = np.array([estimate_temperature(state, config=config) for state in states], dtype=float)
    return {
        "backend": backend,
        "shots": shots,
        "th_state_temperature": config.temperature,
        "x": x,
        "y_q": y_q,
        "timing": timing,
        "circuit_metrics": circuit_metrics,
    }


def stinespring_dilation_discrete(backend, shots=10000, config=DEFAULT_CONFIG):
    """
    Compare exact and sampled discrete Stinespring trajectories.

    Args:
        backend: Qiskit backend used for circuit preparation and sampling
        config.time_step_exponent: exponent defining the timestep as 10**config.time_step_exponent
        config.n_steps: number of repeated channel applications
        shots: number of measurement shots per sampled basis input

    Returns:
        dictionary with exact and sampled temperature trajectories plus circuit metrics
    """
    exact_result = discrete_exact_temperature_trajectory(config=config)
    qiskit_result = discrete_qiskit_temperature_trajectory(backend, shots=shots, config=config)

    return {
        "backend": backend,
        "shots": shots,
        "th_state_temperature": config.temperature,
        "x": exact_result["x"],
        "y": exact_result["y"],
        "y_q": qiskit_result["y_q"],
        "timing": qiskit_result["timing"],
        "circuit_metrics": qiskit_result["circuit_metrics"],
    }
