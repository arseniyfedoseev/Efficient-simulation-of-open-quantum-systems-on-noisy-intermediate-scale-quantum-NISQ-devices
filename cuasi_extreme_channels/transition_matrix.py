"""Infinite-shot Cuasi-extreme channels approximation for single-qubit thermalization."""

import numpy as np
from core.channels import damping_parameters
from core.circuit_timing import describe_circuit, transpile_and_estimate_time
from core.config import DEFAULT_CONFIG
from core.thermal import estimate_temperature
from pipeline.layout import GROUND_STATE
from cuasi_extreme_channels.circuits import qe_gain_circuit, qe_damp_circuit, build_branch_input_circuits
from cuasi_extreme_channels.execution import run_branch_on_basis_states


def ce_transition_matrix(backend, shots, config=DEFAULT_CONFIG):
    """
    Estimate the short-time transition matrix for the infinite-shot CE model.
    Args:
        backend: Qiskit backend
        shots: number of shots per branch/input estimate
    Returns:
        dictionary with the timestep, transition matrix, timing, and circuit metrics
    """
    time_step = 10 ** config.time_step_exponent
    damp_probability, n_be = damping_parameters(time_step, config=config)
    qc_gain = qe_gain_circuit(damp_probability)
    qc_damp = qe_damp_circuit(damp_probability)
    qc_gain_0, qc_gain_1 = build_branch_input_circuits(qc_gain)
    qc_damp_0, qc_damp_1 = build_branch_input_circuits(qc_damp)
    transpiled_gain_0, timing_gain_0 = transpile_and_estimate_time(
        qc_gain_0, backend, shots=shots, optimization_level=1
    )
    transpiled_gain_1, timing_gain_1 = transpile_and_estimate_time(
        qc_gain_1, backend, shots=shots, optimization_level=1
    )
    transpiled_damp_0, timing_damp_0 = transpile_and_estimate_time(
        qc_damp_0, backend, shots=shots, optimization_level=1
    )
    transpiled_damp_1, timing_damp_1 = transpile_and_estimate_time(
        qc_damp_1, backend, shots=shots, optimization_level=1
    )
    transition_gain = np.zeros((2, 2), dtype=float)
    transition_damp = np.zeros((2, 2), dtype=float)
    transition_gain[:, 0], transition_gain[:, 1] = run_branch_on_basis_states(
        backend, qc_gain, shots
    )
    transition_damp[:, 0], transition_damp[:, 1] = run_branch_on_basis_states(
        backend, qc_damp, shots
    )
    transition_full = n_be * transition_damp + (1 - n_be) * transition_gain
    return {
        "time_step": time_step,
        "transition_matrix": transition_full,
        "shots": shots,
        "timing": {
            "gain_input_0": timing_gain_0,
            "gain_input_1": timing_gain_1,
            "damp_input_0": timing_damp_0,
            "damp_input_1": timing_damp_1,
        },
        "circuit_metrics": {
            "gain_input_0": describe_circuit(transpiled_gain_0),
            "gain_input_1": describe_circuit(transpiled_gain_1),
            "damp_input_0": describe_circuit(transpiled_damp_0),
            "damp_input_1": describe_circuit(transpiled_damp_1),
        },
    }


def infinite_temperature_trajectory(backend, shots, config=DEFAULT_CONFIG):
    """
    Evaluate the infinite-shot CE temperature trajectory.
    Args:
        backend: Qiskit backend
        config.n_steps: number of repeated channel applications
        shots: number of shots per branch/input estimate
    Returns:
        dictionary with the temperature trajectory plus circuit metadata
    """
    transition_data = ce_transition_matrix(backend, shots, config=config)
    transition_matrix = transition_data["transition_matrix"]
    time_step = transition_data["time_step"]
    state = GROUND_STATE.copy()
    states = [state]
    for _ in range(config.n_steps):
        populations = transition_matrix @ np.array([state[0, 0].real, state[1, 1].real], dtype=float)
        state = np.array([[populations[0], 0.0], [0.0, populations[1]]], dtype=complex)
        states.append(state)
    x = np.linspace(0, config.n_steps * time_step, config.n_steps + 1)
    y = np.array([estimate_temperature(state, config=config) for state in states], dtype=float)
    p_excited = np.array([float(np.real(state[1, 1])) for state in states], dtype=float)
    return {
        "backend": backend,
        "shots": shots,
        "x": x,
        "y": y,
        "p_excited": p_excited,
        "th_state_temperature": estimate_temperature(state, config=config),
        "timing": transition_data["timing"],
        "circuit_metrics": transition_data["circuit_metrics"],
    }
