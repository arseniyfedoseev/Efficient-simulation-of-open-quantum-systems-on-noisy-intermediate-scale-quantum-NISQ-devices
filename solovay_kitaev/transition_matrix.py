"""
Infinite-shot Solovay-Kitaev approximation for single-qubit thermalization.
"""

import numpy as np

from TFG.core.channels import damping_parameters
from TFG.core.circuit_timing import describe_circuit, transpile_and_estimate_time
from TFG.core.config import DEFAULT_CONFIG
from TFG.core.thermal import estimate_temperature
from TFG.pipeline.layout import GROUND_STATE
from TFG.solovay_kitaev.circuits import qe_heating_circuit, qe_cooling_circuit, build_branch_input_circuits
from TFG.solovay_kitaev.execution import run_branch_on_basis_states


def sk_transition_matrix(backend, shots, config=DEFAULT_CONFIG):
    """
    Estimate the short-time transition matrix for the infinite-shot SK model.

    Args:
        backend: Qiskit backend
        shots: number of shots per branch/input estimate

    Returns:
        dictionary with the timestep, transition matrix, timing, and circuit metrics
    """
    time_step = 10 ** config.time_step_exponent
    damp_probability, n_be = damping_parameters(time_step, config=config)

    qc_heating = qe_heating_circuit(damp_probability)
    qc_cooling = qe_cooling_circuit(damp_probability)
    qc_heating_0, qc_heating_1 = build_branch_input_circuits(qc_heating)
    qc_cooling_0, qc_cooling_1 = build_branch_input_circuits(qc_cooling)

    transpiled_heating_0, timing_heating_0 = transpile_and_estimate_time(
        qc_heating_0, backend, shots=shots, optimization_level=1
    )
    transpiled_heating_1, timing_heating_1 = transpile_and_estimate_time(
        qc_heating_1, backend, shots=shots, optimization_level=1
    )
    transpiled_cooling_0, timing_cooling_0 = transpile_and_estimate_time(
        qc_cooling_0, backend, shots=shots, optimization_level=1
    )
    transpiled_cooling_1, timing_cooling_1 = transpile_and_estimate_time(
        qc_cooling_1, backend, shots=shots, optimization_level=1
    )

    transition_heating = np.zeros((2, 2), dtype=float)
    transition_cooling = np.zeros((2, 2), dtype=float)
    transition_heating[:, 0], transition_heating[:, 1] = run_branch_on_basis_states(
        backend, qc_heating, shots
    )
    transition_cooling[:, 0], transition_cooling[:, 1] = run_branch_on_basis_states(
        backend, qc_cooling, shots
    )
    transition_full = n_be * transition_cooling + (1 - n_be) * transition_heating

    return {
        "time_step": time_step,
        "transition_matrix": transition_full,
        "shots": shots,
        "timing": {
            "heating_input_0": timing_heating_0,
            "heating_input_1": timing_heating_1,
            "cooling_input_0": timing_cooling_0,
            "cooling_input_1": timing_cooling_1,
        },
        "circuit_metrics": {
            "heating_input_0": describe_circuit(transpiled_heating_0),
            "heating_input_1": describe_circuit(transpiled_heating_1),
            "cooling_input_0": describe_circuit(transpiled_cooling_0),
            "cooling_input_1": describe_circuit(transpiled_cooling_1),
        },
    }


def infinite_temperature_trajectory(backend, shots, config=DEFAULT_CONFIG):
    """
    Evaluate the infinite-shot SK temperature trajectory.

    Args:
        backend: Qiskit backend
        config.n_steps: number of repeated channel applications
        shots: number of shots per branch/input estimate

    Returns:
        dictionary with the temperature trajectory plus circuit metadata
    """
    transition_data = sk_transition_matrix(backend, shots, config=config)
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
