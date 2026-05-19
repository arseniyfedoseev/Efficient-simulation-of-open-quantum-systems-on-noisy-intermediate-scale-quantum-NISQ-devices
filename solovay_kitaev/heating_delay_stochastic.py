"""
Trajectory-based Solovay-Kitaev simulation using heating/delay branches.
"""

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from TFG.core.config import DEFAULT_CONFIG
from TFG.core.channels import damping_parameters
from TFG.core.thermal import estimate_temperature
from TFG.pipeline.layout import GROUND_STATE
from TFG.solovay_kitaev.circuits import qe_heating_circuit_flagged, average_prefix_trajectory


def solovay_kitaev_HD_trajectory_circuits(backend, config=DEFAULT_CONFIG):
    """
    Build the prefix circuits along one random heating/delay trajectory.

    Args:
        backend: backend used only to read T1 for the waiting branch

    Returns:
        tuple of (prefix circuits, branch sequence)
    """
    rng = np.random.default_rng()
    sequence = np.zeros(config.n_steps, dtype=str)
    circuits = np.empty(config.n_steps, dtype=object)

    time_step = 10 ** config.time_step_exponent
    damp_probability, p_cooling = damping_parameters(time_step, config=config)
    if damp_probability >= 1.0:
        raise ValueError(
            "Heating/delay branch requires damp_probability < 1 to compute "
            "delay_time = -T1 * log(1 - damp_probability). Reduce gamma, dt, or temperature."
        )
    t1 = backend.qubit_properties(0).t1
    delay_time = -t1 * np.log(1 - damp_probability)

    q = QuantumRegister(2, "q")
    flag = ClassicalRegister(1, "flag")
    out = ClassicalRegister(1, "out")

    qc = QuantumCircuit(q, flag, out)
    qc_up = qe_heating_circuit_flagged(damp_probability, q, flag)

    for index in range(config.n_steps):
        if rng.random() <= p_cooling:
            qc.delay(delay_time, q[0], unit="s")
            sequence[index] = "D"
        else:
            qc.compose(qc_up, inplace=True)
            sequence[index] = "H"

        circuits[index] = qc.copy()
        circuits[index].measure(q[0], out[0])

    return circuits, sequence


def solovay_kitaev_HD_trajectory(
    backend,
    n_total=1,
    config=DEFAULT_CONFIG,
):
    """
    Average sampled temperatures over repeated heating/delay trajectories.

    Args:
        backend: Qiskit backend
        n_total: number of stochastic trajectory realizations to average

    Returns:
        dictionary with the sampled temperature trajectory plus circuit metadata
    """
    circuit_batches = []
    for _ in range(n_total):
        circuits, sequence = solovay_kitaev_HD_trajectory_circuits(backend, config=config)
        print(sequence)
        circuit_batches.append(circuits)

    averaged_states, trajectory_states, timing_per_circuit, circuit_metrics_per_circuit = average_prefix_trajectory(
        circuit_batches,
        backend,
        shots=4096,
    )

    states = [GROUND_STATE.copy(), *averaged_states]
    x = np.linspace(0, 10 ** config.time_step_exponent * config.n_steps, len(states))
    y = np.array([estimate_temperature(state, config=config) for state in states], dtype=float)
    p_excited = np.array([float(np.real(state[1, 1])) for state in states], dtype=float)
    y_trajectories = np.array(
        [
            [0.0, *[estimate_temperature(state, config=config) for state in trajectory]]
            for trajectory in trajectory_states
        ],
        dtype=float,
    )
    p_excited_trajectories = np.array(
        [
            [0.0, *[float(np.real(state[1, 1])) for state in trajectory]]
            for trajectory in trajectory_states
        ],
        dtype=float,
    )
    y_error = np.std(y_trajectories, axis=0, ddof=1) if len(y_trajectories) > 1 else np.zeros_like(y)
    p_excited_error = (
        np.std(p_excited_trajectories, axis=0, ddof=1)
        if len(p_excited_trajectories) > 1
        else np.zeros_like(p_excited)
    )

    total_shot_seconds = sum(item["total_seconds"] for item in timing_per_circuit)
    return {
        "backend": backend,
        "n_total": n_total,
        "x": x,
        "y": y,
        "y_trajectories": y_trajectories,
        "y_error": y_error,
        "p_excited": p_excited,
        "p_excited_trajectories": p_excited_trajectories,
        "p_excited_error": p_excited_error,
        "timing_per_circuit": timing_per_circuit,
        "circuit_metrics_per_circuit": circuit_metrics_per_circuit,
        "timing_summary": {
            "num_circuits": len(timing_per_circuit),
            "total_seconds": total_shot_seconds,
            "average_single_shot_microseconds": (
                sum(item["single_shot_microseconds"] for item in timing_per_circuit) / len(timing_per_circuit)
                if timing_per_circuit
                else 0.0
            ),
        },
    }
