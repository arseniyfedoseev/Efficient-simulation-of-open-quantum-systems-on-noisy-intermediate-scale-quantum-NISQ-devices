"""
Continuous-time Stinespring thermalization in exact and sampled form.
"""
import numpy as np

from TFG.core.channels import thermal_kraus_operators
from TFG.core.circuit_timing import estimate_circuit_time
from TFG.core.config import DEFAULT_CONFIG
from TFG.core.thermal import estimate_temperature
from TFG.stinespring.circuits import build_unitary_circuit
from TFG.stinespring.dilation import build_stinespring_unitary, exact_output_state
from TFG.stinespring.execution import sample_output_state_with_circuit_metrics
from TFG.pipeline.layout import GROUND_STATE


def continuous_exact_state(time, config=DEFAULT_CONFIG):
    """
    Evaluate the exact reduced system state for the continuous Stinespring model.

    Args:
        time: evolution time

    Returns:
        exact 2x2 system density matrix after the Stinespring channel
    """
    kraus_operators = thermal_kraus_operators(time, config=config)
    unitary = build_stinespring_unitary(kraus_operators)
    return exact_output_state(unitary, GROUND_STATE)


def continuous_qiskit_state(time, backend, shots, config=DEFAULT_CONFIG):
    """
    Sample the reduced system state for the continuous Stinespring model.

    Args:
        time: evolution time
        backend: Qiskit backend used for circuit preparation and sampling
        shots: number of measurement shots

    Returns:
        tuple of (sampled 2x2 diagonal density matrix, timing, circuit metrics)
    """
    kraus_operators = thermal_kraus_operators(time, config=config)
    unitary = build_stinespring_unitary(kraus_operators)
    unitary_circuit = build_unitary_circuit(unitary)

    sampled_state, executable_circuit, circuit_metrics = sample_output_state_with_circuit_metrics(
        backend,
        unitary_circuit,
        shots,
        input_state=0,
    )
    timing = estimate_circuit_time(executable_circuit, backend, shots=shots)

    return sampled_state, timing, circuit_metrics


def continuous_qiskit_temperature(time, backend, shots, config=DEFAULT_CONFIG):
    """
    Sample the system temperature for the continuous Stinespring model.

    Args:
        time: evolution time
        backend: Qiskit backend used for circuit preparation and sampling
        shots: number of measurement shots

    Returns:
        tuple of (sampled temperature, timing, circuit metrics)
    """
    sampled_state, timing, circuit_metrics = continuous_qiskit_state(time, backend, shots, config=config)
    return estimate_temperature(sampled_state, config=config), timing, circuit_metrics


def continuous_temperature_point(time, backend, shots, config=DEFAULT_CONFIG):
    """
    Compare exact and sampled temperatures at one evolution time.

    Args:
        time: evolution time
        backend: Qiskit backend used for circuit preparation and sampling
        shots: number of measurement shots

    Returns:
        tuple of (exact temperature, sampled temperature, timing, circuit metrics)
    """
    exact_temperature = estimate_temperature(continuous_exact_state(time, config=config), config=config)
    sampled_temperature, timing, circuit_metrics = continuous_qiskit_temperature(
        time,
        backend,
        shots,
        config=config,
    )
    return exact_temperature, sampled_temperature, timing, circuit_metrics


def stinespring_dilation_continuous(time, backend, points, shots=4096, config=DEFAULT_CONFIG):
    """
    Evaluate the continuous Stinespring model on a uniform time grid.

    Args:
        time: final evolution time
        backend: Qiskit backend used for circuit preparation and sampling
        points: number of subintervals in the time grid
        shots: number of measurement shots per circuit

    Returns:
        dictionary with exact and sampled temperature trajectories plus circuit metric
    """
    x = np.linspace(0, time, points + 1)
    y = np.zeros(points + 1, dtype=float)
    y_q = np.zeros(points + 1, dtype=float)
    timing_per_point = []
    circuit_metrics_per_point = []

    for index, time_point in enumerate(x):
        y[index], y_q[index], timing, circuit_metrics = continuous_temperature_point(
            time_point,
            backend,
            shots,
            config=config,
        )
        timing_per_point.append(timing)
        circuit_metrics_per_point.append(circuit_metrics)

    return {
        "backend": backend,
        "shots": shots,
        "th_state_temperature": config.temperature,
        "x": x,
        "y": y,
        "y_q": y_q,
        "timing_per_point": timing_per_point,
        "circuit_metrics_per_point": circuit_metrics_per_point,
    }
