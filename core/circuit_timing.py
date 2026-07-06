"""
Utilities for preparing Qiskit circuits and estimating their execution time.
The timing estimate is based on Qiskit backend instruction durations. For
circuits with classical control flow, Qiskit's built-in duration estimator may
fail, so this module also implements a simple longest-path estimate over the
circuit resources.
"""

from qiskit import generate_preset_pass_manager, transpile, QuantumCircuit
try:
    from qiskit.circuit import Clbit
except ImportError:
    Clbit = None
try:
    from qiskit.circuit import ControlFlowOp, IfElseOp
except ImportError:
    from qiskit.circuit.controlflow import ControlFlowOp, IfElseOp
from qiskit.exceptions import QiskitError
import math

UNIT_TO_SECONDS = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
    "fs": 1e-15,
    "dt": None,
}


def transpile_and_estimate_time(circuit, backend, shots=1, optimization_level=1, **transpile_kwargs):
    """
    Transpile a circuit and estimate its execution time.

    Args:
        circuit: Qiskit circuit to be transpiled
        backend: target Qiskit backend
        shots: number of shots used to calculate the total execution time
        optimization_level: Qiskit transpiler optimization level
        **transpile_kwargs: additional arguments passed to qiskit.transpile

    Returns:
        tuple of (transpiled circuit, timing dictionary)
    """
    try:
        transpiled_circuit = transpile(
            circuit,
            backend=backend,
            optimization_level=optimization_level,
            **transpile_kwargs,
        )
    except Exception as error:
        return circuit, unavailable_timing(shots, f"transpile failed: {type(error).__name__}")
    timing = estimate_circuit_time(transpiled_circuit, backend, shots=shots)
    return transpiled_circuit, timing


def prepare_circuit_for_execution(circuit, backend, optimization_level=1, allow_raw_fallback=True):
    """
    Prepare a circuit for execution on a Qiskit backend.

    Args:
        circuit: Qiskit circuit to be prepared
        backend: target Qiskit backend
        optimization_level: preset pass manager optimization level
        allow_raw_fallback: if True, return the original circuit when
        preparation fails

    Returns:
        tuple of (prepared circuit, circuit description dictionary)
    """
    try:
        pass_manager = generate_preset_pass_manager(
            backend=backend,
            optimization_level=optimization_level,
        )
        executable_circuit = pass_manager.run(circuit)
        preparation_method = "preset_pass_manager"
        is_executable = True
    except Exception as preset_error:
        try:
            # Some circuits that combine explicit delays with control flow fail in
            # the backend-aware scheduling stage. A basis/coupling-map transpile
            # still yields an ISA-compatible circuit for execution.
            executable_circuit = transpile(
                circuit,
                basis_gates=backend.operation_names,
                coupling_map=backend.coupling_map,
                optimization_level=optimization_level,
            )
            preparation_method = "transpile_basis_fallback"
            is_executable = True
        except Exception as fallback_error:
            executable_circuit = circuit if allow_raw_fallback else None
            preparation_method = (
                f"raw_fallback: {type(preset_error).__name__}; "
                f"basis_fallback_failed: {type(fallback_error).__name__}"
            )
            is_executable = allow_raw_fallback
    circuit_to_describe = circuit if executable_circuit is None else executable_circuit
    description = describe_circuit(circuit_to_describe)
    description["prep_method"] = preparation_method
    description["is_executable"] = is_executable
    return executable_circuit, description


def describe_circuit(circuit: QuantumCircuit):
    """
    Collect basic circuit size metrics.

    Args:
        circuit: Qiskit circuit

    Returns:
        dictionary with depth, size, width, register sizes, and operation counts
    """
    return {
        "depth": circuit.depth(),
        "size": circuit.size(),
        "width": circuit.width(),
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "count_ops": dict(circuit.count_ops()),
    }


def estimate_circuit_time(circuit, backend, shots=1):
    """
    Estimate the execution time of a transpiled circuit.

    Args:
        circuit: Qiskit circuit
        backend: target Qiskit backend
        shots: number of shots used to calculate the total execution time

    Returns:
        timing dictionary with single-shot and total durations
    """
    target = backend.target
    try:
        single_shot_seconds = float(circuit.estimate_duration(target, unit="s"))
        method = "qiskit estimate_duration"
    except QiskitError:
        try:
            single_shot_seconds = estimate_duration_with_control_flow(circuit, target)
            method = "manual longest path"
        except Exception as error:
            return unavailable_timing(shots, f"estimate failed: {type(error).__name__}")
    backend_dt = getattr(backend, "dt", None)
    single_shot_dt = None
    if not math.isfinite(single_shot_seconds):
        return unavailable_timing(shots, f"non-finite duration from {method}")
    if backend_dt:
        single_shot_dt = int(round(single_shot_seconds / backend_dt))
    return {
        "method": method,
        "shots": int(shots),
        "single_shot_seconds": single_shot_seconds,
        "single_shot_microseconds": single_shot_seconds * 1e6,
        "single_shot_dt": single_shot_dt,
        "total_seconds": single_shot_seconds * shots,
        "total_microseconds": single_shot_seconds * shots * 1e6,
    }


def format_timing_summary(label, timing):
    """
    Format a timing dictionary as a short printable summary.

    Args:
        label: name printed before the timing values
        timing: timing dictionary returned by estimate_circuit_time

    Returns:
        formatted timing summary string
    """
    if timing["method"] == "unavailable":
        reason = timing.get("reason", "unknown")
        return f"{label}: unavailable ({reason})"
    single_us = timing["single_shot_microseconds"]
    total_ms = timing["total_seconds"] * 1e3
    method = timing["method"]
    shots = timing["shots"]
    return (
        f"{label}: {single_us:.3f} us per shot, "
        f"{total_ms:.3f} ms for {shots} shots ({method})"
    )


def unavailable_timing(shots, reason):
    """
    Build a timing dictionary for circuits whose duration cannot be estimated.

    Args:
        shots: number of shots requested for the circuit
        reason: short explanation of why the estimate is unavailable

    Returns:
        timing dictionary with zero durations and an unavailable marker
    """
    return {
        "method": "unavailable",
        "reason": reason,
        "shots": int(shots),
        "single_shot_seconds": 0.0,
        "single_shot_microseconds": 0.0,
        "single_shot_dt": None,
        "total_seconds": 0.0,
        "total_microseconds": 0.0,
    }


def estimate_duration_with_control_flow(circuit, target):
    """
    Estimate circuit duration by tracking the availability of qubits and clbits.

    Args:
        circuit: Qiskit circuit
        target: backend target containing instruction durations

    Returns:
        estimated single-shot duration in seconds
    """
    qubit_times = [0.0] * circuit.num_qubits
    clbit_times = [0.0] * circuit.num_clbits
    for instruction in circuit.data:
        operation = instruction.operation
        qubit_indices = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        clbit_indices = [circuit.find_bit(clbit).index for clbit in instruction.clbits]
        if isinstance(operation, IfElseOp):
            condition_indices = condition_clbit_indices(operation.condition, circuit)
            start_time = resource_time(
                qubit_indices,
                clbit_indices + condition_indices,
                qubit_times,
                clbit_times,
            )
            duration = max(
                estimate_duration_with_control_flow(block, target)
                for block in operation.blocks
                if block is not None
            )
            finish_time = start_time + duration
            update_resource_times(qubit_indices, qubit_times, finish_time)
            update_resource_times(set(clbit_indices + condition_indices), clbit_times, finish_time)
            continue
        start_time = resource_time(qubit_indices, clbit_indices, qubit_times, clbit_times)
        duration = instruction_duration_seconds(operation, qubit_indices, target)
        finish_time = start_time + duration
        update_resource_times(qubit_indices, qubit_times, finish_time)
        update_resource_times(clbit_indices, clbit_times, finish_time)
    return max([0.0, *qubit_times, *clbit_times])


def resource_time(qubit_indices, clbit_indices, qubit_times, clbit_times):
    resource_times = [qubit_times[index] for index in qubit_indices]
    resource_times.extend(clbit_times[index] for index in clbit_indices)
    return max(resource_times, default=0.0)


def update_resource_times(indices, resource_times, finish_time):
    for index in indices:
        resource_times[index] = max(resource_times[index], finish_time)


def condition_clbit_indices(condition, circuit):
    if condition is None:
        return []
    condition_resource = condition[0]
    if is_clbit(condition_resource):
        return [circuit.find_bit(condition_resource).index]
    if is_classical_register(condition_resource):
        return [circuit.find_bit(bit).index for bit in condition_resource]
    return []


def is_clbit(value):
    if Clbit is not None:
        return isinstance(value, Clbit)
    return value.__class__.__name__ == "Clbit"


def is_classical_register(value):
    return value.__class__.__name__ == "ClassicalRegister" and hasattr(value, "__iter__")


def instruction_duration_seconds(operation, qubit_indices, target):
    if operation.name == "barrier":
        return 0.0
    if operation.name == "delay":
        return delay_to_seconds(operation.duration, operation.unit, target)
    properties_by_qubits = target[operation.name]
    properties = properties_by_qubits.get(tuple(qubit_indices))
    if properties is not None and properties.duration is not None:
        return float(properties.duration)
    if isinstance(operation, ControlFlowOp):
        raise QiskitError(f"Unsupported control-flow operation {operation.name!r}.")
    if operation.definition and operation.definition.data:
        return estimate_duration_with_control_flow(operation.definition, target)
    raise QiskitError(f"Duration not found for {operation.name} on qubits {qubit_indices}.")


def delay_to_seconds(duration, unit, target):
    duration = float(duration)
    if not math.isfinite(duration):
        raise QiskitError("Delay duration is not finite.")
    if unit == "dt":
        if target.dt is None:
            raise QiskitError("Target does not define dt, so delay duration cannot be converted.")
        return duration * float(target.dt)
    if unit not in UNIT_TO_SECONDS:
        raise QiskitError(f"Unsupported delay unit {unit!r}.")
    return duration * UNIT_TO_SECONDS[unit]


def print_timing_block(title, timing_data):
    print(f"\n[{title}]")
    if isinstance(timing_data, dict) and "single_shot_seconds" in timing_data:
        print(format_timing_summary(title, timing_data))
        return
    if isinstance(timing_data, dict):
        for label, timing in timing_data.items():
            if isinstance(timing, dict) and "single_shot_seconds" in timing:
                print(format_timing_summary(label, timing))
        return
    if isinstance(timing_data, list):
        for index, timing in enumerate(timing_data, start=1):
            if isinstance(timing, dict) and "single_shot_seconds" in timing:
                print(format_timing_summary(f"{title} #{index}", timing))
