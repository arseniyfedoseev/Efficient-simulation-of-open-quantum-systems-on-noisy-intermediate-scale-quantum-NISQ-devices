"""Runners for Qiskit/backend-based simulations."""

from pipeline.results_io import save_simulation_result


def run_stinespring_continuous(backend, config, shots=4096):
    from stinespring.continuous import stinespring_dilation_continuous
    result = stinespring_dilation_continuous(
        config.total_time,
        backend,
        config.n_steps,
        shots=shots,
        config=config,
    )
    return save_simulation_result(
        "dilation_continuous_fakefez",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
        },
    )


def run_stinespring_discrete(backend, config, shots=4096):
    from stinespring.discrete import stinespring_dilation_discrete
    result = stinespring_dilation_discrete(
        backend,
        shots=shots,
        config=config,
    )
    return save_simulation_result(
        "dilation_discrete_fakefez",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
        },
    )


def run_ce_transition_matrix(backend, config, shots=1000):
    from cuasi_extreme_channels.transition_matrix import ce_transition_matrix
    result = ce_transition_matrix(backend, shots=shots, config=config)
    return save_simulation_result(
        "transition_matrix_fez",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
        },
    )


def run_ce_gain_damp_ensemble(backend, config, shots=4096, qasm_export=False):
    from cuasi_extreme_channels.gain_damp_ensemble import gain_damp_ensemble
    result = gain_damp_ensemble(
        backend,
        shots=shots,
        qasm_export=qasm_export,
        config=config,
    )
    return save_simulation_result(
        "gain_damp_fez",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
            "qasm_export": qasm_export,
        },
    )


def run_ce_gain_idle_ensemble(backend, config, shots=4096, qasm_export=False):
    from cuasi_extreme_channels.gain_idle_ensemble import gain_idle_ensemble
    result = gain_idle_ensemble(
        backend,
        shots=shots,
        qasm_export=qasm_export,
        config=config,
    )
    return save_simulation_result(
        "gain_idle_fez",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
            "qasm_export": qasm_export,
        },
    )
