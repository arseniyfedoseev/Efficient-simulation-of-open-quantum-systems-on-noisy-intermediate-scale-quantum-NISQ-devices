"""
Runners for Qiskit/backend-based simulations.
"""

from TFG.pipeline.results_io import save_simulation_result


def run_stinespring_continuous(backend, config, shots=4096):
    from TFG.stinespring.continuous import stinespring_dilation_continuous

    result = stinespring_dilation_continuous(
        config.total_time,
        backend,
        config.n_steps,
        shots=shots,
        config=config,
    )
    return save_simulation_result(
        "stinespring_dilation_continuous",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
        },
    )


def run_stinespring_discrete(backend, config, shots=4096):
    from TFG.stinespring.discrete import stinespring_dilation_discrete

    result = stinespring_dilation_discrete(
        backend,
        shots=shots,
        config=config,
    )
    return save_simulation_result(
        "stinespring_dilation_discrete",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
        },
    )


def run_sk_transition_matrix(backend, config, shots=1000):
    from TFG.solovay_kitaev.transition_matrix import sk_transition_matrix

    result = sk_transition_matrix(backend, shots=shots, config=config)
    return save_simulation_result(
        "sk_transition_matrix",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
        },
    )


def run_sk_heating_cooling_stochastic(backend, config, n_runs=100):
    from TFG.solovay_kitaev.heating_cooling_stochastic import solovay_kitaev_HC_trajectory

    result = solovay_kitaev_HC_trajectory(
        backend,
        n_total=n_runs,
        config=config,
    )
    return save_simulation_result(
        "sk_heating_cooling_stochastic",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "n_runs": n_runs,
        },
    )


def run_sk_heating_cooling_ensemble(backend, config, shots=4096, qasm_export=False):
    from TFG.solovay_kitaev.heating_cooling_ensemble import solovay_kitaev_HC_ensemble

    result = solovay_kitaev_HC_ensemble(
        backend,
        shots=shots,
        qasm_export=qasm_export,
        config=config,
    )
    return save_simulation_result(
        "sk_heating_cooling_ensemble",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
            "qasm_export": qasm_export,
        },
    )


def run_sk_heating_delay_stochastic(backend, config, n_runs=100):
    from TFG.solovay_kitaev.heating_delay_stochastic import solovay_kitaev_HD_trajectory

    result = solovay_kitaev_HD_trajectory(
        backend,
        n_total=n_runs,
        config=config,
    )
    return save_simulation_result(
        "sk_heating_delay_stochastic",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "n_runs": n_runs,
        },
    )


def run_sk_heating_delay_ensemble(backend, config, shots=4096, qasm_export=False):
    from TFG.solovay_kitaev.heating_delay_ensemble import solovay_kitaev_HD_ensemble

    result = solovay_kitaev_HD_ensemble(
        backend,
        shots=shots,
        qasm_export=qasm_export,
        config=config,
    )
    return save_simulation_result(
        "sk_heating_delay_ensemble",
        result,
        config=config,
        extra_metadata={
            "backend_name": backend.name,
            "shots": result.get("shots", shots),
            "qasm_export": qasm_export,
        },
    )
