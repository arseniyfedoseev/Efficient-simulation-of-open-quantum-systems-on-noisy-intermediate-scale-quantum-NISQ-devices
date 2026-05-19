"""
Runners for deterministic mathematical models.
"""

from TFG.pipeline.results_io import save_simulation_result


def run_theory_continuous(config):
    from TFG.theory.simulations import continuous_temperature_trajectory

    result = continuous_temperature_trajectory(
        0,
        config.total_time,
        config.n_steps,
        config=config,
    )
    return save_simulation_result(
        "theory_continuous_temperature",
        result,
        config=config,
    )


def run_theory_discrete(config):
    from TFG.theory.simulations import discrete_temperature_trajectory

    result = discrete_temperature_trajectory(
        config.n_steps,
        config=config,
    )
    return save_simulation_result(
        "theory_discrete_temperature",
        result,
        config=config,
    )


def run_stinespring_continuous_exact(config):
    import numpy as np

    from TFG.core.channels import thermal_kraus_operators
    from TFG.core.thermal import estimate_temperature
    from TFG.pipeline.layout import GROUND_STATE
    from TFG.stinespring.dilation import build_stinespring_unitary, exact_output_state

    x = np.linspace(0, config.total_time, config.n_steps + 1)
    y = np.zeros(config.n_steps + 1, dtype=float)

    for index, time_point in enumerate(x):
        kraus_operators = thermal_kraus_operators(time_point, config=config)
        unitary = build_stinespring_unitary(kraus_operators)
        state = exact_output_state(unitary, GROUND_STATE)
        y[index] = estimate_temperature(state, config=config)

    result = {
        "th_state_temperature": config.temperature,
        "x": x,
        "y": y,
    }
    return save_simulation_result(
        "stinespring_exact_continuous",
        result,
        config=config,
    )


def run_stinespring_discrete_exact(config):
    import numpy as np

    from TFG.core.channels import thermal_kraus_operators
    from TFG.core.thermal import estimate_temperature
    from TFG.pipeline.layout import GROUND_STATE
    from TFG.stinespring.channels import exact_basis_channel, iterate_diagonal_channel
    from TFG.stinespring.dilation import build_stinespring_unitary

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
    y = np.array([estimate_temperature(state, config=config) for state in states], dtype=float)
    result = {
        "th_state_temperature": config.temperature,
        "x": x,
        "y": y,
    }
    return save_simulation_result(
        "stinespring_exact_discrete",
        result,
        config=config,
    )
