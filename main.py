from matplotlib import pyplot as plt

from TFG.core.config import SimulationConfig
from TFG.pipeline.model_runners import (
    run_stinespring_continuous_exact,
    run_stinespring_discrete_exact,
    run_theory_continuous,
    run_theory_discrete,
)
from TFG.pipeline.qiskit_runners import (
    run_sk_heating_cooling_ensemble,
    run_sk_heating_cooling_stochastic,
    run_sk_heating_delay_ensemble,
    run_sk_heating_delay_stochastic,
    run_sk_transition_matrix,
    run_stinespring_continuous,
    run_stinespring_discrete,
)

from TFG.pipeline.results_io import print_compilation_time_from_result
from TFG.visualization.results_plotting import (
    SK_HC_FINAL,
    SK_HC_TRAJECTORY,
    SK_HD_FINAL,
    SK_HD_TRAJECTORY,
    STINESPRING_CONTINUOUS,
    STINESPRING_DISCRETE,
    latest_result_path,
    plot_all_saved_results,
)


TIMED_EXPERIMENTS = (
    STINESPRING_DISCRETE,
    STINESPRING_CONTINUOUS,
    SK_HC_TRAJECTORY,
    SK_HD_TRAJECTORY,
    SK_HC_FINAL,
    SK_HD_FINAL,
    "sk_transition_matrix",
)


def print_latest_execution_times(experiment_names):
    for experiment_name in experiment_names:
        try:
            result_path = latest_result_path(experiment_name)
        except FileNotFoundError:
            print(f"{experiment_name}: no saved result found")
            continue
        print_compilation_time_from_result(result_path)


if __name__ == "__main__":
    RUN_MODELS = False
    RUN_SIMULATION = True
    PLOT_FROM_FILE = False
    EXECUTION_TIME = True

    sim_config = SimulationConfig(
        temperature=1,
        time_step_exponent=1,
        n_steps=15,
        gamma=0.1,
        omega=1.0,
    )

    if RUN_MODELS:
        run_theory_discrete(sim_config)
        run_theory_continuous(sim_config)

        run_stinespring_discrete_exact(sim_config)
        run_stinespring_continuous_exact(sim_config)

    if RUN_SIMULATION:
        from qiskit_ibm_runtime.fake_provider import FakeFez

        backend_real = FakeFez()

        run_sk_transition_matrix(backend_real, sim_config)
        run_sk_heating_cooling_stochastic(backend_real, sim_config)
        run_sk_heating_cooling_ensemble(backend_real, sim_config)
        run_sk_heating_delay_stochastic(backend_real, sim_config)
        run_sk_heating_delay_ensemble(backend_real, sim_config)

        run_stinespring_discrete(backend_real, sim_config)
        run_stinespring_continuous(backend_real, sim_config)

    if PLOT_FROM_FILE:
        plot_all_saved_results()
        plt.show()

    if EXECUTION_TIME:
        print_latest_execution_times(TIMED_EXPERIMENTS)
