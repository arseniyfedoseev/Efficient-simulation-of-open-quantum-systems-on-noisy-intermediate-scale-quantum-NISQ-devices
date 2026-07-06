"""Interactive entry point for the thesis simulations."""

import math

from core.config import SimulationConfig
from pipeline.results_io import DEFAULT_RESULTS_ROOT, load_simulation_result, print_compilation_time_from_result
from visualization.results_plotting import plot_all_saved_results

DEFAULT_TEMPERATURE = 1.0
DEFAULT_GAMMA = 0.1
DEFAULT_OMEGA = 1.0
DEFAULT_TOTAL_TIME = 100.0
DEFAULT_STEPS = 10
DEFAULT_HARDWARE_SHOTS = 4096
DEFAULT_TRANSITION_SHOTS = 1000


def main():
    print("Thesis reproduction workflow")
    print("Default mode: reuse saved result.json files and redraw figures.")
    print("Generating new model or backend results is optional and may require code edits, credentials, or long runtimes.")

    run_models = ask_yes_no("Run deterministic mathematical models?", default=False)
    run_simulations = ask_yes_no("Run Qiskit/backend simulations?", default=False)
    show_timing = ask_yes_no("Print saved timing estimates?", default=False)
    plot_results = ask_yes_no("Plot saved results?", default=True)

    if run_models:
        run_model_menu()
    if run_simulations:
        run_simulation_menu()
    if show_timing:
        print_timing_menu()
    if plot_results:
        plot_menu()


def run_model_menu():
    from pipeline.model_runners import (
        run_stinespring_continuous_exact,
        run_stinespring_discrete_exact,
        run_theory_continuous,
        run_theory_discrete,
    )

    runners = {
        "theory_continuous_classical": run_theory_continuous,
        "theory_discrete_classical": run_theory_discrete,
        "dilation_continuous_classical": run_stinespring_continuous_exact,
        "dilation_discrete_classical": run_stinespring_discrete_exact,
    }
    name = choose("Model", list(runners))
    config = prompt_config()
    output = runners[name](config)
    print(f"Saved {name}: {output}")


def run_simulation_menu():
    from qiskit_ibm_runtime import QiskitRuntimeService
    from qiskit_ibm_runtime.fake_provider import FakeFez
    from pipeline.qiskit_runners import (
        run_ce_gain_damp_ensemble,
        run_ce_gain_idle_ensemble,
        run_ce_transition_matrix,
        run_stinespring_continuous,
        run_stinespring_discrete,
    )

    runners = {
        "transition_matrix_fez": run_ce_transition_matrix,
        "gain_damp_fez": run_ce_gain_damp_ensemble,
        "gain_idle_fez": run_ce_gain_idle_ensemble,
        "dilation_continuous_fez": run_stinespring_continuous,
        "dilation_discrete_fez": run_stinespring_discrete,
    }
    backend_kind = choose("Backend", ["fake", "real"])
    backend = FakeFez()
    if backend_kind == "real":
        backend_name = ask_text("IBM backend name", default="ibm_fez")
        service = QiskitRuntimeService()
        backend = service.backend(backend_name)

    name = choose("Simulation", list(runners))
    config = prompt_config()
    shots = ask_int("Shots", DEFAULT_TRANSITION_SHOTS if name == "transition_matrix_fez" else DEFAULT_HARDWARE_SHOTS)
    output = runners[name](backend, config, shots=shots)
    print(f"Saved {name}: {output}")


def print_timing_menu():
    artifact_paths = choose_artifacts()
    for path in artifact_paths:
        print_compilation_time_from_result(path)


def plot_menu():
    import matplotlib.pyplot as plt

    if ask_yes_no("Plot the standard thesis figure set?", default=True):
        figures = plot_all_saved_results()
        print(f"Built {len(figures)} figure group(s).")
        plt.show()
        return

    path = choose_artifact()
    artifact = load_simulation_result(path)
    fig = plot_artifact(artifact, title=str(path.parent.relative_to(DEFAULT_RESULTS_ROOT)))
    if fig is None:
        print(f"No generic plot is available for {path}")
        return
    plt.show()


def plot_artifact(artifact, title):
    import matplotlib.pyplot as plt

    result = artifact.get("result", {})
    config = artifact.get("config") or {}
    if "x" in result and "y" in result:
        fig, ax = plt.subplots()
        ax.plot(result["x"], result["y"], marker="o", label="temperature")
        if "y_q" in result:
            ax.plot(result["x"], result["y_q"], marker="s", label="sampled temperature")
        target = config.get("temperature")
        if target is not None:
            ax.axhline(target, linestyle="--", color="black", label=f"target T={target}")
        ax.set_title(title)
        ax.set_xlabel("Time")
        ax.set_ylabel("Temperature")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        return fig
    if "sequence_data" in result:
        labels = [item["sequence"] for item in result["sequence_data"]]
        temperatures = [item["temperature"] for item in result["sequence_data"]]
        fig, ax = plt.subplots()
        ax.bar(range(len(labels)), temperatures)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_title(title)
        ax.set_ylabel("Final temperature")
        ax.grid(True, axis="y")
        fig.tight_layout()
        return fig
    return None


def choose_artifacts():
    if ask_yes_no("Use all saved artifacts?", default=False):
        return saved_artifacts()
    return [choose_artifact()]


def choose_artifact():
    artifacts = saved_artifacts()
    filters = []
    result_kind = choose("Result clan", ["any", "model", "simulation"])
    if result_kind == "model":
        filters.append(lambda path: "classical_runs" in path.parts)
    elif result_kind == "simulation":
        filters.append(lambda path: "fakefez_runs" in path.parts or "ibm_fez_runs" in path.parts)

    backend_kind = choose("Backend/data source", ["any", "classical", "fake", "real"])
    if backend_kind == "classical":
        filters.append(lambda path: "classical_runs" in path.parts)
    elif backend_kind == "fake":
        filters.append(lambda path: "fakefez_runs" in path.parts)
    elif backend_kind == "real":
        filters.append(lambda path: "ibm_fez_runs" in path.parts)

    artifacts = [path for path in artifacts if all(predicate(path) for predicate in filters)]
    experiments = sorted({path.parent.parent.name for path in artifacts})
    experiment = choose("Experiment", ["any", *experiments])
    if experiment != "any":
        artifacts = [path for path in artifacts if path.parent.parent.name == experiment]

    run_names = [path.parent.name for path in artifacts]
    run_name = choose("Run", run_names)
    selected = [path for path in artifacts if path.parent.name == run_name]
    return selected[0]


def saved_artifacts():
    return sorted(DEFAULT_RESULTS_ROOT.glob("**/result.json"))


def prompt_config():
    steps = ask_int("Number of steps", DEFAULT_STEPS)
    total_time = ask_float("Total time", DEFAULT_TOTAL_TIME)
    return SimulationConfig(
        temperature=ask_float("Temperature", DEFAULT_TEMPERATURE),
        time_step_exponent=math.log10(total_time / steps),
        n_steps=steps,
        gamma=ask_float("Gamma", DEFAULT_GAMMA),
        omega=ask_float("Omega", DEFAULT_OMEGA),
    )


def choose(label, options):
    if not options:
        raise RuntimeError(f"No options available for {label}.")
    print(f"\n{label}:")
    for index, option in enumerate(options, start=1):
        print(f"  {index}. {option}")
    while True:
        raw = input(f"Choose {label} [1]: ").strip()
        if not raw:
            return options[0]
        try:
            index = int(raw)
        except ValueError:
            print("Enter a number from the list.")
            continue
        if 1 <= index <= len(options):
            return options[index - 1]
        print("Choice is out of range.")


def ask_yes_no(prompt, default=False):
    suffix = "Y/n" if default else "y/N"
    raw = input(f"{prompt} [{suffix}]: ").strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes"}


def ask_text(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return raw or default


def ask_int(prompt, default):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return int(default)
        try:
            return int(raw)
        except ValueError:
            print("Enter an integer.")


def ask_float(prompt, default):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return float(default)
        try:
            return float(raw)
        except ValueError:
            print("Enter a number.")


if __name__ == "__main__":
    main()
