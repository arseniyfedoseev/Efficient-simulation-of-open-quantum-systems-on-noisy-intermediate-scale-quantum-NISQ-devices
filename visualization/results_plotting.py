"""
Plot saved simulation results from TFG/results without rerunning simulations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from TFG.core.config import SimulationConfig
from TFG.pipeline.results_io import DEFAULT_RESULTS_ROOT, load_simulation_result
from TFG.visualization.plotting_theory import _set_temperature_ylim


THEORY_CONTINUOUS = "theory_continuous_temperature"
THEORY_DISCRETE = "theory_discrete_temperature"
STINESPRING_EXACT_CONTINUOUS = "stinespring_exact_continuous"
STINESPRING_EXACT_DISCRETE = "stinespring_exact_discrete"
STINESPRING_CONTINUOUS = "stinespring_dilation_continuous"
STINESPRING_DISCRETE = "stinespring_dilation_discrete"
SK_TRANSITION_MATRIX = "sk_transition_matrix"
SK_HC_TRAJECTORY = "sk_heating_cooling_stochastic"
SK_HD_TRAJECTORY = "sk_heating_delay_stochastic"
SK_HC_FINAL = "sk_heating_cooling_ensemble"
SK_HD_FINAL = "sk_heating_delay_ensemble"


def latest_result_path(experiment_name, results_root=DEFAULT_RESULTS_ROOT):
    """
    Return the newest saved result.json for one experiment.
    """
    results_root = Path(results_root)
    paths = list((results_root / experiment_name).glob("*/result.json"))
    paths.extend(results_root.glob(f"**/{experiment_name}/*/result.json"))
    if not paths:
        raise FileNotFoundError(f"No saved result.json found for experiment {experiment_name!r}.")
    unique_paths = list(dict.fromkeys(paths))
    return max(unique_paths, key=lambda path: path.stat().st_mtime)


def load_latest_result(experiment_name, results_root=DEFAULT_RESULTS_ROOT):
    """
    Load the newest saved result artifact for one experiment.
    """
    return load_simulation_result(latest_result_path(experiment_name, results_root=results_root))


def plot_theory_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot saved continuous and discrete analytical theory trajectories.
    """
    artifacts = {
        THEORY_CONTINUOUS: _try_load_latest(THEORY_CONTINUOUS, results_root),
        THEORY_DISCRETE: _try_load_latest(THEORY_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved theory results were found.")

    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax = plt.subplots()

    _plot_result_series(ax, artifacts.get(THEORY_CONTINUOUS), "Theory continuous", "crimson", "y")
    _plot_result_series(ax, artifacts.get(THEORY_DISCRETE), "Theory discrete", "teal", "y")

    ax.axhline(config.temperature, linestyle="--", color="black", label=f"Thermal state T={config.temperature}")
    ax.set_title("Analytical thermalization trajectories")
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)
    ax.legend()
    _autoscale_temperature_axis(ax, artifacts, config.temperature)
    fig.tight_layout()
    return fig, ax


def plot_stinespring_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot saved Qiskit-backed continuous and discrete Stinespring trajectories.
    """
    artifacts = {
        STINESPRING_CONTINUOUS: _try_load_latest(STINESPRING_CONTINUOUS, results_root),
        STINESPRING_DISCRETE: _try_load_latest(STINESPRING_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved Stinespring results were found.")

    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax = plt.subplots()

    _plot_result_series(ax, artifacts.get(STINESPRING_CONTINUOUS), "Stinespring continuous exact", "darkviolet", "y")
    _plot_result_series(ax, artifacts.get(STINESPRING_DISCRETE), "Stinespring discrete exact", "forestgreen", "y")
    _plot_result_series(ax, artifacts.get(STINESPRING_CONTINUOUS), "Stinespring continuous sampled", "orchid", "y_q")
    _plot_result_series(ax, artifacts.get(STINESPRING_DISCRETE), "Stinespring discrete sampled", "limegreen", "y_q")

    ax.axhline(config.temperature, linestyle="--", color="black", label=f"Thermal state T={config.temperature}")
    ax.set_title("Stinespring thermalization trajectories")
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)
    ax.legend()
    _autoscale_temperature_axis(ax, artifacts, config.temperature)
    fig.tight_layout()
    return fig, ax


def plot_stinespring_models_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot saved exact continuous and discrete Stinespring model trajectories.
    """
    artifacts = {
        STINESPRING_EXACT_CONTINUOUS: _try_load_latest(STINESPRING_EXACT_CONTINUOUS, results_root),
        STINESPRING_EXACT_DISCRETE: _try_load_latest(STINESPRING_EXACT_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved exact Stinespring model results were found.")

    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax = plt.subplots()

    _plot_result_series(
        ax,
        artifacts.get(STINESPRING_EXACT_CONTINUOUS),
        "Stinespring exact continuous",
        "darkviolet",
        "y",
    )
    _plot_result_series(
        ax,
        artifacts.get(STINESPRING_EXACT_DISCRETE),
        "Stinespring exact discrete",
        "forestgreen",
        "y",
    )

    ax.axhline(config.temperature, linestyle="--", color="black", label=f"Thermal state T={config.temperature}")
    ax.set_title("Exact Stinespring model trajectories")
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)
    ax.legend()
    _autoscale_temperature_axis(ax, artifacts, config.temperature)
    fig.tight_layout()
    return fig, ax


def plot_theory_stinespring_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Backward-compatible helper returning separate theory and Stinespring figures.
    """
    return {
        "theory": plot_theory_summary(results_root=results_root),
        "stinespring": plot_stinespring_summary(results_root=results_root),
    }


def plot_sk_trajectory(experiment_name=SK_HC_TRAJECTORY, results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot saved SK stochastic trajectory with optional individual trajectories and error bars.
    """
    artifact = load_latest_result(experiment_name, results_root=results_root)
    result = artifact["result"]
    config = _config_from_artifact(artifact)
    backend_name = _backend_name(artifact)

    x = _array(result["x"])
    y = _array(result["y"])
    p_excited = _array(result["p_excited"])
    y_error = _array(result.get("y_error")) if "y_error" in result else None
    y_trajectories = _array(result.get("y_trajectories")) if "y_trajectories" in result else None
    p_excited_error = _array(result.get("p_excited_error")) if "p_excited_error" in result else None

    fig, ax = plt.subplots()
    if y_trajectories is not None:
        for trajectory in np.atleast_2d(y_trajectories):
            ax.plot(x, trajectory, color="0.72", linewidth=1.0, alpha=0.45)

    label = f"{_pretty_experiment_name(experiment_name)} average on {backend_name}"
    if y_error is not None:
        ax.errorbar(
            x,
            y,
            yerr=y_error,
            color="teal",
            linewidth=2.2,
            capsize=3,
            marker="o",
            markersize=4,
            label=label,
        )
    else:
        ax.plot(x, y, color="teal", linewidth=2.5, label=label)

    ax.axhline(config.temperature, linestyle="--", color="black", label=f"Thermal state T={config.temperature}")
    ax.set_title(_pretty_experiment_name(experiment_name))
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)

    ax_p = ax.twinx()
    if p_excited_error is not None:
        ax_p.errorbar(
            x,
            p_excited,
            yerr=p_excited_error,
            linestyle="--",
            color="crimson",
            linewidth=1.5,
            capsize=3,
            marker="s",
            markersize=3,
            label="Excited population",
        )
    else:
        ax_p.plot(x, p_excited, "--", color="crimson", linewidth=1.5, label="Excited population")
    ax_p.set_ylabel("Excited population")
    ax_p.set_ylim(0.0, 1.0)
    _combine_legends(ax, ax_p)
    _set_temperature_ylim(ax, y, config.temperature)
    fig.tight_layout()
    return fig, (ax, ax_p)


def plot_sk_final_temperatures(experiment_name=SK_HC_FINAL, results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot per-sequence final temperatures with shot-noise error bars when possible.
    """
    artifact = load_latest_result(experiment_name, results_root=results_root)
    result = artifact["result"]
    config = _config_from_artifact(artifact)
    backend_name = _backend_name(artifact)
    sequence_data = result["sequence_data"]

    labels = [item["sequence"] for item in sequence_data]
    temperatures = np.array([item["temperature"] for item in sequence_data], dtype=float)
    p_excited = np.array([item["p_excited"] for item in sequence_data], dtype=float)
    weights = np.array([item["weight"] for item in sequence_data], dtype=float)
    shots = _sequence_shots(result)
    temp_error = _temperature_error_from_population(p_excited, shots, config) if shots else None
    positions = np.arange(len(labels))

    fig, (ax_temp, ax_p) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax_temp.bar(positions, temperatures, color="teal", alpha=0.85, label="Sequence final temperature")
    if temp_error is not None:
        ax_temp.errorbar(positions, temperatures, yerr=temp_error, fmt="none", ecolor="black", capsize=3)
    ax_temp.axhline(config.temperature, color="black", linestyle="--", label=f"Thermal state T={config.temperature}")
    ax_temp.axhline(
        result["mixed_temperature"],
        color="navy",
        linestyle=":",
        linewidth=2,
        label=f"{backend_name} weighted mixed temperature",
    )
    ax_temp.set_ylabel("Temperature, T")
    ax_temp.set_title(f"{_pretty_experiment_name(experiment_name)} final temperatures")
    ax_temp.grid(True, axis="y")
    ax_temp.legend()
    _set_temperature_ylim(ax_temp, temperatures, config.temperature, result["mixed_temperature"])

    p_error = np.sqrt(p_excited * (1.0 - p_excited) / shots) if shots else None
    ax_p.bar(positions, p_excited, color="crimson", alpha=0.8, label="Sequence final excited population")
    if p_error is not None:
        ax_p.errorbar(positions, p_excited, yerr=p_error, fmt="none", ecolor="black", capsize=3)
    ax_p.axhline(result["mixed_p_excited"], color="darkred", linestyle=":", linewidth=2, label="Weighted mixed p1")
    ax_p.set_ylabel("Excited population")
    ax_p.set_xlabel("Sequence")
    ax_p.set_ylim(0.0, 1.0)
    ax_p.grid(True, axis="y")
    ax_p.legend()
    ax_p.set_xticks(positions)
    ax_p.set_xticklabels([f"{label}\n{weight:.2e}" for label, weight in zip(labels, weights)])

    fig.tight_layout()
    return fig, (ax_temp, ax_p)


def plot_theory_fidelity_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot fidelity and trace distance to the target thermal state for theory results.
    """
    artifacts = {
        THEORY_CONTINUOUS: _try_load_latest(THEORY_CONTINUOUS, results_root),
        THEORY_DISCRETE: _try_load_latest(THEORY_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved theory results were found.")

    fig, axes = _new_distance_figure("Theory distance to thermal state")
    _plot_artifact_metric_series(
        axes,
        artifacts.get(THEORY_CONTINUOUS),
        "Theory continuous",
        "crimson",
        "y",
    )
    _plot_artifact_metric_series(
        axes,
        artifacts.get(THEORY_DISCRETE),
        "Theory discrete",
        "teal",
        "y",
    )
    _finish_distance_figure(fig, axes)
    return fig, axes


def plot_stinespring_models_fidelity_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot fidelity and trace distance for exact Stinespring model results.
    """
    artifacts = {
        STINESPRING_EXACT_CONTINUOUS: _try_load_latest(STINESPRING_EXACT_CONTINUOUS, results_root),
        STINESPRING_EXACT_DISCRETE: _try_load_latest(STINESPRING_EXACT_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved exact Stinespring model results were found.")

    fig, axes = _new_distance_figure("Exact Stinespring distance to thermal state")
    _plot_artifact_metric_series(
        axes,
        artifacts.get(STINESPRING_EXACT_CONTINUOUS),
        "Stinespring exact continuous",
        "darkviolet",
        "y",
    )
    _plot_artifact_metric_series(
        axes,
        artifacts.get(STINESPRING_EXACT_DISCRETE),
        "Stinespring exact discrete",
        "forestgreen",
        "y",
    )
    _finish_distance_figure(fig, axes)
    return fig, axes


def plot_stinespring_fidelity_summary(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot fidelity and trace distance for Qiskit-backed Stinespring results.
    """
    artifacts = {
        STINESPRING_CONTINUOUS: _try_load_latest(STINESPRING_CONTINUOUS, results_root),
        STINESPRING_DISCRETE: _try_load_latest(STINESPRING_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved Qiskit-backed Stinespring results were found.")

    fig, axes = _new_distance_figure("Qiskit Stinespring distance to thermal state")
    _plot_artifact_metric_series(
        axes,
        artifacts.get(STINESPRING_CONTINUOUS),
        "Stinespring continuous exact",
        "darkviolet",
        "y",
    )
    _plot_artifact_metric_series(
        axes,
        artifacts.get(STINESPRING_DISCRETE),
        "Stinespring discrete exact",
        "forestgreen",
        "y",
    )
    _plot_artifact_metric_series(
        axes,
        artifacts.get(STINESPRING_CONTINUOUS),
        "Stinespring continuous sampled",
        "orchid",
        "y_q",
    )
    _plot_artifact_metric_series(
        axes,
        artifacts.get(STINESPRING_DISCRETE),
        "Stinespring discrete sampled",
        "limegreen",
        "y_q",
    )
    _finish_distance_figure(fig, axes)
    return fig, axes


def plot_sk_fidelity_trajectory(experiment_name=SK_HC_TRAJECTORY, results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot fidelity and trace distance for an SK stochastic trajectory.
    """
    artifact = load_latest_result(experiment_name, results_root=results_root)
    result = artifact["result"]
    config = _config_from_artifact(artifact)
    thermal_p = _thermal_excited_population(config)

    x = _array(result["x"])
    p_excited = _array(result["p_excited"])
    p_error = _array(result.get("p_excited_error")) if "p_excited_error" in result else None
    p_trajectories = _array(result.get("p_excited_trajectories")) if "p_excited_trajectories" in result else None

    fig, axes = _new_distance_figure(f"{_pretty_experiment_name(experiment_name)} distance to thermal state")
    _plot_population_metric_series(
        axes,
        x,
        p_excited,
        thermal_p,
        f"{_pretty_experiment_name(experiment_name)} average",
        "teal",
        p_error=p_error,
        p_trajectories=p_trajectories,
    )
    _finish_distance_figure(fig, axes)
    return fig, axes


def plot_sk_transition_matrix_fidelity(results_root=DEFAULT_RESULTS_ROOT):
    """
    Plot fidelity and trace distance for the SK transition-matrix trajectory.
    """
    artifact = load_latest_result(SK_TRANSITION_MATRIX, results_root=results_root)
    result = artifact["result"]
    config = _config_from_artifact(artifact)
    thermal_p = _thermal_excited_population(config)

    transition_matrix = _array(result["transition_matrix"])
    time_step = float(result.get("time_step", 10 ** config.time_step_exponent))
    populations = np.array([1.0, 0.0], dtype=float)
    p_excited = [populations[1]]

    for _ in range(config.n_steps):
        populations = transition_matrix @ populations
        p_excited.append(populations[1])

    x = np.linspace(0, config.n_steps * time_step, config.n_steps + 1)
    fig, axes = _new_distance_figure("SK transition matrix distance to thermal state")
    _plot_population_metric_series(
        axes,
        x,
        np.array(p_excited, dtype=float),
        thermal_p,
        "SK transition matrix",
        "navy",
    )
    _finish_distance_figure(fig, axes)
    return fig, axes


def plot_all_fidelity_results(results_root=DEFAULT_RESULTS_ROOT):
    """
    Build all available fidelity/trace-distance figures from saved JSON artifacts.
    """
    figures = {}
    try:
        figures["theory_fidelity"] = plot_theory_fidelity_summary(results_root=results_root)
    except FileNotFoundError:
        pass

    try:
        figures["stinespring_models_fidelity"] = plot_stinespring_models_fidelity_summary(results_root=results_root)
    except FileNotFoundError:
        pass

    try:
        figures["stinespring_fidelity"] = plot_stinespring_fidelity_summary(results_root=results_root)
    except FileNotFoundError:
        pass

    if _try_load_latest(SK_TRANSITION_MATRIX, results_root) is not None:
        figures["sk_transition_matrix_fidelity"] = plot_sk_transition_matrix_fidelity(results_root=results_root)

    for experiment in (SK_HC_TRAJECTORY, SK_HD_TRAJECTORY):
        if _try_load_latest(experiment, results_root) is not None:
            figures[f"{experiment}_fidelity"] = plot_sk_fidelity_trajectory(experiment, results_root=results_root)

    return figures


def plot_all_saved_results(results_root=DEFAULT_RESULTS_ROOT):
    """
    Build all available high-level figures from saved JSON artifacts.
    """
    figures = {}
    try:
        figures["theory"] = plot_theory_summary(results_root=results_root)
    except FileNotFoundError:
        pass

    try:
        figures["stinespring"] = plot_stinespring_summary(results_root=results_root)
    except FileNotFoundError:
        pass

    try:
        figures["stinespring_models"] = plot_stinespring_models_summary(results_root=results_root)
    except FileNotFoundError:
        pass

    for experiment in (SK_HC_TRAJECTORY, SK_HD_TRAJECTORY):
        if _try_load_latest(experiment, results_root) is not None:
            figures[experiment] = plot_sk_trajectory(experiment, results_root=results_root)

    for experiment in (SK_HC_FINAL, SK_HD_FINAL):
        if _try_load_latest(experiment, results_root) is not None:
            figures[experiment] = plot_sk_final_temperatures(experiment, results_root=results_root)

    figures.update(plot_all_fidelity_results(results_root=results_root))
    return figures


def _new_distance_figure(title):
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].set_title(title)
    axes[0].set_ylabel("Fidelity to thermal state")
    axes[1].set_xlabel("Time, t")
    axes[1].set_ylabel("Trace distance to thermal state")
    for ax in axes:
        ax.grid(True)
    return fig, axes


def _finish_distance_figure(fig, axes):
    axes[0].set_ylim(0.0, 1.02)
    axes[1].set_ylim(bottom=0.0)
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()


def _plot_artifact_metric_series(axes, artifact, label, color, y_key):
    if artifact is None or y_key not in artifact["result"]:
        return

    result = artifact["result"]
    config = _config_from_artifact(artifact)
    thermal_p = _thermal_excited_population(config)
    x = _array(result["x"])
    p_excited = _population_from_temperature(_array(result[y_key]), config)
    _plot_population_metric_series(axes, x, p_excited, thermal_p, label, color)


def _plot_population_metric_series(
    axes,
    x,
    p_excited,
    thermal_p,
    label,
    color,
    p_error=None,
    p_trajectories=None,
):
    ax_fidelity, ax_trace = axes
    p_excited = _clip_population(p_excited)
    fidelity = _diagonal_fidelity_to_thermal(p_excited, thermal_p)
    trace_distance = _diagonal_trace_distance_to_thermal(p_excited, thermal_p)

    if p_trajectories is not None:
        for trajectory in np.atleast_2d(p_trajectories):
            trajectory = _clip_population(trajectory)
            ax_fidelity.plot(
                x,
                _diagonal_fidelity_to_thermal(trajectory, thermal_p),
                color="0.75",
                linewidth=1.0,
                alpha=0.45,
            )
            ax_trace.plot(
                x,
                _diagonal_trace_distance_to_thermal(trajectory, thermal_p),
                color="0.75",
                linewidth=1.0,
                alpha=0.45,
            )

    if p_error is not None:
        lower = _clip_population(p_excited - p_error)
        upper = _clip_population(p_excited + p_error)
        fidelity_band = np.vstack(
            (
                _diagonal_fidelity_to_thermal(lower, thermal_p),
                _diagonal_fidelity_to_thermal(upper, thermal_p),
            )
        )
        trace_band = np.vstack(
            (
                _diagonal_trace_distance_to_thermal(lower, thermal_p),
                _diagonal_trace_distance_to_thermal(upper, thermal_p),
            )
        )
        ax_fidelity.fill_between(
            x,
            np.nanmin(fidelity_band, axis=0),
            np.nanmax(fidelity_band, axis=0),
            color=color,
            alpha=0.18,
        )
        ax_trace.fill_between(
            x,
            np.nanmin(trace_band, axis=0),
            np.nanmax(trace_band, axis=0),
            color=color,
            alpha=0.18,
        )

    ax_fidelity.plot(x, fidelity, "-", linewidth=2.0, color=color, label=label)
    ax_trace.plot(x, trace_distance, "-", linewidth=2.0, color=color, label=label)


def _try_load_latest(experiment_name, results_root):
    try:
        return load_latest_result(experiment_name, results_root=results_root)
    except FileNotFoundError:
        return None


def _plot_result_series(ax, artifact, label, color, y_key):
    if artifact is None or y_key not in artifact["result"]:
        return
    result = artifact["result"]
    ax.plot(_array(result["x"]), _array(result[y_key]), "-", linewidth=2.0, color=color, label=label)


def _config_from_artifact(artifact):
    return SimulationConfig(**artifact["config"])


def _array(value):
    if value is None:
        return None
    if isinstance(value, dict) and value.get("__type__") == "complex_ndarray":
        array = np.array(value["real"]) + 1j * np.array(value["imag"])
        return np.real_if_close(array).real
    return np.asarray(value, dtype=float)


def _population_from_temperature(temperature, config):
    temperature = np.asarray(temperature, dtype=float)
    p_excited = np.full_like(temperature, np.nan, dtype=float)
    finite = np.isfinite(temperature)
    infinite = np.isinf(temperature)
    nonzero = finite & (np.abs(temperature) > 0.0)

    p_excited[infinite] = 0.5
    p_excited[finite & ~nonzero] = 0.0

    energy_scale = config.h_bar * config.omega / config.k_b
    exponent = np.clip(energy_scale / temperature[nonzero], -700.0, 700.0)
    p_excited[nonzero] = 1.0 / (np.exp(exponent) + 1.0)
    return _clip_population(p_excited)


def _thermal_excited_population(config):
    return float(_population_from_temperature(np.array([config.temperature], dtype=float), config)[0])


def _clip_population(population):
    return np.clip(np.asarray(population, dtype=float), 0.0, 1.0)


def _diagonal_fidelity_to_thermal(p_excited, thermal_p_excited):
    p_excited = _clip_population(p_excited)
    q = float(np.clip(thermal_p_excited, 0.0, 1.0))
    root_fidelity = (
        np.sqrt((1.0 - p_excited) * (1.0 - q))
        + np.sqrt(p_excited * q)
    )
    return np.square(root_fidelity)


def _diagonal_trace_distance_to_thermal(p_excited, thermal_p_excited):
    p_excited = _clip_population(p_excited)
    q = float(np.clip(thermal_p_excited, 0.0, 1.0))
    return np.abs(p_excited - q)


def _backend_name(artifact):
    metadata_name = artifact.get("metadata", {}).get("backend_name")
    if metadata_name:
        return metadata_name
    backend = artifact["result"].get("backend")
    if isinstance(backend, dict):
        return backend.get("name", backend.get("__type__", "backend"))
    if hasattr(backend, "name"):
        return backend.name
    return str(backend)


def _pretty_experiment_name(experiment_name):
    return experiment_name.replace("_", " ").replace("sk", "SK").title().replace("Sk", "SK")


def _autoscale_temperature_axis(ax, artifacts, thermal_temperature):
    series = [thermal_temperature]
    for artifact in artifacts.values():
        result = artifact["result"]
        for key in ("y", "y_q"):
            if key in result:
                series.extend(_array(result[key]).real.tolist())
    _set_temperature_ylim(ax, series)


def _combine_legends(ax, ax_p):
    handles, labels = ax.get_legend_handles_labels()
    handles_p, labels_p = ax_p.get_legend_handles_labels()
    ax.legend(handles + handles_p, labels + labels_p)


def _sequence_shots(result):
    timing = result.get("timing_per_circuit") or []
    if not timing:
        return None
    shots = timing[0].get("shots")
    return int(shots) if shots else None


def _temperature_error_from_population(p_excited, shots, config):
    p = np.clip(np.asarray(p_excited, dtype=float), 1e-12, 1.0 - 1e-12)
    population_error = np.sqrt(p * (1.0 - p) / shots)
    energy_scale = config.h_bar * config.omega / config.k_b
    log_ratio = np.log((1.0 - p) / p)
    derivative = energy_scale / (p * (1.0 - p) * np.square(log_ratio))
    error = np.abs(derivative) * population_error
    error[~np.isfinite(error)] = 0.0
    return error
