"""Plot saved simulation results from results without rerunning simulations."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from core.config import DEFAULT_CONFIG, SimulationConfig
from pipeline.results_io import DEFAULT_RESULTS_ROOT, load_simulation_result

SINGLE_FIGSIZE = (6.4, 4.2)
DOUBLE_FIGSIZE = (6.4, 5.2)
COMBINED_FIGSIZE = (9.2, 4.8)

THEORY_CONTINUOUS = "theory_continuous_classical"
THEORY_DISCRETE = "theory_discrete_classical"
STINESPRING_EXACT_CONTINUOUS = "dilation_continuous_classical"
STINESPRING_EXACT_DISCRETE = "dilation_discrete_classical"
STINESPRING_CONTINUOUS = "dilation_continuous_fakefez"
STINESPRING_DISCRETE = "dilation_discrete_fakefez"
CE_TRANSITION_MATRIX = "transition_matrix_fez"
CE_GAIN_DAMP_FINAL = "gain_damp_fez"
CE_GAIN_IDLE_FINAL = "gain_idle_fez"
CE_GAIN_DAMP_FAKEFEZ_FINAL = "gain_damp_fakefez"
CE_GAIN_IDLE_FAKEFEZ_FINAL = "gain_idle_fakefez"

COLORS = {
    "theory_continuous": "rebeccapurple",
    "theory_discrete": "lawngreen",
    "stinespring_continuous": "darkred",
    "stinespring_discrete": "gold",
    "sampled_continuous": "seagreen",
    "sampled_discrete": "steelblue",
    "transition_matrix": "navy",
    "target": "black",
    "population": "crimson",
    "sequence_temperature": "teal",
    "sequence_population": "crimson",
}


def latest_result_path(experiment_name, results_root=DEFAULT_RESULTS_ROOT):
    """Return the newest saved result.json for one experiment."""
    results_root = Path(results_root)
    paths = list((results_root / experiment_name).glob("*/result.json"))
    paths.extend(results_root.glob(f"**/{experiment_name}/*/result.json"))
    if not paths:
        raise FileNotFoundError(f"No saved result.json found for experiment {experiment_name!r}.")
    unique_paths = list(dict.fromkeys(paths))
    return max(unique_paths, key=lambda path: path.stat().st_mtime)


def named_result_path(experiment_name, run_name, results_root=DEFAULT_RESULTS_ROOT):
    """
    Return result.json for a selected run folder.
    The run can be stored either directly under results_root/experiment_name or
    inside a grouped results folder such as results_root/ibm_fez_runs/experiment_name.
    """
    results_root = Path(results_root)
    run_path = Path(run_name)
    if run_path.is_file():
        return run_path
    if run_path.is_dir():
        result_path = run_path / "result.json"
        if result_path.exists():
            return result_path
    direct_path = results_root / experiment_name / run_name / "result.json"
    if direct_path.exists():
        return direct_path
    paths = list(results_root.glob(f"**/{experiment_name}/{run_name}/result.json"))
    if not paths:
        raise FileNotFoundError(
            f"No saved result.json found for experiment {experiment_name!r} "
            f"and run folder {run_name!r}."
        )
    return paths[0]


def load_latest_result(experiment_name, results_root=DEFAULT_RESULTS_ROOT):
    """Load the newest saved result artifact for one experiment."""
    return load_simulation_result(latest_result_path(experiment_name, results_root=results_root))


def load_result(experiment_name, results_root=DEFAULT_RESULTS_ROOT, run_name=None):
    """Load a selected run artifact, or the newest one if run_name is not provided."""
    if run_name is None:
        return load_latest_result(experiment_name, results_root=results_root)
    return load_simulation_result(named_result_path(experiment_name, run_name, results_root=results_root))


def plot_theory_summary(results_root=DEFAULT_RESULTS_ROOT):
    """Plot saved continuous and discrete analytical theory trajectories."""
    artifacts = {
        THEORY_CONTINUOUS: _try_load_latest(THEORY_CONTINUOUS, results_root),
        THEORY_DISCRETE: _try_load_latest(THEORY_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved theory results were found.")
    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    _plot_result_series(
        ax,
        artifacts.get(THEORY_CONTINUOUS),
        "Theory continuous",
        COLORS["theory_continuous"],
        "y",
        linewidth=4.0,
    )
    _plot_result_series(
        ax,
        artifacts.get(THEORY_DISCRETE),
        "Theory discrete",
        COLORS["theory_discrete"],
        "y",
        linestyle="--",
    )
    ax.axhline(config.temperature, linestyle="--", color=COLORS["target"], label=f"Thermal state T={config.temperature}")
    ax.set_title("Classical simulation: analytical thermalization model")
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)
    ax.legend()
    _autoscale_temperature_axis(ax, artifacts, config.temperature)
    fig.tight_layout()
    return fig, ax


def plot_stinespring_summary(results_root=DEFAULT_RESULTS_ROOT):
    """Plot saved Qiskit-backed continuous and discrete Stinespring trajectories."""
    artifacts = {
        STINESPRING_CONTINUOUS: _try_load_latest(STINESPRING_CONTINUOUS, results_root),
        STINESPRING_DISCRETE: _try_load_latest(STINESPRING_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved Stinespring results were found.")
    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    _plot_result_series(ax, artifacts.get(STINESPRING_CONTINUOUS), "Stinespring continuous exact", COLORS["stinespring_continuous"], "y", linewidth=4.0)
    _plot_result_series(ax, artifacts.get(STINESPRING_DISCRETE), "Stinespring discrete exact", COLORS["stinespring_discrete"], "y", "--",)
    _plot_result_series(ax, artifacts.get(STINESPRING_CONTINUOUS), "Stinespring continuous sampled on IBM Fez QPU", COLORS["sampled_continuous"], "y_q")
    _plot_result_series(ax, artifacts.get(STINESPRING_DISCRETE), "Stinespring discrete sampled on IBM Fez QPU", COLORS["sampled_discrete"], "y_q")
    ax.axhline(config.temperature, linestyle="--", color=COLORS["target"], label=f"Thermal state T={config.temperature}")
    ax.set_title("Stinespring thermalization trajectories")
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)
    ax.legend()
    _autoscale_temperature_axis(ax, artifacts, config.temperature)
    fig.tight_layout()
    return fig, ax


def plot_theory_combined(results_root=DEFAULT_RESULTS_ROOT):
    """Plot theory temperature and distance metrics in a single thesis-ready figure."""
    artifacts = {
        THEORY_CONTINUOUS: _try_load_latest(THEORY_CONTINUOUS, results_root),
        THEORY_DISCRETE: _try_load_latest(THEORY_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved theory results were found.")
    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax_temp, axes_distance = _new_combined_figure("Classical simulation: analytical thermalization model")
    _plot_result_series(
        ax_temp,
        artifacts.get(THEORY_CONTINUOUS),
        "Continuous",
        COLORS["theory_continuous"],
        "y",
        linewidth=3.2,
    )
    _plot_result_series(
        ax_temp,
        artifacts.get(THEORY_DISCRETE),
        "Discrete",
        COLORS["theory_discrete"],
        "y",
        linestyle="--",
    )
    ax_temp.axhline(config.temperature, linestyle="--", color=COLORS["target"], label=f"Thermal state T={config.temperature}")
    _finish_temperature_axis(ax_temp, "Temperature trajectory", artifacts, config.temperature)
    _plot_artifact_metric_series(
        axes_distance,
        artifacts.get(THEORY_CONTINUOUS),
        "Continuous",
        COLORS["theory_continuous"],
        "y",
        linewidth=3.2,
    )
    _plot_artifact_metric_series(
        axes_distance,
        artifacts.get(THEORY_DISCRETE),
        "Discrete",
        COLORS["theory_discrete"],
        "y",
        linestyle="--",
    )
    _finish_combined_figure(fig, ax_temp, axes_distance)
    return fig, (ax_temp, *axes_distance)


def plot_stinespring_models_combined(results_root=DEFAULT_RESULTS_ROOT):
    """Plot exact Stinespring temperature and distance metrics in one figure."""
    artifacts = {
        STINESPRING_EXACT_CONTINUOUS: _try_load_latest(STINESPRING_EXACT_CONTINUOUS, results_root),
        STINESPRING_EXACT_DISCRETE: _try_load_latest(STINESPRING_EXACT_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved exact Stinespring model results were found.")
    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax_temp, axes_distance = _new_combined_figure("Classical simulation: Stinespring dilation model")
    _plot_result_series(
        ax_temp,
        artifacts.get(STINESPRING_EXACT_CONTINUOUS),
        "Continuous",
        COLORS["stinespring_continuous"],
        "y",
        linewidth=3.2,
    )
    _plot_result_series(
        ax_temp,
        artifacts.get(STINESPRING_EXACT_DISCRETE),
        "Discrete",
        COLORS["stinespring_discrete"],
        "y",
        linestyle="--",
    )
    ax_temp.axhline(config.temperature, linestyle="--", color=COLORS["target"], label=f"Thermal state T={config.temperature}")
    _finish_temperature_axis(ax_temp, "Temperature trajectory", artifacts, config.temperature)
    _plot_artifact_metric_series(
        axes_distance,
        artifacts.get(STINESPRING_EXACT_CONTINUOUS),
        "Continuous",
        COLORS["stinespring_continuous"],
        "y",
        linewidth=3.2,
    )
    _plot_artifact_metric_series(
        axes_distance,
        artifacts.get(STINESPRING_EXACT_DISCRETE),
        "Discrete",
        COLORS["stinespring_discrete"],
        "y",
        linestyle="--",
    )
    _finish_combined_figure(fig, ax_temp, axes_distance)
    return fig, (ax_temp, *axes_distance)


def plot_stinespring_combined(results_root=DEFAULT_RESULTS_ROOT):
    """Plot sampled Stinespring temperature and distance metrics in one figure."""
    artifacts = {
        STINESPRING_CONTINUOUS: _try_load_latest(STINESPRING_CONTINUOUS, results_root),
        STINESPRING_DISCRETE: _try_load_latest(STINESPRING_DISCRETE, results_root),
    }
    artifacts = {name: artifact for name, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved Qiskit-backed Stinespring results were found.")
    config = _config_from_artifact(next(iter(artifacts.values())))
    fig, ax_temp, axes_distance = _new_combined_figure("FakeFez vs classical simulation: Stinespring dilation model")
    _plot_result_series(ax_temp, artifacts.get(STINESPRING_CONTINUOUS), "Continuous classical", COLORS["stinespring_continuous"], "y", linewidth=3.2)
    _plot_result_series(ax_temp, artifacts.get(STINESPRING_DISCRETE), "Discrete classical", COLORS["stinespring_discrete"], "y", linestyle="--")
    _plot_result_series(ax_temp, artifacts.get(STINESPRING_CONTINUOUS), "Continuous FakeFez", COLORS["sampled_continuous"], "y_q")
    _plot_result_series(ax_temp, artifacts.get(STINESPRING_DISCRETE), "Discrete FakeFez", COLORS["sampled_discrete"], "y_q", linestyle="--",)
    ax_temp.axhline(config.temperature, linestyle="--", color=COLORS["target"], label=f"Thermal state T={config.temperature}")
    _finish_temperature_axis(ax_temp, "Temperature trajectory", artifacts, config.temperature)
    _plot_artifact_metric_series(axes_distance, artifacts.get(STINESPRING_CONTINUOUS), "Continuous exact", COLORS["stinespring_continuous"], "y", linewidth=3.2)
    _plot_artifact_metric_series(axes_distance, artifacts.get(STINESPRING_DISCRETE), "Discrete exact", COLORS["stinespring_discrete"], "y", linestyle="--")
    _plot_artifact_metric_series(axes_distance, artifacts.get(STINESPRING_CONTINUOUS), "Continuous sampled", COLORS["sampled_continuous"], "y_q")
    _plot_artifact_metric_series(axes_distance, artifacts.get(STINESPRING_DISCRETE), "Discrete sampled", COLORS["sampled_discrete"], "y_q", linestyle="--")
    _finish_combined_figure(fig, ax_temp, axes_distance)
    return fig, (ax_temp, *axes_distance)


def plot_ce_final_temperatures(experiment_name=CE_GAIN_DAMP_FINAL, results_root=DEFAULT_RESULTS_ROOT, run_name=None):
    """Plot per-sequence final temperatures with shot-noise error bars when possible."""
    artifact = load_result(experiment_name, results_root=results_root, run_name=run_name)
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
    fig, (ax_temp, ax_p) = plt.subplots(2, 1, figsize=DOUBLE_FIGSIZE, sharex=True)
    ax_temp.bar(positions, temperatures, color=COLORS["sequence_temperature"], alpha=0.85, label="Sequence final temperature")
    if temp_error is not None:
        ax_temp.errorbar(positions, temperatures, yerr=temp_error, fmt="none", ecolor=COLORS["target"], capsize=3)
    ax_temp.axhline(config.temperature, color=COLORS["target"], linestyle="--", label=f"Thermal state T={config.temperature}")
    ax_temp.axhline(
        result["mixed_temperature"],
        color=COLORS["transition_matrix"],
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
    ax_p.bar(positions, p_excited, color=COLORS["sequence_population"], alpha=0.8, label="Sequence final excited population")
    if p_error is not None:
        ax_p.errorbar(positions, p_excited, yerr=p_error, fmt="none", ecolor=COLORS["target"], capsize=3)
    ax_p.axhline(result["mixed_p_excited"], color=COLORS["stinespring_continuous"], linestyle=":", linewidth=2, label="Weighted mixed p1")
    ax_p.set_ylabel("Excited population")
    ax_p.set_xlabel("Sequence")
    ax_p.set_ylim(0.0, 1.0)
    ax_p.grid(True, axis="y")
    ax_p.legend()
    ax_p.set_xticks(positions)
    ax_p.set_xticklabels([f"{label}\n{weight:.2e}" for label, weight in zip(labels, weights)])
    fig.tight_layout()
    return fig, (ax_temp, ax_p)


def plot_ce_ensemble_temperature_comparison(
    results_root=DEFAULT_RESULTS_ROOT,
    gain_damping_run=None,
    gain_idle_run=None,
    gain_damping_experiment=CE_GAIN_DAMP_FINAL,
    gain_idle_experiment=CE_GAIN_IDLE_FINAL,
    title_prefix="IBM Fez QPU simulation",
):
    """Compare final weighted temperatures for the two quasi-extreme ensemble methods."""
    artifacts = {
        "Gain-damping": _try_load_run(gain_damping_experiment, results_root, gain_damping_run),
        "Gain-idle": _try_load_run(gain_idle_experiment, results_root, gain_idle_run),
    }
    artifacts = {label: artifact for label, artifact in artifacts.items() if artifact is not None}
    if not artifacts:
        raise FileNotFoundError("No saved quasi-extreme ensemble results were found.")
    config = _config_from_artifact(next(iter(artifacts.values())))
    labels = list(artifacts.keys())
    temperatures = np.array(
        [artifact["result"]["mixed_temperature"] for artifact in artifacts.values()],
        dtype=float,
    )
    deviations = temperatures - config.temperature
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    bars = ax.bar(
        positions,
        temperatures,
        color=[COLORS["sequence_temperature"], COLORS["sequence_population"]][: len(labels)],
        alpha=0.85,
    )
    ax.axhline(
        config.temperature,
        color=COLORS["target"],
        linestyle="--",
        linewidth=1.5,
    )
    for bar, temperature, deviation in zip(bars, temperatures, deviations):
        ax.annotate(
            f"$\\Delta T={deviation:+.3f}$",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.011),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title(f"{title_prefix}: quasi-extreme ensemble comparison", pad=14)
    ax.set_ylabel("Temperature, T")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y")
    _set_temperature_ylim(ax, temperatures, config.temperature)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + 0.25 * (top - bottom))
    fig.tight_layout()
    return fig, ax


def plot_ce_fakefez_ensemble_temperature_comparison(
    results_root=DEFAULT_RESULTS_ROOT,
    gain_damping_run=None,
    gain_idle_run=None,
):
    """Compare final weighted temperatures for saved FakeFez ensemble results."""
    return plot_ce_ensemble_temperature_comparison(
        results_root=results_root,
        gain_damping_run=gain_damping_run,
        gain_idle_run=gain_idle_run,
        gain_damping_experiment=CE_GAIN_DAMP_FAKEFEZ_FINAL,
        gain_idle_experiment=CE_GAIN_IDLE_FAKEFEZ_FINAL,
        title_prefix="FakeFez simulation",
    )


def plot_ce_transition_matrix_combined(results_root=DEFAULT_RESULTS_ROOT, run_name=None):
    """Plot the transition-matrix trajectory and distance metrics in one figure."""
    artifact = load_result(CE_TRANSITION_MATRIX, results_root=results_root, run_name=run_name)
    config = _config_from_artifact(artifact)
    backend_name = _backend_name(artifact)
    thermal_p = _thermal_excited_population(config)
    x, p_excited = _ce_transition_matrix_population_trajectory(artifact)
    temperature = _temperature_from_population(p_excited, config)
    fig, ax_temp, axes_distance = _new_combined_figure(f"FakeFez simulation: quasi-extreme transition matrix model")
    ax_temp.plot(
        x,
        temperature,
        color=COLORS["transition_matrix"],
        linewidth=2.5,
        marker="o",
        markersize=4,
        label="Transition matrix",
    )
    ax_temp.axhline(config.temperature, linestyle="--", color=COLORS["target"], label=f"Thermal state T={config.temperature}")
    ax_temp.set_title("Temperature trajectory")
    ax_temp.set_xlabel("Time, t")
    ax_temp.set_ylabel("Temperature, T")
    ax_temp.grid(True)
    ax_temp.legend()
    _set_temperature_ylim(ax_temp, temperature, config.temperature)
    _plot_population_metric_series(
        axes_distance,
        x,
        p_excited,
        thermal_p,
        "Transition matrix",
        COLORS["transition_matrix"],
        linewidth=2.5,
    )
    _finish_combined_figure(fig, ax_temp, axes_distance)
    return fig, (ax_temp, *axes_distance)


def plot_all_saved_results(results_root=DEFAULT_RESULTS_ROOT):
    """Build all available high-level figures from saved JSON artifacts."""
    figures = {}
    # try:
    #     figures["theory"] = plot_theory_summary(results_root=results_root)
    # except FileNotFoundError:
    #     pass
    try:
        figures["theory_combined"] = plot_theory_combined(results_root=results_root)
    except FileNotFoundError:
        pass
    # try:
    #     figures["stinespring"] = plot_stinespring_summary(results_root=results_root)
    # except FileNotFoundError:
    #     pass
    try:
        figures["stinespring_combined"] = plot_stinespring_combined(results_root=results_root)
    except FileNotFoundError:
        pass
    try:
        figures["stinespring_models_combined"] = plot_stinespring_models_combined(results_root=results_root)
    except FileNotFoundError:
        pass
    try:
        figures["ce_transition_matrix_combined"] = plot_ce_transition_matrix_combined(results_root=results_root)
    except FileNotFoundError:
        pass
    # for experiment in (CE_GAIN_DAMP_FINAL, CE_GAIN_IDLE_FINAL):
    #     if _try_load_latest(experiment, results_root) is not None:
    #         figures[experiment] = plot_ce_final_temperatures(experiment, results_root=results_root)
    try:
        figures["ce_ensemble_temperature_comparison"] = plot_ce_ensemble_temperature_comparison(
            results_root=results_root
        )
    except FileNotFoundError:
        pass
    try:
        figures["ce_fakefez_ensemble_temperature_comparison"] = plot_ce_fakefez_ensemble_temperature_comparison(
            results_root=results_root
        )
    except FileNotFoundError:
        pass
    return figures


def _new_combined_figure(title):
    fig = plt.figure(figsize=COMBINED_FIGSIZE)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.18, 1.0), hspace=0.24, wspace=0.08)
    ax_temp = fig.add_subplot(grid[:, 0])
    ax_fidelity = fig.add_subplot(grid[0, 1])
    ax_trace = fig.add_subplot(grid[1, 1], sharex=ax_fidelity)
    fig.suptitle(title)
    ax_fidelity.set_title("Distance to thermal state")
    ax_fidelity.set_ylabel("Fidelity")
    ax_trace.set_ylabel("Trace distance")
    ax_trace.set_xlabel("Time, t")
    for ax in (ax_fidelity, ax_trace):
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    for ax in (ax_temp, ax_fidelity, ax_trace):
        ax.grid(True)
    return fig, ax_temp, (ax_fidelity, ax_trace)


def _finish_temperature_axis(ax, title, artifacts, thermal_temperature):
    ax.set_title(title)
    ax.set_xlabel("Time, t")
    ax.set_ylabel("Temperature, T")
    ax.grid(True)
    ax.legend()
    _autoscale_temperature_axis(ax, artifacts, thermal_temperature)


def _finish_combined_figure(fig, ax_temp, axes_distance):
    axes_distance[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes_distance[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes_distance[1].set_ylim(bottom=0.0)
    _add_combined_legend(fig, ax_temp)
    for ax in (ax_temp, *axes_distance):
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    ax_temp.ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.11, top=0.80, wspace=0.08, hspace=0.24)


def _add_combined_legend(fig, reference_ax):
    handles, labels = reference_ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    fig.legend(
        unique.values(),
        unique.keys(),
        loc="upper center",
        ncol=len(unique),
        frameon=True,
        bbox_to_anchor=(0.5, 0.92),
        columnspacing=1.6,
        handlelength=2.2,
        handletextpad=0.5,
        fontsize=9,
        edgecolor="0.82",
        facecolor="white",
        framealpha=0.9,
        fancybox=False,
        borderpad=0.35,
    )


def _plot_artifact_metric_series(axes, artifact, label, color, y_key, linestyle='-', linewidth=2.0):
    if artifact is None or y_key not in artifact["result"]:
        return
    result = artifact["result"]
    config = _config_from_artifact(artifact)
    thermal_p = _thermal_excited_population(config)
    x = _array(result["x"])
    p_excited = _population_from_temperature(_array(result[y_key]), config)
    _plot_population_metric_series(axes, x, p_excited, thermal_p, label, color, linestyle=linestyle, linewidth=linewidth)


def _plot_population_metric_series(
    axes,
    x,
    p_excited,
    thermal_p,
    label,
    color,
    p_error=None,
    p_trajectories=None,
    linestyle="-",
    linewidth=2.0,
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
                marker="o",
                markersize=4,
                linewidth=2.5,
                alpha=0.45,
            )
            ax_trace.plot(
                x,
                _diagonal_trace_distance_to_thermal(trajectory, thermal_p),
                color="0.75",
                marker="o",
                markersize=4,
                linewidth=2.5,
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
    ax_fidelity.plot(x, fidelity, linestyle=linestyle, linewidth=linewidth, color=color, label=label)
    ax_trace.plot(x, trace_distance, linestyle=linestyle, linewidth=linewidth, color=color, label=label)


def _try_load_latest(experiment_name, results_root):
    try:
        return load_latest_result(experiment_name, results_root=results_root)
    except FileNotFoundError:
        return None


def _try_load_run(experiment_name, results_root, run_name=None):
    try:
        return load_result(experiment_name, results_root=results_root, run_name=run_name)
    except FileNotFoundError:
        return None


def _plot_result_series(ax, artifact, label, color, y_key, linestyle="-", linewidth=2.0):
    if artifact is None or y_key not in artifact["result"]:
        return
    result = artifact["result"]
    ax.plot(_array(result["x"]), _array(result[y_key]), linestyle, linewidth=linewidth, color=color, label=label)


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


def _temperature_from_population(p_excited, config):
    p = np.clip(np.asarray(p_excited, dtype=float), 0.0, 1.0)
    temperature = np.full_like(p, np.inf, dtype=float)
    ground_state = p <= 0.0
    finite = (p > 0.0) & (p < 0.5)
    temperature[ground_state] = 0.0
    energy_scale = config.h_bar * config.omega / config.k_b
    temperature[finite] = energy_scale / np.log((1.0 - p[finite]) / p[finite])
    return temperature


def _ce_transition_matrix_population_trajectory(artifact):
    result = artifact["result"]
    config = _config_from_artifact(artifact)
    transition_matrix = _array(result["transition_matrix"])
    time_step = float(result.get("time_step", 10 ** config.time_step_exponent))
    populations = np.array([1.0, 0.0], dtype=float)
    p_excited = [populations[1]]
    for _ in range(config.n_steps):
        populations = transition_matrix @ populations
        p_excited.append(populations[1])
    x = np.linspace(0, config.n_steps * time_step, config.n_steps + 1)
    return x, np.array(p_excited, dtype=float)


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


def _set_temperature_ylim(ax, *series):
    values = [value for item in series for value in (item if hasattr(item, "__iter__") else [item])]
    y_min = min(values)
    y_max = max(values)
    padding = (y_max - y_min) * 0.1 if y_max != y_min else max(abs(y_max) * 0.1, 0.1)
    ax.set_ylim(min(0, y_min - padding), y_max + padding)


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
