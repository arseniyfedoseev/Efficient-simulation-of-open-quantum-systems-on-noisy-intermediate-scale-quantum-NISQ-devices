"""
Plotting helpers for the Solovay-Kitaev thermalization experiments.
"""

import matplotlib.pyplot as plt

from TFG.core.config import DEFAULT_CONFIG
from TFG.visualization.plotting_theory import SINGLE_FIGSIZE, _set_temperature_ylim


def _final_temperature(series):
    return series[-1]


def _add_excited_population_axis(ax, x, p_excited):
    ax_p = ax.twinx()
    ax_p.plot(x, p_excited, "--", color="crimson", linewidth=1.5, label="Excited population")
    ax_p.set_ylabel("Excited population")
    ax_p.set_ylim(0.0, 1.0)
    return ax_p


def _combine_legends(ax, ax_p):
    handles, labels = ax.get_legend_handles_labels()
    handles_p, labels_p = ax_p.get_legend_handles_labels()
    ax.legend(handles + handles_p, labels + labels_p)


def plot_solovay_kitaev_transition_matrix(backend_name, shots, x, y, p_excited, config=DEFAULT_CONFIG):
    """
    Plot the sampled trajectory for the transition matrix SK approximation.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = _final_temperature(y)

    ax.plot(
        x,
        y,
        "-",
        linewidth=2.5,
        color="teal",
        markersize=5,
        label=f"SK on {int(shots)} shots using backend={backend_name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Solovay-Kitaev using Transition matrix")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax_p = _add_excited_population_axis(ax, x, p_excited)
    _combine_legends(ax, ax_p)
    ax.grid(True)

    return fig, ax


def plot_solovay_kitaev_HC(backend, x, y, p_excited, config=DEFAULT_CONFIG):
    """
    Plot the sampled trajectory for the heating/cooling sequence experiment.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = _final_temperature(y)

    ax.plot(
        x,
        y,
        "-",
        linewidth=2.5,
        color="teal",
        markersize=5,
        label=f"SK with heating/cooling sequence using backend={backend.name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Solovay-Kitaev heating/cooling sequence")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax_p = _add_excited_population_axis(ax, x, p_excited)
    _combine_legends(ax, ax_p)
    ax.grid(True)

    return fig, ax


def plot_solovay_kitaev_HD(backend, x, y, p_excited, config=DEFAULT_CONFIG):
    """
    Plot the sampled trajectory for the heating/delay sequence experiment.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = _final_temperature(y)

    ax.plot(
        x,
        y,
        "-",
        linewidth=2.5,
        color="crimson",
        markersize=5,
        label=f"SK with heating/delay sequence using backend={backend.name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Solovay-Kitaev heating/delay sequence")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax_p = _add_excited_population_axis(ax, x, p_excited)
    _combine_legends(ax, ax_p)
    ax.grid(True)

    return fig, ax
