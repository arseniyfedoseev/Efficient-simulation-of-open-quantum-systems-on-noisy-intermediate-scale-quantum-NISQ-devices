"""
Plotting helpers for the Stinespring thermalization models.
"""

import matplotlib.pyplot as plt

from TFG.core.config import DEFAULT_CONFIG
from TFG.visualization.plotting_theory import SINGLE_FIGSIZE, _set_temperature_ylim


def _final_temperature(series):
    return series[-1]


def plot_stinespring_continuous_exact(x, y, config=DEFAULT_CONFIG):
    """
    Plot the exact temperature trajectory for the continuous Stinespring model.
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
        label="Continuous Stinespring exact",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Continuous Stinespring exact")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax


def plot_stinespring_continuous_qiskit(backend, x, y_q, config=DEFAULT_CONFIG):
    """
    Plot the sampled temperature trajectory for the continuous Stinespring model.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = _final_temperature(y_q)

    ax.plot(
        x,
        y_q,
        "-",
        linewidth=2.5,
        color="darkviolet",
        markersize=5,
        label=f"Continuous Stinespring sampled using backend={backend.name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Continuous Stinespring sampled")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y_q, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax


def plot_stinespring_continuous_comparison(backend, x, y, y_q, config=DEFAULT_CONFIG):
    """
    Plot exact and sampled continuous Stinespring trajectories on the same axes.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = max(_final_temperature(y), _final_temperature(y_q))

    ax.plot(x, y, "-", linewidth=2.5, color="crimson", markersize=5, label="Exact")
    ax.plot(
        x,
        y_q,
        "-",
        linewidth=2.5,
        color="darkviolet",
        markersize=5,
        label=f"Sampled on {backend.name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Continuous Stinespring comparison")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, y_q, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax


def plot_stinespring_discrete_exact(x, y, config=DEFAULT_CONFIG):
    """
    Plot the exact temperature trajectory for the discrete Stinespring model.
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
        label="Discrete Stinespring exact",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Discrete Stinespring exact")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax


def plot_stinespring_discrete_qiskit(backend, x, y_q, config=DEFAULT_CONFIG):
    """
    Plot the sampled temperature trajectory for the discrete Stinespring model.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = _final_temperature(y_q)

    ax.plot(
        x,
        y_q,
        "-",
        linewidth=2.5,
        color="teal",
        markersize=5,
        label=f"Discrete Stinespring sampled using backend={backend.name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Discrete Stinespring sampled")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y_q, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax


def plot_stinespring_discrete_comparison(backend, x, y, y_q, config=DEFAULT_CONFIG):
    """
    Plot exact and sampled discrete Stinespring trajectories on the same axes.
    """
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    final_temperature = max(_final_temperature(y), _final_temperature(y_q))

    ax.plot(x, y, "-", linewidth=2.5, color="teal", markersize=5, label="Exact")
    ax.plot(
        x,
        y_q,
        "-",
        linewidth=2.5,
        color="forestgreen",
        markersize=5,
        label=f"Sampled on {backend.name}",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Discrete Stinespring comparison")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, y_q, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax
