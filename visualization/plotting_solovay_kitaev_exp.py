"""
Plotting helpers for exact heating/cooling and heating/delay sequence enumeration.
"""

import matplotlib.pyplot as plt

from TFG.core.config import DEFAULT_CONFIG
from TFG.visualization.plotting_theory import DOUBLE_FIGSIZE, _set_temperature_ylim


def _format_weight(weight):
    return f"{weight:.3e}"


def plot_solovay_kitaev_HC_exact(backend, mixed_temperature, mixed_p_excited, sequence_data, config=DEFAULT_CONFIG):
    """
    Plot final observables for all enumerated heating/cooling sequences and their weighted mixture.
    """
    labels = [item["sequence"] for item in sequence_data]
    temperatures = [item["temperature"] for item in sequence_data]
    p_excited = [item["p_excited"] for item in sequence_data]
    weights = [item["weight"] for item in sequence_data]
    positions = list(range(len(sequence_data)))

    fig, (ax_temp, ax_p) = plt.subplots(2, 1, figsize=DOUBLE_FIGSIZE, sharex=True)

    ax_temp.bar(positions, temperatures, color="teal", alpha=0.85, label="Sequence final temperature")
    ax_temp.axhline(config.temperature, color="black", linestyle="--", label=f"Thermal state temperature $T = {config.temperature}$")
    ax_temp.axhline(
        mixed_temperature,
        color="navy",
        linestyle=":",
        linewidth=2,
        label=f"{backend.name} weighted mixed temperature",
    )
    ax_temp.set_ylabel("Temperature, $T$")
    ax_temp.set_title("Solovay-Kitaev heating/cooling exact sequence enumeration")
    _set_temperature_ylim(ax_temp, temperatures, config.temperature, mixed_temperature)
    ax_temp.grid(True, axis="y")
    ax_temp.legend()

    bars = ax_p.bar(positions, p_excited, color="crimson", alpha=0.8, label="Sequence final excited population")
    ax_p.axhline(
        mixed_p_excited,
        color="darkred",
        linestyle=":",
        linewidth=2,
        label=f"{backend.name} weighted mixed excited population",
    )
    ax_p.set_ylabel("Excited population")
    ax_p.set_xlabel("Sequence")
    ax_p.set_ylim(0.0, 1.0)
    ax_p.grid(True, axis="y")
    ax_p.legend()

    ax_p.set_xticks(positions)
    ax_p.set_xticklabels([f"{label}\n{_format_weight(weight)}" for label, weight in zip(labels, weights)])

    for bar, value in zip(bars, p_excited):
        ax_p.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(0.98, value + 0.03),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    return fig, (ax_temp, ax_p)


def plot_solovay_kitaev_HD_exact(backend, mixed_temperature, mixed_p_excited, sequence_data, config=DEFAULT_CONFIG):
    """
    Plot final observables for all enumerated heating/delay sequences and their weighted mixture.
    """
    labels = [item["sequence"] for item in sequence_data]
    temperatures = [item["temperature"] for item in sequence_data]
    p_excited = [item["p_excited"] for item in sequence_data]
    weights = [item["weight"] for item in sequence_data]
    positions = list(range(len(sequence_data)))

    fig, (ax_temp, ax_p) = plt.subplots(2, 1, figsize=DOUBLE_FIGSIZE, sharex=True)

    ax_temp.bar(positions, temperatures, color="crimson", alpha=0.85, label="Sequence final temperature")
    ax_temp.axhline(config.temperature, color="black", linestyle="--", label=f"Thermal state temperature $T = {config.temperature}$")
    ax_temp.axhline(
        mixed_temperature,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"{backend.name} weighted mixed temperature",
    )
    ax_temp.set_ylabel("Temperature, $T$")
    ax_temp.set_title("Solovay-Kitaev heating/delay exact sequence enumeration")
    _set_temperature_ylim(ax_temp, temperatures, config.temperature, mixed_temperature)
    ax_temp.grid(True, axis="y")
    ax_temp.legend()

    bars = ax_p.bar(positions, p_excited, color="darkgreen", alpha=0.8, label="Sequence final excited population")
    ax_p.axhline(
        mixed_p_excited,
        color="green",
        linestyle=":",
        linewidth=2,
        label=f"{backend.name} weighted mixed excited population",
    )
    ax_p.set_ylabel("Excited population")
    ax_p.set_xlabel("Sequence")
    ax_p.set_ylim(0.0, 1.0)
    ax_p.grid(True, axis="y")
    ax_p.legend()

    ax_p.set_xticks(positions)
    ax_p.set_xticklabels([f"{label}\n{_format_weight(weight)}" for label, weight in zip(labels, weights)])

    for bar, value in zip(bars, p_excited):
        ax_p.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(0.98, value + 0.03),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    return fig, (ax_temp, ax_p)
