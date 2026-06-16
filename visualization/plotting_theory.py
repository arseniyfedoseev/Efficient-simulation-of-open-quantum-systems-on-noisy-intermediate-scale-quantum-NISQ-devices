"""
Plotting helpers for the analytical thermalization models.
"""

import matplotlib.pyplot as plt

from TFG.core.config import DEFAULT_CONFIG


SINGLE_FIGSIZE = (6.4, 4.2)
DOUBLE_FIGSIZE = (6.4, 5.2)
COMBINED_FIGSIZE = (9.2, 4.8)


def _final_temperature(series):
    return series[-1]


def _set_temperature_ylim(ax, *series):
    values = [value for item in series for value in (item if hasattr(item, "__iter__") else [item])]
    y_min = min(values)
    y_max = max(values)
    padding = (y_max - y_min) * 0.1 if y_max != y_min else max(abs(y_max) * 0.1, 0.1)
    ax.set_ylim(min(0, y_min - padding), y_max + padding)


def plot_math_discrete(x, y, config=DEFAULT_CONFIG):
    """
    Plot the temperature trajectory for the discrete classical model.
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
        label="Discrete mathematical model",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Discrete classical simulation")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax


def plot_math_continuous(x, y, config=DEFAULT_CONFIG):
    """
    Plot the temperature trajectory for the continuous classical model.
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
        label="Continuous mathematical model",
    )
    ax.axhline(y=config.temperature, linestyle="--", color="black", label=f"Thermal state temperature $T = {config.temperature}$")
    ax.set_title("Continuous classical simulation")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Temperature, $T$")
    _set_temperature_ylim(ax, y, config.temperature, final_temperature)
    ax.legend()
    ax.grid(True)

    return fig, ax
