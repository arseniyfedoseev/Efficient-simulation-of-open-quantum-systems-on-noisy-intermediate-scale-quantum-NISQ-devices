"""
Thermal channel parameters and Kraus operators.
"""

import numpy as np

from TFG.core.config import DEFAULT_CONFIG
from TFG.core.thermal import n_distribution


def damping_parameters(time, config=DEFAULT_CONFIG, temperature=None):
    """
    Calculate the damping probability and thermal equilibrium population.

    Args:
        time: evolution time
        config: simulation configuration
        temperature: optional bath-temperature override

    Returns:
        tuple of (damp_probability, p_0), where p_0 is the ground-state
        equilibrium population
    """
    n_be = n_distribution(config=config, temperature=temperature)
    damp_probability = 1 - np.exp(-config.gamma * (2 * n_be + 1) * time)
    p_0 = (n_be + 1) / (2 * n_be + 1)

    return damp_probability, p_0


def thermal_kraus_operators(time, config=DEFAULT_CONFIG, temperature=None):
    """
    Construct Kraus operators for the generalized amplitude damping channel.

    Args:
        time: evolution time
        config: simulation configuration
        temperature: optional bath-temperature override

    Returns:
        Kraus operators as an array of shape (4, 2, 2)
    """
    kraus_operators = np.zeros((4, 2, 2), dtype=complex)
    damp_probability, p_0 = damping_parameters(time, config=config, temperature=temperature)

    kraus_operators[0] = np.sqrt(p_0) * np.array(
        [[1, 0], [0, np.sqrt(1 - damp_probability)]], dtype=complex
    )
    kraus_operators[1] = np.sqrt(p_0) * np.array(
        [[0, np.sqrt(damp_probability)], [0, 0]], dtype=complex
    )
    kraus_operators[2] = np.sqrt(1 - p_0) * np.array(
        [[np.sqrt(1 - damp_probability), 0], [0, 1]], dtype=complex
    )
    kraus_operators[3] = np.sqrt(1 - p_0) * np.array(
        [[0, 0], [np.sqrt(damp_probability), 0]], dtype=complex
    )

    return kraus_operators
