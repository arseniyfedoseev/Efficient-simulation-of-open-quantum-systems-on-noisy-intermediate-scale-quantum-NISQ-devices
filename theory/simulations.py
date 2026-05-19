"""
Continuous-time and discrete-time analytical models for single-qubit thermalization.
"""

import numpy as np

from TFG.core.config import DEFAULT_CONFIG
from TFG.core.positivity import minimum_eigenvalue_sdp
from TFG.core.thermal import estimate_temperature
from TFG.theory.dynamics import discrete_propagator, liouvillian_matrix, continuous_propagator, choi_matrix, \
    kraus_creation


def continuous_temperature_at_time(time, config=DEFAULT_CONFIG):
    """
    Evaluates the continuous analytical model at a single evolution time.

    Args:
        time: evolution time

    Returns:
        estimated system temperature at time t
    """
    liouvillian = liouvillian_matrix(config=config)
    propagator = continuous_propagator(liouvillian, time)
    choi = choi_matrix(propagator)
    kraus_operators = kraus_creation(choi)
    '''
    print("sum(K^dag K) = 1:",
          np.all(np.round(sum(K.conj().T @ K for K in kraus_operators), config.time_step_exponent * 2) == np.eye(2)))
    '''
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    rho = sum(operator @ rho @ operator.T.conj() for operator in kraus_operators)

    return estimate_temperature(rho, config=config)


def continuous_temperature_trajectory(t_initial, t_final, points, config=DEFAULT_CONFIG):
    """
    Evaluate the continuous analytical model on a uniform time grid.

    Args:
        t_initial: initial time
        t_final: final time
        points: number of subintervals in the grid

    Returns:
        dictionary with the target temperature, time grid, and temperatures
    """
    x = np.linspace(t_initial, t_final, points + 1)
    y = np.zeros(points + 1, dtype=complex)

    for index, time in enumerate(x):
        y[index] = continuous_temperature_at_time(time, config=config)

    return {
        "th_state_temperature": config.temperature,
        "x": x,
        "y": y,
    }

def discrete_temperature_trajectory(points, config=DEFAULT_CONFIG):
    """
    Evaluate the discrete analytical model using Euler-stepped channel updates.

    Args:
        config.time_step_exponent: exponent defining the timestep as 10**config.time_step_exponent
        points: number of repeated channel applications

    Returns:
        dictionary with the target temperature, time grid, and temperatures
    """
    t = 10 ** config.time_step_exponent
    liouvillian = liouvillian_matrix(config=config)
    propagator = discrete_propagator(liouvillian, t)
    choi = choi_matrix(propagator)

    if minimum_eigenvalue_sdp(choi, config.time_step_exponent) <= 0:
        print("Choi matrix is not CP")
        return -1
    kraus_operators = kraus_creation(choi)

    '''
    print("sum(K^dag K) = 1:",
          np.all(np.round(sum(K.conj().T @ K for K in kraus_operators), config.time_step_exponent * 2) == np.eye(2)))
    '''
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    y = np.zeros(points + 1, dtype=complex)
    y[0] = 0

    for step in range(1, points + 1):
        rho = sum(operator @ rho @ operator.T.conj() for operator in kraus_operators)
        y[step] = estimate_temperature(rho, config=config)

    x = np.linspace(0, t * points, points + 1)
    return {
        "x": x,
        "y": y,
    }
