import numpy as np
from scipy.linalg import expm

from TFG.core.config import DEFAULT_CONFIG
from TFG.core.operators import sigma_basis


def hamiltonian(config=DEFAULT_CONFIG):
    """
    Calculate the Hamiltonian of a two-level system as H = - 1/2 h_bar * omega * sigma_z.

    Args:
        omega: Qubit transition frequency.

    Returns:
        Hamiltonian matrix.
    """
    return -0.5 * config.h_bar * config.omega * sigma_basis[3]


def n_distribution(config=DEFAULT_CONFIG, temperature=None):
    """
    Calculate the thermal occupation number n(omega, T).

    Args:
        omega: Qubit transition frequency.
        temperature: Bath temperature.

    Returns:
        Mean Bose-Einstein occupation number.
    """
    bath_temperature = config.temperature if temperature is None else temperature
    return 1 / (np.exp(config.h_bar * config.omega / (config.k_b * bath_temperature)) - 1)


def thermal_state(temp, config=DEFAULT_CONFIG):
    """
    Calculate the Gibbs thermal state of a two-level system.

    Args:
        temp: Gibbs thermal state's temperature.

    Returns:
        Thermal density matrix at the given temperature.
    """
    exponent = -hamiltonian(config) / (config.k_b * temp)
    unnormalized_state = expm(exponent)
    return unnormalized_state / np.trace(unnormalized_state)


def estimate_temperature(density_matrix, eps=1e-10, config=DEFAULT_CONFIG):
    """
    Estimate the temperature from the diagonal of a two-level density matrix.

    Args:
        density_matrix: Density matrix in the energy eigenbasis.
        eps: Numerical tolerance used to detect pure and maximally mixed states.

    Returns:
        Estimated absolute effective temperature.
        Returns 0 for pure energy eigenstates and
        np.inf for the maximally mixed state.
    """
    p0 = float(np.real(density_matrix[0, 0]))
    p1 = float(np.real(density_matrix[1, 1]))

    if p1 <= eps and p0 >= 1 - eps:
        return 0.0

    if p0 <= eps and p1 >= 1 - eps:
        return 0.0

    if abs(p0 - p1) <= eps:
        return np.inf

    return config.h_bar * config.omega / (config.k_b * np.log(p0 / p1))
