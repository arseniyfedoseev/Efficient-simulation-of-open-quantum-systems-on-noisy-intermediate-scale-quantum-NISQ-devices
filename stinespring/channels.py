"""
Channel-level helpers for exact Stinespring updates on diagonal states.
"""

import numpy as np

from TFG.stinespring.dilation import exact_output_state
from TFG.pipeline.layout import GROUND_STATE, EXCITED_STATE


def exact_basis_channel(unitary):
    """
    Evaluate the exact channel action on computational-basis system inputs |0> and |1>.

    Args:
        unitary: 8x8 Stinespring unitary

    Returns:
        dictionary with exact output states for inputs 0 and 1
    """
    return {
        "output_state_0": exact_output_state(unitary, GROUND_STATE),
        "output_state_1": exact_output_state(unitary, EXCITED_STATE),
    }


def iterate_diagonal_channel(initial_state, output_state_0, output_state_1, n_steps):
    """
    Iterate a channel on diagonal states by propagating computational-basis populations.

    Args:
        initial_state: initial 2x2 diagonal system density matrix
        output_state_0: channel output for input |0><0|
        output_state_1: channel output for input |1><1|
        n_steps: number of repeated channel applications

    Returns:
        list of diagonal system density matrices from step 0 through step n_steps
    """
    states = [np.asarray(initial_state, dtype=complex)]
    current_state = states[0]

    for _ in range(n_steps):
        p0 = np.real(current_state[0, 0])
        p1 = np.real(current_state[1, 1])
        current_state = p0 * output_state_0 + p1 * output_state_1
        states.append(current_state)

    return states
