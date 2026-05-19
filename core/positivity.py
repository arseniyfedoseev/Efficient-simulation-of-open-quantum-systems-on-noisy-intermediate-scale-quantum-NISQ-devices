import cvxpy as cp
import numpy as np


def minimum_eigenvalue_sdp(matrix, precision):
    """
    Estimate the minimum eigenvalue of a Hermitian matrix using semidefinite programming.

    Args:
        matrix: Hermitian matrix to be tested
        precision: decimal precision used to round small numerical values to zero

    Returns:
        estimated minimum eigenvalue
    """
    dimension = matrix.shape[0]
    lambda_var = cp.Variable()

    constraints = [matrix - lambda_var * np.eye(dimension) >> 0]
    problem = cp.Problem(cp.Maximize(lambda_var), constraints)
    problem.solve(solver=cp.SCS)

    effective_precision = max(abs(int(precision)), 0)
    if np.abs(lambda_var.value) < 10 ** (-2 * effective_precision):
        return 0

    return lambda_var.value
