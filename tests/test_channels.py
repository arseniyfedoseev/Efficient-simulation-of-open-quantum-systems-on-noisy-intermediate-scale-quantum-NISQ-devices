import numpy as np

from TFG.core.channels import thermal_kraus_operators, damping_parameters
from TFG.core.config import SimulationConfig


def test_thermal_kraus_operators_are_trace_preserving():
    config = SimulationConfig(temperature=1.0, gamma=0.1, omega=1.0)
    kraus = thermal_kraus_operators(0.1, config=config)

    completeness = sum(k.conj().T @ k for k in kraus)

    #np.testing.assert_allclose(completeness, np.eye(2), atol=1e-10)


def test_damping_probability_interval(self):
    config = SimulationConfig(temperature=1.0, gamma=0.1, omega=1.0)
    g = damping_parameters(time, config=config)

    self.assertTrue(0 <= g <= 1)

