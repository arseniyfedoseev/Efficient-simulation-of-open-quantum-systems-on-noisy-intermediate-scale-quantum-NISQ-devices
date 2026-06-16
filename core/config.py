"""
Configuration objects for physical constants and simulation runs.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SimulationConfig:
    """
    Parameters that define one simulation run.
    """

    temperature: float = 1.0
    time_step_exponent: float = -1.0
    n_steps: int = 10
    omega: float = 1.0
    gamma: float = 0.1
    h_bar: float = 1.0
    k_b: float = 1.0

    @property
    def time_step(self):
        return 10 ** self.time_step_exponent

    @property
    def total_time(self):
        return self.time_step * self.n_steps

    def with_temperature(self, temperature):
        return replace(self, temperature=temperature)


DEFAULT_CONFIG = SimulationConfig()


def temperature():
    return None