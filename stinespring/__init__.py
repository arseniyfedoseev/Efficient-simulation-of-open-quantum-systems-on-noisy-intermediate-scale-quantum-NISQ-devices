"""
Stinespring-based thermalization models.
The public entry points are `continuous.dilation_continuous_fakefez` and
`discrete.dilation_discrete_fakefez`. Lower-level modules contain the
layout, dilation, circuit-building, execution, and exact channel helpers used by
those two model drivers.
"""

__all__ = [
    "continuous",
    "discrete",
]
