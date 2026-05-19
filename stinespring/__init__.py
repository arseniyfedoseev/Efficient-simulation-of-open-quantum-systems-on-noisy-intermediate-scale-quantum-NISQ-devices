"""
Stinespring-based thermalization models.

The public entry points are `continuous.stinespring_dilation_continuous` and
`discrete.stinespring_dilation_discrete`. Lower-level modules contain the
layout, dilation, circuit-building, execution, and exact channel helpers used by
those two model drivers.
"""

__all__ = [
    "continuous",
    "discrete",
]
