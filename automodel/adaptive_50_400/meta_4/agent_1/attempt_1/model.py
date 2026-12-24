"""Steepen the speed curve across a reference density of 0.30."""

from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = "(1 + slope * 0.30) / (1 + slope * rho)"


def multiplier(rho, parameters):
    """Raise speeds below the reference and lower them above it.

    A nonnegative slope preserves a nonincreasing speed curve. Zero slope
    restores the original diagram.
    """
    (slope,) = parameters
    factor = (1 + slope * 0.30) / (1 + slope * rho.coeffs)
    return C.CochainP0(rho.complex, factor)
