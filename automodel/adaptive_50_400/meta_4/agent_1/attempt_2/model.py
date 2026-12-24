"""Preserve speed and its density derivative at the reference density."""

from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = "1 + curvature * (rho - 0.30) ** 2"


def multiplier(rho, parameters):
    """Raise speeds on both sides of 0.30 with a quadratic correction.

    Zero curvature restores the original diagram. Positive curvature gives
    a smaller change near the reference than a linear departure would.
    """
    (curvature,) = parameters
    factor = 1 + curvature * (rho.coeffs - 0.30) ** 2
    return C.CochainP0(rho.complex, factor)
