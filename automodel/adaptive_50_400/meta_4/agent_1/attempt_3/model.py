"""Combine a quadratic contact near capacity with braking in dense traffic."""

from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = "1 + scale * (rho - 0.27) ** 2 * (0.43 - rho) / (0.05 + (rho - 0.43) ** 2)"


def multiplier(rho, parameters):
    """Keep the original speed and slope at 0.27 and reverse the lift at 0.43.

    The denominator moderates changes far from the sign change. Setting the
    scale to zero recovers the original diagram.
    """
    (scale,) = parameters
    x = rho.coeffs
    factor = 1 + scale * (x - 0.27) ** 2 * (0.43 - x) / (0.05 + (x - 0.43) ** 2)
    return C.CochainP0(rho.complex, factor)
