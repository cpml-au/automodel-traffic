"""Raise low-density speeds without changing congested speeds."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = "1 + lift * maximum(1 - (rho / 0.32)**2, 0)**2"


def multiplier(rho, parameters):
    """Taper a nonnegative lift to zero at 0.32 with a continuous slope.

    The gain decreases across the flat free-flow branch of the triangular
    diagram. A zero lift leaves the original diagram unchanged.
    """
    (lift,) = parameters
    taper = jnp.maximum(1 - (rho.coeffs / 0.32) ** 2, 0) ** 2
    return C.CochainP0(rho.complex, 1 + lift * taper)
