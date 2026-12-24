"""Change the speed slope above the start of dense congestion."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(slope * maximum(rho - 0.45, 0))"
SPATIAL = False


def multiplier(rho, parameters):
    """Preserve speeds through 0.45 and vary log speed linearly above it.

    A zero slope gives the original diagram at every density. The
    exponential keeps the multiplier positive for either sign of slope.
    """
    (slope,) = parameters
    excess = jnp.maximum(rho.coeffs - 0.45, 0)
    return C.CochainP0(rho.complex, jnp.exp(slope * excess))
