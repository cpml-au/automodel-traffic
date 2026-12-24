"""Braking in response to a downstream rise in squared density."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "1 - 0.5 * tanh(brake * (ahead(rho) ** 2 - rho ** 2))"
SPATIAL = True


def multiplier(rho, parameters):
    """Use each outgoing edge difference, with zero at the last node.

    The multiplier is bounded between 0.5 and 1.5 and equals one at zero gain.
    """
    (brake,) = parameters
    squared = C.CochainP0(rho.complex, rho.coeffs**2)
    change = jnp.pad(C.coboundary(squared).coeffs.ravel(), (0, 1))
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(brake * change))
