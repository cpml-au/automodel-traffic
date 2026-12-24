"""Braking in response to a relative downstream density change."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "1 - 0.5 * tanh(brake * (log(0.5 + ahead(rho)) - log(0.5 + rho)))"
SPATIAL = True


def multiplier(rho, parameters):
    """Difference shifted log densities along each outgoing road edge.

    The shift keeps the logarithm finite at zero density. The last node has
    zero difference and the full correction vanishes at zero gain.
    """
    (brake,) = parameters
    transformed = jnp.log(0.5 + rho.coeffs.ravel())
    change = jnp.pad(jnp.diff(transformed), (0, 1))
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(brake * change))
