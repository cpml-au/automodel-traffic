"""Estimate the slope of squared density at the next downstream node."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 - 0.5 * tanh(brake * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (rho ** 2 - behind(rho) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Add half the centered second difference to the outgoing edge slope.

    Endpoint densities extend as constants. The slope looks ahead by
    one node, with a flux reduction of at most half for positive slopes.
    A gain of zero returns the identity.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (1, 1))
    slope = 1.5 * edge[1:] - 0.5 * edge[:-1]
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(brake * slope))
