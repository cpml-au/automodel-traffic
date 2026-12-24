"""Amplify the forward braking signal where local density is low."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1.5 - 0.5 * exp(tanh(brake * (1 + 1 / (1 + 16 * rho ** 2))"
    " * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Double the gain at zero density and halve the extra gain at 0.25.

    Extend endpoint densities as constants and damp the response to an
    incoming change. The exponential keeps the multiplier above 1.5 - e/2.
    Zero gain gives a multiplier of one.
    """
    (brake,) = parameters
    squared = rho.coeffs.ravel() ** 2
    edge = jnp.pad(jnp.diff(squared), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    gain = brake * (1 + 1 / (1 + 16 * squared))
    response = gain * forward / (1 + 16 * edge[:-2] ** 2)
    return C.CochainP0(rho.complex, 1.5 - 0.5 * jnp.exp(jnp.tanh(response)))
