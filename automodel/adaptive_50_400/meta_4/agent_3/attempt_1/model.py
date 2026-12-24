"""Respond to a damped forward derivative with arctangent saturation."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 - 0.5 * atan(brake * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Limit the change in flux to less than pi/4 of its original value.

    Zero exterior differences extend endpoint densities as constants.
    A large incoming change weakens the response to the second-order
    forward derivative of squared density. Zero gain recovers unit flux ratio.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    response = brake * forward / (1 + 16 * edge[:-2] ** 2)
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.arctan(response))
