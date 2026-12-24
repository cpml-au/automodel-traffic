"""Dampen a second-order forward slope after a sharp upstream change."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 - 0.5 * tanh(brake * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use the incoming slope magnitude to limit the forward response.

    The slope entering tanh halves when squared density changes by 0.25
    along the incoming edge. Constant endpoint extension gives zero slope
    on exterior edges. The gain can be zero and the multiplier stays positive.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    response = brake * forward / (1 + 16 * edge[:-2] ** 2)
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(response))
