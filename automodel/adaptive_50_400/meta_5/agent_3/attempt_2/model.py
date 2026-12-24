"""Concentrate extra braking sensitivity around density 0.3."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1.5 - 0.5 * exp(tanh(brake * (1 + 1 / (1 + 64 * (rho - 0.3) ** 2))"
    " * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Raise the forward gain most around the middle of the density range.

    At 0.125 on either side of 0.3 the extra sensitivity is halved.
    Constant endpoint extension sets missing differences to zero.
    The exponential bounds the multiplier above 1.5 - e/2 and the
    correction vanishes at zero gain.
    """
    (brake,) = parameters
    density = rho.coeffs.ravel()
    edge = jnp.pad(jnp.diff(density ** 2), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    gain = brake * (1 + 1 / (1 + 64 * (density - 0.3) ** 2))
    response = gain * forward / (1 + 16 * edge[:-2] ** 2)
    return C.CochainP0(rho.complex, 1.5 - 0.5 * jnp.exp(jnp.tanh(response)))
