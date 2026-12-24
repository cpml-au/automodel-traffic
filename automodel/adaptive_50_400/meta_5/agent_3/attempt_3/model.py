"""Use a bounded gain that rises from the base level in light traffic."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1.5 - 0.5 * exp(tanh(brake * (1 + 48 * rho ** 2 / (1 + 144 * rho ** 4))"
    " * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Triple the braking gain at density 1/sqrt(12).

    The extra sensitivity falls to zero in both the empty and very dense
    limits. Constant extension sets missing edge differences to zero.
    The exponential bounds the multiplier above 1.5 - e/2 and the
    correction vanishes at zero gain.
    """
    (brake,) = parameters
    squared = rho.coeffs.ravel() ** 2
    edge = jnp.pad(jnp.diff(squared), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    gain = brake * (1 + 48 * squared / (1 + 144 * squared ** 2))
    response = gain * forward / (1 + 16 * edge[:-2] ** 2)
    return C.CochainP0(rho.complex, 1.5 - 0.5 * jnp.exp(jnp.tanh(response)))
