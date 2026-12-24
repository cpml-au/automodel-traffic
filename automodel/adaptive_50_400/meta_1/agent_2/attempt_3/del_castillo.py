"""Anticipation of downstream density on the Del Castillo diagram."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b / (1 + exp(-10 * (mean_ahead(rho,3) - 0.35)))) * (mean_ahead(rho,3) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Average the next three cells, extending the last physical value at the outlet."""
    a, b = parameters
    x = rho.coeffs
    ahead = jnp.minimum(jnp.arange(len(x)) + 1, len(x) - 2)
    mean = sum(x[jnp.minimum(ahead + i, len(x) - 2)] for i in range(3)) / 3
    weight = 1 / (1 + jnp.exp(-10 * (mean - 0.35)))
    return C.CochainP0(rho.complex, jnp.exp((a + b * weight) * (mean - x)))
