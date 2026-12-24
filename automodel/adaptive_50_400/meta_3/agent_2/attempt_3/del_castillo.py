"""Average the greater density in each pair of downstream cells."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b * ahead(rho)) * ((maximum(ahead(rho),ahead(rho,2)) + maximum(ahead(rho),ahead(rho,3)) + maximum(ahead(rho,2),ahead(rho,3))) / 3 - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Average the maxima of the three downstream pairs, extending the outlet density."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    first, second, third = (x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4))
    mean = (
        jnp.maximum(first, second)
        + jnp.maximum(first, third)
        + jnp.maximum(second, third)
    ) / 3
    return C.CochainP0(rho.complex, jnp.exp((a + b * first) * (mean - x)))
