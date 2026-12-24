"""Set anticipation strength from the nearest downstream density."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b * ahead(rho)) * (triangular_ahead(rho,3) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Compare local density with a 3:2:1 downstream mean, extending the outlet density."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    first, second, third = (x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4))
    mean = (3 * first + 2 * second + third) / 6
    return C.CochainP0(rho.complex, jnp.exp((a + b * first) * (mean - x)))
