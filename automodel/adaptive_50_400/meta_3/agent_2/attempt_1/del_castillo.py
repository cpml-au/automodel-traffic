"""Use a downstream root mean square to emphasize dense cells."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b * ahead(rho)) * (sqrt(triangular_ahead(rho ** 2,3)) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Compare local density with the 3:2:1 downstream RMS, extending the outlet density."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    first, second, third = (x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4))
    mean = jnp.sqrt((3 * first**2 + 2 * second**2 + third**2) / 6)
    return C.CochainP0(rho.complex, jnp.exp((a + b * first) * (mean - x)))
