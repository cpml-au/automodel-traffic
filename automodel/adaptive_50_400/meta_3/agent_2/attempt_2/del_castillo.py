"""Weight the three downstream densities by both proximity and density."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b * ahead(rho)) * (triangular_ahead(rho ** 2,3) / triangular_ahead(rho,3) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Use density times 3:2:1 as weights, extending the outlet density."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    first, second, third = (x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4))
    weighted_sum = 3 * first**2 + 2 * second**2 + third**2
    mean = weighted_sum / (3 * first + 2 * second + third)
    return C.CochainP0(rho.complex, jnp.exp((a + b * first) * (mean - x)))
