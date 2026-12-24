"""Downstream anticipation with a linearly decreasing distance weight."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b * triangular_ahead(rho,3)) * (triangular_ahead(rho,3) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Weight the next three cells 3:2:1, repeating the last physical density at the outlet."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    mean = sum((4 - k) * x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4)) / 6
    return C.CochainP0(rho.complex, jnp.exp((a + b * mean) * (mean - x)))
