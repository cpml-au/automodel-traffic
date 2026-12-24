"""Increase sensitivity to the downstream mean in dense traffic."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = (
    "exp((a + b * ahead(rho) * (1 + ahead(rho))) * (triangular_ahead(rho * exp(5 * rho),3)"
    " / triangular_ahead(exp(5 * rho),3) - rho))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Tilt the 3:2:1 weights toward dense cells, repeating the physical outlet."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    first, second, third = (x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4))
    w1, w2, w3 = 3 * jnp.exp(5 * first), 2 * jnp.exp(5 * second), jnp.exp(5 * third)
    mean = (w1 * first + w2 * second + w3 * third) / (w1 + w2 + w3)
    return C.CochainP0(rho.complex, jnp.exp((a + b * first * (1 + first)) * (mean - x)))
