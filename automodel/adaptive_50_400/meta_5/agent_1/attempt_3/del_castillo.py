"""Reduce attenuation in light traffic with a quadratic local density term."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = (
    "exp((a * ahead(rho) / (1 + 4 * rho ** 2) + b)"
    " * (triangular_ahead(rho * (1 + 4 * rho) ** 4,3)"
    " / triangular_ahead((1 + 4 * rho) ** 4,3) - rho))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Modulate the response to a density-weighted mean over three cells ahead."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    first, second, third = (x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 4))
    w1 = 3 * (1 + 4 * first) ** 4
    w2 = 2 * (1 + 4 * second) ** 4
    w3 = (1 + 4 * third) ** 4
    mean = (w1 * first + w2 * second + w3 * third) / (w1 + w2 + w3)
    gain = a * first / (1 + 4 * x**2) + b
    return C.CochainP0(rho.complex, jnp.exp(gain * (mean - x)))
