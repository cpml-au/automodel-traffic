"""Brake more strongly at sharp density changes along the next edge."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (atan(2 * rho) - (3 * atan(2 * ahead(rho)) + "
    "2 * atan(2 * ahead(rho,2)) + atan(2 * ahead(rho,3))) / 6 "
    "- 0.5 * (ahead(rho) - rho) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Reduce flux at steep gradients even if the downstream average is low.

    Extend the last physical density as a constant. The squared forward
    difference vanishes on a uniform road. Zero gain gives unit flux ratio.
    """
    (a,) = parameters
    x = rho.coeffs[:, 0]
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    angle = jnp.arctan(2 * road)
    mean = (3 * angle[1:-2] + 2 * angle[2:-1] + angle[3:]) / 6
    slope = road[1:-2] - x
    response = a * (jnp.arctan(2 * x) - mean - 0.5 * slope**2)
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(response)))
