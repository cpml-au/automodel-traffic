"""Penalize changes of slope across two consecutive downstream edges."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (atan(2 * rho) - (3 * atan(2 * ahead(rho)) + "
    "2 * atan(2 * ahead(rho,2)) + atan(2 * ahead(rho,3))) / 6 "
    "- 0.5 * (ahead(rho,2) - 2 * ahead(rho) + rho) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Slow down for a sharp peak or trough one cell ahead.

    Extend the final physical density as a constant. The forward second
    difference vanishes on linear profiles. A zero gain gives unit flux ratio.
    """
    (a,) = parameters
    x = rho.coeffs[:, 0]
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    angle = jnp.arctan(2 * road)
    mean = (3 * angle[1:-2] + 2 * angle[2:-1] + angle[3:]) / 6
    curvature = road[2:-1] - 2 * road[1:-2] + x
    response = a * (jnp.arctan(2 * x) - mean - 0.5 * curvature**2)
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(response)))
