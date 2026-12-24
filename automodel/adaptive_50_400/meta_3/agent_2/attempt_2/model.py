"""Average smoothed absolute densities along a three-cell horizon."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (sqrt(rho ** 2 + 0.09) - (4 * sqrt(ahead(rho) ** 2 + 0.09) + "
    "2 * sqrt(ahead(rho,2) ** 2 + 0.09) + sqrt(ahead(rho,3) ** 2 + 0.09)) / 7)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Compare local and downstream densities after a smooth transformation.

    The slope of the transformed density grows from zero toward one.
    Repeat the final physical value at the boundary. Zero gain gives unity.
    """
    (a,) = parameters
    x = jnp.sqrt(rho.coeffs[:, 0] ** 2 + 0.09)
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    mean = (4 * road[1:-2] + 2 * road[2:-1] + road[3:]) / 7
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - mean))))
