"""Compare local density with a shifted downstream geometric mean."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "((1 + rho) / sqrt((1 + ahead(rho)) * (1 + ahead(rho,2)))) ** a"
SPATIAL = True


def multiplier(rho, parameters):
    """Use a density ratio to moderate braking in dense traffic.

    Shifting every density by one keeps the ratio smooth on an empty road.
    The final physical value supplies missing downstream cells.
    """
    (a,) = parameters
    x = 1 + rho.coeffs[:, 0]
    road = jnp.pad(x[:-1], (0, 3), mode="edge")
    mean = jnp.sqrt(road[1:-1] * road[2:])
    return C.CochainP0(rho.complex, (x / mean) ** a)
