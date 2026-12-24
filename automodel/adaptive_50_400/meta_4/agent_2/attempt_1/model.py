"""Approximate the maximum shifted square with a weighted log mean exp."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * ((rho + 0.15) ** 2 - log((4 * exp(4 * (ahead(rho) + 0.15) ** 2) + "
    "2 * exp(4 * (ahead(rho,2) + 0.15) ** 2) + exp(4 * (ahead(rho,3) + 0.15) ** 2)) "
    "/ 7) / 4)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize dense cells while retaining distance decay on a uniform road.

    Repeat the final physical value beyond the downstream boundary.
    Zero sensitivity or uniform density gives a unit multiplier.
    """
    (a,) = parameters
    x = (rho.coeffs[:, 0] + 0.15) ** 2
    road = jnp.pad(jnp.exp(4 * x[:-1]), (0, 4), mode="edge")
    mean = jnp.log((4 * road[1:-2] + 2 * road[2:-1] + road[3:]) / 7) / 4
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - mean))))
