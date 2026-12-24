"""Compare squared density to a geometric decay kernel over three cells."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (rho ** 2 - (4 * ahead(rho) ** 2 + "
    "2 * ahead(rho,2) ** 2 + ahead(rho,3) ** 2) / 7)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Halve each successive cell's weight in the mean of squared densities.

    Extend the final physical value across the padded endpoint and beyond.
    The bounded log response vanishes at zero sensitivity or uniform density.
    """
    (a,) = parameters
    x = rho.coeffs[:, 0] ** 2
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    mean_square = (4 * road[1:-2] + 2 * road[2:-1] + road[3:]) / 7
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - mean_square))))
