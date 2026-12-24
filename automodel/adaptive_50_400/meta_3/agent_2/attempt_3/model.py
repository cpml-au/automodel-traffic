"""Average arctangents of density with linearly declining weights."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (atan(2 * rho) - (3 * atan(2 * ahead(rho)) + "
    "2 * atan(2 * ahead(rho,2)) + atan(2 * ahead(rho,3))) / 6)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize density gaps in light traffic with an arctangent.

    Use the last physical cell for missing downstream values.
    A zero coefficient or a uniform density yields a unit multiplier.
    """
    (a,) = parameters
    x = jnp.arctan(2 * rho.coeffs[:, 0])
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    mean = (3 * road[1:-2] + 2 * road[2:-1] + road[3:]) / 6
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - mean))))
