"""Respond to a shifted geometric mean with inverse-square distance weights."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * log((0.5 + rho) / (((0.5 + ahead(rho)) ** 4 * "
    "(0.5 + ahead(rho,2))) ** 0.2))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use a shifted log ratio to increase sensitivity at low densities.

    The nearest of two downstream cells gets four fifths of the weight.
    Extend the last physical cell at the outlet. The bounded log correction
    is zero for equal densities or a zero coefficient.
    """
    (a,) = parameters
    x = 0.5 + rho.coeffs[:, 0]
    road = jnp.pad(x[:-1], (0, 3), mode="edge")
    geometric_mean = (road[1:-1] ** 4 * road[2:]) ** 0.2
    response = jnp.tanh(a * jnp.log(x / geometric_mean))
    return C.CochainP0(rho.complex, jnp.exp(response))
