"""Compare reciprocal density with the reciprocal of a weighted harmonic mean."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * ((3 / (0.7 + ahead(rho)) + 2 / (0.7 + ahead(rho,2)) "
    "+ 1 / (0.7 + ahead(rho,3))) / 6 - 1 / (0.7 + rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use a linearly decreasing kernel on shifted reciprocal densities.

    Repeat the final physical value at the outlet. Higher density ahead
    reduces the mean reciprocal and slows traffic. A zero coefficient or
    uniform density gives no correction.
    """
    (a,) = parameters
    x = 0.7 + rho.coeffs[:, 0]
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    inverse_mean = (3 / road[1:-2] + 2 / road[2:-1] + 1 / road[3:]) / 6
    response = jnp.tanh(a * (inverse_mean - 1 / x))
    return C.CochainP0(rho.complex, jnp.exp(response))
