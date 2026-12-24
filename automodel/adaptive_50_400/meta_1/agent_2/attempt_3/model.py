"""Respond to the squared quadratic mean of two downstream densities."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(tanh(a * (rho ** 2 - (ahead(rho) ** 2 + ahead(rho,2) ** 2) / 2)))"
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize dense downstream cells and limit the log correction.

    Using squared densities avoids a square root at zero. Extend the road
    with the last physical value in place of the padded endpoint.
    """
    (a,) = parameters
    x = rho.coeffs[:, 0] ** 2
    road = jnp.pad(x[:-1], (0, 3), mode="edge")
    rms_squared = (road[1:-1] + road[2:]) / 2
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - rms_squared))))
