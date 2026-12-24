"""Respond to the distance-weighted density in the next two cells."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(a * (rho - (2 * ahead(rho) + ahead(rho,2)) / 3))"
SPATIAL = True


def multiplier(rho, parameters):
    """Brake for denser traffic ahead, preserving the uniform speed curve."""
    (a,) = parameters
    x = rho.coeffs[:, 0]
    # Extend the last physical value past the padded endpoint.
    road = jnp.pad(x[:-1], (0, 3), mode="edge")
    mean = (2 * road[1:-1] + road[2:]) / 3
    return C.CochainP0(rho.complex, jnp.exp(a * (x - mean)))
