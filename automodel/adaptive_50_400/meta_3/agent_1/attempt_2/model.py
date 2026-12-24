"""Limit a speed dip to dense traffic just before a jam."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "1 - depth * maximum(1 - ((rho - 0.48) / 0.05) ** 2, 0) ** 2"
SPATIAL = False


def multiplier(rho, parameters):
    """Lower speed by at most 10 percent, with peak reduction at 0.48.

    The squared taper has zero slope at 0.43 and 0.53, so the original
    slopes resume smoothly on both sides. Zero depth gives the identity.
    """
    (depth,) = parameters
    offset = (rho.coeffs - 0.48) / 0.05
    taper = jnp.maximum(1 - offset**2, 0) ** 2
    return C.CochainP0(rho.complex, 1 - depth * taper)
