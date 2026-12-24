"""Confine the speed lift to densities below the triangular transition."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = "1 + lift * (1 + cos(3.141592653589793 * minimum(rho / 0.24, 1))) / 2"


def multiplier(rho, parameters):
    """Use a half cosine to attenuate the lift before density 0.24.

    The multiplier decreases smoothly toward one on the free-flow branch.
    Both endpoints have zero slope, and a zero lift restores the baseline.
    """
    (lift,) = parameters
    angle = jnp.pi * jnp.minimum(rho.coeffs / 0.24, 1)
    return C.CochainP0(rho.complex, 1 + lift * (1 + jnp.cos(angle)) / 2)
