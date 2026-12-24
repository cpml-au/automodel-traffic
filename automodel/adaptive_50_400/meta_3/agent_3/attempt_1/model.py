"""Estimate the squared density slope on a four-node skewed stencil."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 - 0.5 * tanh(brake * ((-2 * behind(rho) ** 2 - 3 * rho ** 2"
    " + 6 * ahead(rho) ** 2 - ahead(rho,2) ** 2) / 6))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use a cubic interpolant through one upstream and two downstream nodes.

    Repeat endpoint densities outside the grid. A positive slope reduces
    flux by up to half, and zero gain recovers the original flux.
    """
    (brake,) = parameters
    q = jnp.pad(rho.coeffs.ravel() ** 2, (1, 2), mode="edge")
    slope = (-2 * q[:-3] - 3 * q[1:-2] + 6 * q[2:-1] - q[3:]) / 6
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(brake * slope))
