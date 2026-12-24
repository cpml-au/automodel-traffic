"""Limit the curvature correction to the squared-density slope."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 - 0.5 * tanh(brake * (ahead(rho) ** 2 - rho ** 2"
    " - 0.5 * (ahead(rho,2) ** 2 - 2 * ahead(rho) ** 2 + rho ** 2)"
    " / (1 + 16 * (ahead(rho,2) ** 2 - 2 * ahead(rho) ** 2 + rho ** 2) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Halve the curvature correction at magnitude 0.25, tapering beyond.

    Repeat the terminal density to close the stencil. The flux multiplier
    stays between 0.5 and 1.5 and equals one at zero gain.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (0, 2))
    curvature = jnp.diff(edge)
    slope = edge[:-1] - 0.5 * curvature / (1 + 16 * curvature**2)
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(brake * slope))
