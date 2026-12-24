"""Estimate the downstream slope of squared density to second order."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 - 0.5 * tanh(brake * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Correct the outgoing edge difference by half the forward curvature.

    Repeat the terminal density beyond the last node. A positive slope
    decreases the flux by at most half. Zero gain gives unit flux scaling.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (0, 2))
    slope = 1.5 * edge[:-1] - 0.5 * edge[1:]
    return C.CochainP0(rho.complex, 1 - 0.5 * jnp.tanh(brake * slope))
