"""Respond more strongly to rising than falling density downstream."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1.5 - 0.5 * exp(tanh(brake * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Apply stronger braking than acceleration at equal slope magnitudes.

    Extend endpoint densities as constants and damp the forward derivative
    after a sharp incoming change. The exponential gives a multiplier above
    1.5 - exp(1)/2 for all slopes and exactly one at zero gain.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    response = brake * forward / (1 + 16 * edge[:-2] ** 2)
    return C.CochainP0(rho.complex, 1.5 - 0.5 * jnp.exp(jnp.tanh(response)))
