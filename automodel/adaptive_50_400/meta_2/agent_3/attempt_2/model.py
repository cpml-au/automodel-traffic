"""Anticipate a steeper drop in downstream spacing."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "1 + 0.5 * tanh(brake * (1 / (0.3 + ahead(rho)) - 1 / (0.3 + rho)"
    " + 0.5 * minimum(0, 1 / (0.3 + ahead(rho,2))"
    " - 2 / (0.3 + ahead(rho)) + 1 / (0.3 + rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Apply the spacing slope and half of any negative forward curvature.

    Extend spacing by the terminal value. The multiplier is bounded between
    0.5 and 1.5 and equals one at zero gain.
    """
    (brake,) = parameters
    spacing = 1 / (0.3 + rho.coeffs.ravel())
    edge = jnp.pad(jnp.diff(spacing), (0, 2))
    signal = edge[:-1] + 0.5 * jnp.minimum(0, jnp.diff(edge))
    return C.CochainP0(rho.complex, 1 + 0.5 * jnp.tanh(brake * signal))
