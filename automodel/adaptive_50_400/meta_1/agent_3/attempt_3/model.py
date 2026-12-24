"""Braking in response to a downstream reduction in effective spacing."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "1 + 0.5 * tanh(brake * (1 / (0.3 + ahead(rho)) - 1 / (0.3 + rho)))"
SPATIAL = True


def multiplier(rho, parameters):
    """Apply the oriented edge difference to regularized reciprocal density.

    A spacing decrease reduces the multiplier. It stays at one on the last
    node and on all nodes when the gain is zero.
    """
    (brake,) = parameters
    spacing = 1 / (0.3 + rho.coeffs.ravel())
    change = jnp.pad(jnp.diff(spacing), (0, 1))
    return C.CochainP0(rho.complex, 1 + 0.5 * jnp.tanh(brake * change))
