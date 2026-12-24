"""Raise intermediate speeds while reducing speeds in denser traffic."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = (
    "1 + amplitude * maximum(rho - 0.265, 0)**2"
    " / (maximum(rho - 0.265, 0)**2 + 0.0064) * tanh(10 * (0.425 - rho))"
)


def multiplier(rho, parameters):
    """Preserve free flow through the triangular diagram's critical density.

    The squared onset smoothly activates a sign change around 0.425.
    The amplitude bounds keep the factor in [0.75, 1.25] and include zero
    amplitude for the identity.
    """
    (amplitude,) = parameters
    x = rho.coeffs
    onset = jnp.maximum(x - 0.265, 0)**2
    factor = 1 + amplitude * onset / (onset + 0.0064) * jnp.tanh(10 * (0.425 - x))
    return C.CochainP0(rho.complex, factor)
