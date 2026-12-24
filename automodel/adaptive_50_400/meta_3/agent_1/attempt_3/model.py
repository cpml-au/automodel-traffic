"""Saturate the speed reduction as density approaches the jam regime."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "1 - brake * arctan((maximum(rho - 0.47, 0) / 0.035) ** 2)"
SPATIAL = False


def multiplier(rho, parameters):
    """Preserve speeds through 0.47, then approach a bounded reduction.

    The squared excess gives a smooth onset. The arctangent limits the
    fractional reduction to less than 0.16. Zero brake gives the identity.
    """
    (brake,) = parameters
    excess = jnp.maximum(rho.coeffs - 0.47, 0)
    factor = 1 - brake * jnp.arctan((excess / 0.035) ** 2)
    return C.CochainP0(rho.complex, factor)
