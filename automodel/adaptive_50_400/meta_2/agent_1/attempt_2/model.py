"""Shift the free-flow plateau and taper the shift above critical density."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = "1 + shift * exp(-((maximum(rho - 0.265, 0) / 0.055)**2))"


def multiplier(rho, parameters):
    """Apply a signed shift with a Gaussian decay above density 0.265.

    A constant multiplier preserves the triangular free-flow plateau.
    The bounds keep the factor positive and zero shift gives the identity.
    """
    (shift,) = parameters
    scaled = jnp.maximum(rho.coeffs - 0.265, 0) / 0.055
    return C.CochainP0(rho.complex, 1 + shift * jnp.exp(-(scaled**2)))
