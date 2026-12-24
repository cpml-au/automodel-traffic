"""Isolate an intermediate-density change and recover the baseline at high density."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
SPATIAL = False
EXPRESSION = (
    "exp(amplitude * (maximum(rho - 0.265, 0) / 0.145)**2"
    " * exp(-((maximum(rho - 0.265, 0) / 0.145)**2)))"
)


def multiplier(rho, parameters):
    """Apply a signed log adjustment peaking in magnitude at density 0.410.

    The squared distance times its exponential decay is at most 1/e.
    Both signs are allowed to fit the congested branch while preserving
    the free-flow branch of the triangular model. Zero gives the identity.
    """
    (amplitude,) = parameters
    distance2 = (jnp.maximum(rho.coeffs - 0.265, 0) / 0.145)**2
    factor = jnp.exp(amplitude * distance2 * jnp.exp(-distance2))
    return C.CochainP0(rho.complex, factor)
