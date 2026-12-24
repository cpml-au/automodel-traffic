"""Pointwise log correction with a smooth transition into congestion."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
SPATIAL = False
EXPRESSION = "exp(lift - drop * rho**6 / (rho**6 + 0.425**6))"


def multiplier(rho, parameters):
    """Shift the free-flow plateau and tune the dense tail independently.

    The sixth power keeps the relative change small at low densities.
    A positive drop preserves a nonincreasing baseline speed and zero
    coefficients recover the original flux.
    """
    lift, drop = parameters
    power = rho.coeffs**6
    factor = jnp.exp(lift - drop * power / (power + 0.425**6))
    return C.CochainP0(rho.complex, factor)
