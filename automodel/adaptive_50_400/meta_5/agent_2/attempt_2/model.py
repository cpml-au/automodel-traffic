"""Damp the downstream response after sharp incoming density changes."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (atan(2 * rho) - (3 * atan(2 * ahead(rho)) + "
    "2 * atan(2 * ahead(rho,2)) + atan(2 * ahead(rho,3))) / 6) "
    "/ (1 + 8 * (rho - behind(rho)) ** 2)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use the backward difference to weaken both braking and acceleration.

    Extrapolate endpoint densities as constants. The damping is one on a
    flat incoming edge. Zero gain gives a unit flux ratio for all densities.
    """
    (a,) = parameters
    x = rho.coeffs[:, 0]
    angle = jnp.arctan(2 * x)
    road = jnp.pad(angle[:-1], (0, 4), mode="edge")
    mean = (3 * road[1:-2] + 2 * road[2:-1] + road[3:]) / 6
    incoming = jnp.diff(x, prepend=x[:1])
    response = a * (angle - mean) / (1 + 8 * incoming**2)
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(response)))
