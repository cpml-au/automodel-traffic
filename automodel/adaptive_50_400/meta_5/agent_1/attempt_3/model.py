"""Increase anticipation with local density."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (1 + rho) * "
    "((rho + 0.15) ** 2 - (4 * (ahead(rho) + 0.15) ** 4 + "
    "2 * (ahead(rho,2) + 0.15) ** 4 + (ahead(rho,3) + 0.15) ** 4) / "
    "(4 * (ahead(rho) + 0.15) ** 2 + 2 * (ahead(rho,2) + 0.15) ** 2 + "
    "(ahead(rho,3) + 0.15) ** 2))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Increase the gain linearly as the local cell becomes denser.

    Compare shifted squares using a downstream contraharmonic mean.
    Repeat the last physical cell at the outlet. Uniform density or
    zero gain gives a unit multiplier.
    """
    (a,) = parameters
    density = rho.coeffs[:, 0]
    sensitivity = 1 + density
    x = (density + 0.15) ** 2
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    near, middle, far = road[1:-2], road[2:-1], road[3:]
    mean = (4 * near**2 + 2 * middle**2 + far**2) / (4 * near + 2 * middle + far)
    response = a * sensitivity * (x - mean)
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(response)))
