"""Average shifted squares with weights proportional to each shifted square."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * ((rho + 0.15) ** 2 - (4 * (ahead(rho) + 0.15) ** 4 + "
    "2 * (ahead(rho,2) + 0.15) ** 4 + (ahead(rho,3) + 0.15) ** 4) / "
    "(4 * (ahead(rho) + 0.15) ** 2 + 2 * (ahead(rho,2) + 0.15) ** 2 + "
    "(ahead(rho,3) + 0.15) ** 2))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Apply a distance-weighted contraharmonic mean to shifted squares.

    Normalize by the sum of weights and repeat the last physical cell
    downstream. Uniform density or zero gain gives a unit multiplier.
    """
    (a,) = parameters
    x = (rho.coeffs[:, 0] + 0.15) ** 2
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    near, middle, far = road[1:-2], road[2:-1], road[3:]
    mean = (4 * near**2 + 2 * middle**2 + far**2) / (4 * near + 2 * middle + far)
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - mean))))
