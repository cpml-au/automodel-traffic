"""Average downstream arctangents with weights proportional to their slopes."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * (atan(2 * rho) - (3 * atan(2 * ahead(rho)) / "
    "(1 + 4 * ahead(rho) ** 2) + 2 * atan(2 * ahead(rho,2)) / "
    "(1 + 4 * ahead(rho,2) ** 2) + atan(2 * ahead(rho,3)) / "
    "(1 + 4 * ahead(rho,3) ** 2)) / (3 / (1 + 4 * ahead(rho) ** 2) + "
    "2 / (1 + 4 * ahead(rho,2) ** 2) + 1 / (1 + 4 * ahead(rho,3) ** 2)))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Favor lighter traffic by scaling distance weights by the transform slope.

    Normalize across three downstream cells, repeating the last physical
    value at the boundary. Uniform density or zero gain gives unity.
    """
    (a,) = parameters
    x = rho.coeffs[:, 0]
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    near, middle, far = road[1:-2], road[2:-1], road[3:]
    w1 = 3 / (1 + 4 * near**2)
    w2 = 2 / (1 + 4 * middle**2)
    w3 = 1 / (1 + 4 * far**2)
    mean = (
        w1 * jnp.arctan(2 * near)
        + w2 * jnp.arctan(2 * middle)
        + w3 * jnp.arctan(2 * far)
    ) / (w1 + w2 + w3)
    response = jnp.tanh(a * (jnp.arctan(2 * x) - mean))
    return C.CochainP0(rho.complex, jnp.exp(response))
