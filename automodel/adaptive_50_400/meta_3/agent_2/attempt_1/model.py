"""Average the squares of positively shifted downstream densities."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(tanh(a * ((rho + 0.15) ** 2 - (4 * (ahead(rho) + 0.15) ** 2 + "
    "2 * (ahead(rho,2) + 0.15) ** 2 + (ahead(rho,3) + 0.15) ** 2) / 7)))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Retain a linear response to small density gaps near an empty road.

    Pad downstream with the last physical value. Each successive cell
    receives half the preceding weight. Zero sensitivity gives unity.
    """
    (a,) = parameters
    x = (rho.coeffs[:, 0] + 0.15) ** 2
    road = jnp.pad(x[:-1], (0, 4), mode="edge")
    mean_square = (4 * road[1:-2] + 2 * road[2:-1] + road[3:]) / 7
    return C.CochainP0(rho.complex, jnp.exp(jnp.tanh(a * (x - mean_square))))
