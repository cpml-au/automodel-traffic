import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (triangular_ahead(rho ** 2,3) - rho ** 2)"
    " * (1 + tanh(10 * (ahead(rho,2) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize increases in the downstream mean of squared density."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    downstream = jnp.pad(x, (0, 3), mode="edge")
    first, second, third = (downstream[k:k + len(x)] for k in (1, 2, 3))
    mean_square = (3 * first**2 + 2 * second**2 + third**2) / 6
    gain = 1 + jnp.tanh(10 * (second - x))
    exponent = slope * (mean_square - x**2) * gain
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
