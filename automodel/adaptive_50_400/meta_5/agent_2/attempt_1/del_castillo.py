import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * ahead(rho) * (triangular_ahead(rho,3) - rho)"
    " * (1 + 0.5 * tanh(10 * (ahead(rho,2) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Scale the response to a downstream mean by the two-cell density increase."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    downstream = jnp.pad(x, (0, 3), mode="edge")
    first, second, third = (downstream[k:k + len(x)] for k in (1, 2, 3))
    mean = (3 * first + 2 * second + third) / 6
    gain = 1 + 0.5 * jnp.tanh(10 * (second - x))
    exponent = slope * first * (mean - x) * gain
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
