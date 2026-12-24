import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (ahead(rho,2) ** 2 - rho ** 2)"
    " * (1 + tanh(10 * (mean_ahead(rho,3) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use a three-cell mean to modulate the two-cell difference of squares."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    downstream = jnp.pad(x, (0, 3), mode="edge")
    first, second, third = (downstream[k:k + len(x)] for k in (1, 2, 3))
    mean = (first + second + third) / 3
    gain = 1 + jnp.tanh(10 * (mean - x))
    exponent = slope * (second**2 - x**2) * gain
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
