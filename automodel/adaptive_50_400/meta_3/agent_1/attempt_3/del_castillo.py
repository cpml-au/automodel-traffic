import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp(a * rho ** 2 * maximum(0.18 - rho, 0) + b * maximum((rho - 0.18) * (0.24 - rho), 0))"
SPATIAL = False


def multiplier(rho, parameters):
    """Peak at 0.12 and 0.21 in two separate bands. Zero weights give unity."""
    a, b = parameters
    r = rho.coeffs
    low = r**2 * jnp.maximum(0.18 - r, 0)
    middle = jnp.maximum((r - 0.18) * (0.24 - r), 0)
    return C.CochainP0(rho.complex, jnp.exp(a * low + b * middle))
