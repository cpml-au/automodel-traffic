import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp(a * maximum(0.18 - rho, 0) ** 2 + b * maximum((rho - 0.18) * (0.30 - rho), 0))"
SPATIAL = False


def multiplier(rho, parameters):
    """Adjust two light-traffic bands separately. Zero weights give unity."""
    a, b = parameters
    r = rho.coeffs
    low = jnp.maximum(0.18 - r, 0) ** 2
    middle = jnp.maximum((r - 0.18) * (0.30 - r), 0)
    return C.CochainP0(rho.complex, jnp.exp(a * low + b * middle))
