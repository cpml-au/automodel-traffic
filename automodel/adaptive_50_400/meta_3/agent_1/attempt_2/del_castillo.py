import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp(a * rho * maximum(0.18 - rho, 0) ** 2 + b * maximum(rho - 0.18, 0) * maximum(0.30 - rho, 0) ** 2)"
SPATIAL = False


def multiplier(rho, parameters):
    """Use two cubic speed adjustments that return unity at zero weights."""
    a, b = parameters
    r = rho.coeffs
    low = r * jnp.maximum(0.18 - r, 0) ** 2
    middle = jnp.maximum(r - 0.18, 0) * jnp.maximum(0.30 - r, 0) ** 2
    return C.CochainP0(rho.complex, jnp.exp(a * low + b * middle))
