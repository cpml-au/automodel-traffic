"""Set short-range anticipation strength from a longer downstream average."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = "exp((a + b * triangular_ahead(rho,5)) * (triangular_ahead(rho,3) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Use linearly decreasing weights over five and three cells, extending the outlet density."""
    a, b = parameters
    x = rho.coeffs
    i = jnp.arange(len(x))
    ahead = [x[jnp.minimum(i + k, len(x) - 2)] for k in range(1, 6)]
    near = sum((3 - k) * y for k, y in enumerate(ahead[:3])) / 6
    far = sum((5 - k) * y for k, y in enumerate(ahead)) / 15
    return C.CochainP0(rho.complex, jnp.exp((a + b * far) * (near - x)))
