import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(a * rho ** 2 * (0.45 - rho))"
SPATIAL = False


def multiplier(rho, parameters):
    """Switch the correction sign at density 0.45 and recover unity for a = 0."""
    (a,) = parameters
    r = rho.coeffs
    return C.CochainP0(rho.complex, jnp.exp(a * r**2 * (0.45 - r)))
