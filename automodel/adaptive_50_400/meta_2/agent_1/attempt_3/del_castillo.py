import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(a * (0.18 - rho) * maximum(0.30 - rho, 0) ** 2)"
SPATIAL = False


def multiplier(rho, parameters):
    """Reverse the response at 0.18, taper to unity at 0.30 and recover unity for a = 0."""
    (a,) = parameters
    r = rho.coeffs
    weight = (0.18 - r) * jnp.maximum(0.30 - r, 0) ** 2
    return C.CochainP0(rho.complex, jnp.exp(a * weight))
