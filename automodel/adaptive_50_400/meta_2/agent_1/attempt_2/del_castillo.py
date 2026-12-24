import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(a * maximum(0.25 - rho, 0) ** 3)"
SPATIAL = False


def multiplier(rho, parameters):
    """Taper the free-flow correction to unity at 0.25 and recover unity for a = 0."""
    (a,) = parameters
    gap = jnp.maximum(0.25 - rho.coeffs, 0)
    return C.CochainP0(rho.complex, jnp.exp(a * gap**3))
