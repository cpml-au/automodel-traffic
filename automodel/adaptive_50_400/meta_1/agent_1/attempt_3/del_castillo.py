import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(a * maximum((rho - 0.32) * (0.48 - rho), 0))"
SPATIAL = False


def multiplier(rho, parameters):
    """Apply a compact bump around density 0.40 and recover unity for a = 0."""
    (a,) = parameters
    r = rho.coeffs
    bump = jnp.maximum((r - 0.32) * (0.48 - r), 0)
    return C.CochainP0(rho.complex, jnp.exp(a * bump))
