import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(5000 * a * (0.24 - rho) * maximum((rho - 0.18) * (0.30 - rho), 0) ** 2)"
SPATIAL = False


def multiplier(rho, parameters):
    """Reverse the log correction at 0.24 with smooth edges. Zero weight gives unity."""
    (a,) = parameters
    r = rho.coeffs
    band = jnp.maximum((r - 0.18) * (0.30 - r), 0)
    return C.CochainP0(rho.complex, jnp.exp(5000 * a * (0.24 - r) * band**2))
