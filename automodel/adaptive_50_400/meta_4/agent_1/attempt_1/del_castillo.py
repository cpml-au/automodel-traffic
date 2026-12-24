import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(1000 * a * maximum((rho - 0.24) * (0.30 - rho), 0) ** 2)"
SPATIAL = False


def multiplier(rho, parameters):
    """Adjust speed smoothly between 0.24 and 0.30. A zero weight gives unity."""
    (a,) = parameters
    r = rho.coeffs
    band = jnp.maximum((r - 0.24) * (0.30 - r), 0)
    return C.CochainP0(rho.complex, jnp.exp(1000 * a * band**2))
