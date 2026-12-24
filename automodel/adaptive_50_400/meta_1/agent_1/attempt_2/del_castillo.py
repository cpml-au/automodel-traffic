import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(a * maximum(rho - 0.45, 0) ** 2)"
SPATIAL = False


def multiplier(rho, parameters):
    """Adjust speeds above density 0.45 with a smooth onset and unity at a = 0."""
    (a,) = parameters
    excess = jnp.maximum(rho.coeffs - 0.45, 0)
    return C.CochainP0(rho.complex, jnp.exp(a * excess**2))
