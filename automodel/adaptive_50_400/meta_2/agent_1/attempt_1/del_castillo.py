import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(0.02 * a * exp(-((rho - 0.22) / 0.08) ** 2))"
SPATIAL = False


def multiplier(rho, parameters):
    """Adjust speed smoothly near density 0.22 and return unity for a = 0."""
    (a,) = parameters
    weight = jnp.exp(-(((rho.coeffs - 0.22) / 0.08) ** 2))
    return C.CochainP0(rho.complex, jnp.exp(0.02 * a * weight))
