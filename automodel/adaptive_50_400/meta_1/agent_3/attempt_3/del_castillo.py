import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(slope * (ahead(rho) - rho) * (1 + tanh(20 * (ahead(rho) - rho))))"
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize downstream increases and taper the effect of density drops."""
    (slope,) = parameters
    gradient = jnp.pad(jnp.diff(rho.coeffs[1:-1, 0]), (1, 2))
    exponent = slope * gradient * (1 + jnp.tanh(20 * gradient))
    return C.CochainP0(rho.complex, jnp.exp(exponent))
