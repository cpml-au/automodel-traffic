import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(slope * (ahead(rho,2)**2 - rho**2))"
SPATIAL = True


def multiplier(rho, parameters):
    """Respond to the two-cell forward difference of squared density."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    ahead = jnp.pad(x, (0, 2), mode="edge")[2:]
    exponent = jnp.pad(slope * (ahead**2 - x**2), 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
