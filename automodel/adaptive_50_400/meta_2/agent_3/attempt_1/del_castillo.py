import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(slope * ahead(rho,2) * (ahead(rho,2) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Weight a two-cell forward difference by the downstream density."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    ahead = jnp.pad(x, (0, 2), mode="edge")[2:]
    exponent = jnp.pad(slope * ahead * (ahead - x), 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
