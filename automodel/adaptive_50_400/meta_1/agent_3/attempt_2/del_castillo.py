import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = (
    "exp(rise * maximum(ahead(rho) - rho, 0) + fall * minimum(ahead(rho) - rho, 0))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Fit separate log slopes for increasing and decreasing downstream density."""
    rise, fall = parameters
    gradient = jnp.pad(jnp.diff(rho.coeffs[1:-1, 0]), (1, 2))
    exponent = rise * jnp.maximum(gradient, 0) + fall * jnp.minimum(gradient, 0)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
