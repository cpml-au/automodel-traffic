import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(slope * ahead(rho,3) * tanh(10 * (ahead(rho,3) - rho)) / 10)"
SPATIAL = True


def multiplier(rho, parameters):
    """Limit the magnitude of the three-cell density change to 0.1 smoothly."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    ahead = jnp.pad(x, (0, 3), mode="edge")[3:]
    exponent = slope * ahead * jnp.tanh(10 * (ahead - x)) / 10
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
