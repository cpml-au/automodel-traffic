import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(a * (ahead(rho,2)**2 - rho**2)"
    " * (1 + tanh(20 * rho**2) * tanh(10 * (ahead(rho,2) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Scale the asymmetric part of the two-cell response by squared local density."""
    (a,) = parameters
    x = rho.coeffs[1:-1, 0]
    ahead = jnp.pad(x, (0, 2), mode="edge")[2:]
    gain = 1 + jnp.tanh(20 * x**2) * jnp.tanh(10 * (ahead - x))
    exponent = a * (ahead**2 - x**2) * gain
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
