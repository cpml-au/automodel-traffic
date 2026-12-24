import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (ahead(rho,2)**2 - rho**2)"
    " * (1 + tanh(6 * (ahead(rho,2) - rho) / (0.1 + ahead(rho,2) + rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Scale the density gradient by the density sum with a positive offset."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    far = jnp.pad(x, (0, 2), mode="edge")[2:]
    gain = 1 + jnp.tanh(6 * (far - x) / (0.1 + far + x))
    exponent = jnp.pad(slope * (far**2 - x**2) * gain, 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
