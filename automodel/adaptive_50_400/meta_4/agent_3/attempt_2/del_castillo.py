import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (ahead(rho,2)**2 - rho**2)"
    " * (1 + tanh(20 * (ahead(rho,2)**2 - rho**2))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Use the change in squared density to control the response asymmetry."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    far = jnp.pad(x, (0, 2), mode="edge")[2:]
    gain = 1 + jnp.tanh(20 * (far**2 - x**2))
    exponent = jnp.pad(slope * (far**2 - x**2) * gain, 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
