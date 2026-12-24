import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (ahead(rho,2)**2 - rho**2) * (1 + tanh(10 * (ahead(rho,2) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize rising density in the two-cell difference of squared density."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    ahead = jnp.pad(x, (0, 2), mode="edge")[2:]
    gain = 1 + jnp.tanh(10 * (ahead - x))
    exponent = jnp.pad(slope * (ahead**2 - x**2) * gain, 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
