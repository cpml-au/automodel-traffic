import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = (
    "exp((a + b * 100000 * maximum((rho - 0.24) * (0.30 - rho), 0)**2)"
    " * (ahead(rho,2)**2 - rho**2) * (1 + tanh(10 * (ahead(rho,2) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Modulate the asymmetric two-cell difference in a narrow local density band."""
    a, b = parameters
    x = rho.coeffs[1:-1, 0]
    ahead = jnp.pad(x, (0, 2), mode="edge")[2:]
    band = jnp.maximum((x - 0.24) * (0.30 - x), 0)**2
    gain = 1 + jnp.tanh(10 * (ahead - x))
    exponent = (a + b * 100000 * band) * (ahead**2 - x**2) * gain
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
