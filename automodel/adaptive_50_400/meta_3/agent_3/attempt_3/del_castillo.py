import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (ahead(rho) * ahead(rho,2) - rho * ahead(rho))"
    " * (1 + tanh(10 * (ahead(rho,2) - rho))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Emphasize rising density in a forward difference of adjacent products."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    padded = jnp.pad(x, (0, 2), mode="edge")
    near, far = padded[1:-1], padded[2:]
    gain = 1 + jnp.tanh(10 * (far - x))
    exponent = jnp.pad(slope * (near * far - x * near) * gain, 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
