import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = (
    "exp(slope * (ahead(rho,2)**2 - rho**2)"
    " * (1 + tanh(15 * (ahead(rho) - rho) + 5 * (ahead(rho,2) - ahead(rho)))))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Weight the first density gradient more heavily in the asymmetric gain."""
    (slope,) = parameters
    x = rho.coeffs[1:-1, 0]
    padded = jnp.pad(x, (0, 2), mode="edge")
    near, far = padded[1:-1], padded[2:]
    gain = 1 + jnp.tanh(15 * (near - x) + 5 * (far - near))
    exponent = jnp.pad(slope * (far**2 - x**2) * gain, 1)
    return C.CochainP0(rho.complex, jnp.exp(exponent))
