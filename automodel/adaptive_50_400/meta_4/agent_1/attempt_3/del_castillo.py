import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(50 * a * maximum(rho - 0.24, 0) ** 2 * (rho - 0.29) * exp(-((rho - 0.265) / 0.043) ** 2))"
SPATIAL = False


def multiplier(rho, parameters):
    """Turn on smoothly at 0.24 and reverse sign at 0.29. Zero weight gives unity."""
    (a,) = parameters
    r = rho.coeffs
    taper = jnp.exp(-(((r - 0.265) / 0.043) ** 2))
    weight = jnp.maximum(r - 0.24, 0) ** 2 * (r - 0.29) * taper
    return C.CochainP0(rho.complex, jnp.exp(50 * a * weight))
