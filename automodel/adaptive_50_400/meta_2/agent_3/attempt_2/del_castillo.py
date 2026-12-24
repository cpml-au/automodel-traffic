import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0, -50.0], [50.0, 50.0]]
EXPRESSION = (
    "exp(slope * ahead(rho,2) * (ahead(rho,2) - rho)"
    " + bend * (ahead(rho,2) - 2 * ahead(rho) + rho))"
)
SPATIAL = True


def multiplier(rho, parameters):
    """Combine the two-cell density change with a forward second difference."""
    slope, bend = parameters
    x = rho.coeffs[1:-1, 0]
    extended = jnp.pad(x, (0, 2), mode="edge")
    near, far = extended[1:-1], extended[2:]
    curvature = far - 2 * near + x
    exponent = slope * far * (far - x) + bend * curvature
    return C.CochainP0(rho.complex, jnp.exp(jnp.pad(exponent, 1)))
