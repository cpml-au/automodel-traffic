import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
EXPRESSION = "exp(slope * (ahead(rho) - rho))"
SPATIAL = True


def multiplier(rho, parameters):
    """Apply a log-linear response to the next density minus the current one."""
    (slope,) = parameters
    # Zero gradient outside the interior stencil and at its downstream end.
    gradient = jnp.pad(jnp.diff(rho.coeffs[1:-1, 0]), (1, 2))
    return C.CochainP0(rho.complex, jnp.exp(slope * gradient))
