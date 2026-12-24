"""Concentrate asymmetric braking on steep forward gradients."""

import jax.numpy as jnp
from dctkit.dec import cochain as C

BOUNDS = [[-50.0], [50.0]]
_RESPONSE = (
    "tanh(brake * (1.5 * (ahead(rho) ** 2 - rho ** 2)"
    " - 0.5 * (ahead(rho,2) ** 2 - ahead(rho) ** 2))"
    " / (1 + 16 * (rho ** 2 - behind(rho) ** 2) ** 2))"
)
EXPRESSION = f"1 - 0.5 * {_RESPONSE} / (1 - 0.45 * {_RESPONSE} ** 3)"
SPATIAL = True


def multiplier(rho, parameters):
    """Make the braking bias small for gentle changes in squared density.

    Constant endpoint extension gives zero exterior differences. The
    damped second-order slope drives a bounded signal. Its cube reduces
    the denominator for positive slopes and increases it for negative
    slopes. The denominator exceeds 0.55 and zero gain gives unit ratio.
    """
    (brake,) = parameters
    edge = jnp.pad(jnp.diff(rho.coeffs.ravel() ** 2), (1, 2))
    forward = 1.5 * edge[1:-1] - 0.5 * edge[2:]
    signal = jnp.tanh(brake * forward / (1 + 16 * edge[:-2] ** 2))
    ratio = 1 - 0.5 * signal / (1 - 0.45 * signal**3)
    return C.CochainP0(rho.complex, ratio)
