"""Physical admissibility of multiplicative traffic flux corrections."""

import jax
import jax.numpy as jnp
from dctkit.dec import cochain as C


def physical_density_limit(baseline):
    """Return the jam density implied by the fitted diagram."""
    if baseline.name in {"Greenshields", "Weidmann"}:
        return baseline.coefficients[1]
    if baseline.name == "Triangular":
        return 1.0 / baseline.coefficients[1]
    if baseline.name == "IDM":
        return 1.0 / (1.0 + baseline.coefficients[0])
    if baseline.name == "Del Castillo":
        return baseline.coefficients[2]
    raise KeyError(baseline.name)


def make_feasibility_check(mesh, baseline, multiplier, spatial):
    """Check a local ramp or the centers of constant-density spatial fields."""
    upper = physical_density_limit(baseline)
    count = 64 if spatial else 79
    densities = jnp.linspace(max(1e-5, upper / (10 * count)), upper, count)
    flux = baseline.flux(C.CochainP0(mesh, densities), *baseline.coefficients)
    speed = flux.coeffs.ravel() / densities

    @jax.jit
    def feasible(parameters):
        def apply(values):
            rho = C.CochainP0(mesh, values)
            return multiplier(rho, parameters).coeffs.ravel()

        if spatial:
            # Test positivity everywhere but keep boundary padding out of the
            # speed-density curve, as in the original spatial feasibility test.
            factors = jax.vmap(lambda r: apply(jnp.full(mesh.num_nodes, r)))(densities)
            velocity = speed * factors[:, mesh.num_nodes // 2]
        else:
            factors = apply(densities)
            velocity = speed * factors
        return (
            jnp.all(jnp.isfinite(factors))
            & jnp.all(factors > 0)
            & jnp.all(jnp.isfinite(velocity))
            & jnp.all(velocity >= -1e-7)
            & jnp.all(jnp.diff(velocity) <= 1e-7)
        )

    return feasible
