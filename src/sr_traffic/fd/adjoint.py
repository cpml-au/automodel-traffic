"""Discrete adjoint for classical and corrected fluxes on the Godunov time grid."""

import jax
import jax.numpy as jnp
from dctkit.dec import cochain as C

from sr_traffic.fd import diagrams
from sr_traffic.utils.godunov import body_fun, main_loop


def idm_velocity(rho, parameters):
    """Use the bisection solution and differentiate its equilibrium equation."""
    s0, _, _, v0 = parameters
    spacing = 1 / jnp.maximum(rho, jnp.finfo(rho.dtype).eps) - 1
    moving = spacing > s0

    def residual(v):
        # Stopped vehicles obey v = 0. Keep fractional powers away from zero.
        value = diagrams.IDM_eq(
            jnp.where(moving, spacing, 1.0), jnp.where(moving, v, v0), *parameters
        )
        return jnp.where(moving, value, v)

    return jax.lax.custom_root(
        residual,
        jnp.zeros_like(rho),
        solve=lambda f, guess: diagrams.IDM_v(rho, *parameters),
        # Each density has an independent scalar equilibrium.
        tangent_solve=lambda g, y: y / g(jnp.ones_like(y)),
    )


def make_objectives(
    data,
    observations,
    baseline_flux,
    task,
    *,
    multiplier=None,
    coefficients=None,
    spatial=False,
):
    """Compile separate forward and value-and-gradient calls for the same loss."""
    mesh = data["S"]
    stride = data["step"]
    if task == "prediction":
        steps = int(observations[-1, 0] * stride + 1)
        positions = slice(None)
    elif task == "reconstruction":
        steps = data["num_t_points"]
        count = len(observations) // len(data["t_sampled_circ"])
        positions = observations[:count, 0].astype(int)
    else:
        raise ValueError(f"Unsupported task: {task}")

    boundary = jnp.asarray(data["rho_bnd"][:, :steps])
    flats = data["flats"]

    def error(parameters):
        # A correction fit differentiates only the multiplier's coefficients.
        theta = parameters if multiplier is None else coefficients

        def flux_array(values):
            if baseline_flux is diagrams.IDM_flux:
                return values * idm_velocity(values, theta)
            return baseline_flux(C.CochainP0(mesh, values), *theta).coeffs.ravel()

        # The two outer faces only update prescribed boundary cells. Exclude
        # their padded zero densities from the differentiable computation.
        def flux(rho, fixed_velocity=None):
            values = rho.coeffs[1:-1, 0]
            q = (
                flux_array(values)
                if fixed_velocity is None
                else values * fixed_velocity
            )
            base = C.CochainP0(mesh, jnp.pad(q, 1))
            if multiplier is None:
                return base
            return C.cochain_mul(base, multiplier(rho, parameters))

        wave_speed = diagrams.define_flux_der(mesh, flux, spatial=spatial)

        def speed(rho):
            interior = rho.coeffs[1:-1, 0]
            if baseline_flux is diagrams.IDM_flux:
                # Mirror bisection's zero dv/drho inside the wave-speed Jacobian.
                # The outer adjoint still differentiates the equilibrium velocity.
                derivative = idm_velocity(interior, theta)
                if multiplier is not None:
                    return wave_speed(rho, derivative)
            elif multiplier is not None:
                return wave_speed(rho)
            else:
                _, derivative = jax.jvp(
                    flux_array, (interior,), (jnp.ones_like(interior),)
                )
            return C.CochainP0(mesh, jnp.pad(jnp.abs(derivative), 1))

        def step(state, t):
            state, _ = body_fun(
                mesh,
                boundary,
                flux,
                speed,
                data["delta_t_refined"],
                0.0,
                flats,
                state,
                t,
            )
            return state, state[0][:, 0]

        # Recompute spatial Jacobians in reverse instead of storing one per step.
        advance = jax.checkpoint(step, prevent_cse=False) if spatial else step
        history = main_loop(data["rho_0"], advance, steps)
        sampled = jnp.vstack((data["rho_0"], history))[::stride]

        def velocity(density):
            primal = C.star(flats["linear_left"](C.CochainD0(mesh, density)))
            # Drop the padded primal endpoint before taking the scored cells.
            interior = primal.coeffs[1:-4, 0]
            if multiplier is None:
                return flux_array(interior) / interior
            return flux(primal).coeffs[1:-4, 0] / interior

        def relative_error(model, truth):
            return jnp.sum((model[:, positions].ravel() - truth) ** 2) / jnp.sum(
                truth**2
            )

        return 50 * (
            relative_error(sampled[:, 1:-3], observations[:, 1])
            + relative_error(jax.vmap(velocity)(sampled), observations[:, 2])
        )

    return jax.jit(error), jax.jit(jax.value_and_grad(error))
