import jax.numpy as jnp
import dctkit.dec.cochain as C
from dctkit.mesh.simplex import SimplicialComplex
from jax import vmap, lax, jacfwd, jvp
from functools import partial
import numpy.typing as npt
from typing import Callable


def Greenshields_flux(rho: C.Cochain, v_max: float, rho_max: float):
    return C.Cochain(
        rho.dim,
        rho.is_primal,
        rho.complex,
        v_max * rho.coeffs * (1 - rho.coeffs / rho_max),
    )


def Weidmann_flux(rho: C.Cochain, v_max: float, rho_max: float, lambda_w: float):
    return C.Cochain(
        rho.dim,
        rho.is_primal,
        rho.complex,
        rho.coeffs * Weidmann_v(rho.coeffs, v_max, rho_max, lambda_w),
    )


def del_castillo_flux(rho: C.Cochain, C_jam, V_max, rho_max, theta):
    """Del Castillo flux in a form that also handles zero density."""
    free = V_max * rho.coeffs
    congested = C_jam * (rho_max - rho.coeffs)
    flux = free + congested - (free**theta + congested**theta) ** (1 / theta)
    return C.Cochain(rho.dim, rho.is_primal, rho.complex, flux)


def triangular_flux(rho: C.Cochain, V_0: float, l_eff: float, T: float):
    rho_critic = 1 / (V_0 * T + l_eff)
    free_traffic_idx = rho.coeffs <= rho_critic
    congested_traffic_idx = (rho.coeffs > rho_critic) * (rho.coeffs <= 1 / l_eff)
    flux_interm = jnp.where(
        congested_traffic_idx,
        1 / T * (1 - rho.coeffs * l_eff),
        jnp.zeros_like(rho.coeffs),
    )
    flux_coeffs = jnp.where(free_traffic_idx, V_0 * rho.coeffs, flux_interm)
    return C.Cochain(rho.dim, rho.is_primal, rho.complex, flux_coeffs)


def Weidmann_v(rho: npt.NDArray, v_max: float, rho_max: float, lambda_w: float):
    return v_max * (1 - jnp.exp(-lambda_w * (1 / rho - 1 / rho_max)))


def IDM_eq(
    s: npt.NDArray, v: npt.NDArray, s0: float, T: float, delta: float, v0: float
):
    return 1 - (v / v0) ** delta - ((s0 + v * T) / s) ** 2


@partial(vmap, in_axes=(0, None, None, None, None))
def inverse_IDM(s_target: npt.NDArray, s0: float, T: float, delta: float, v0: float):
    """Invert the equilibrium IDM spacing relation on ``0 <= v <= v0``.

    The previous unconstrained Newton iteration could step to negative velocity;
    fractional values of ``delta`` then produced NaNs.  On the physical interval
    the equilibrium equation is monotone, so fixed-iteration bisection is both
    robust and compatible with JAX transformations.
    """

    spacing = jnp.maximum(s_target, s0)

    def body_fun(_, bounds):
        lower, upper = bounds
        midpoint = 0.5 * (lower + upper)
        residual = IDM_eq(spacing, midpoint, s0, T, delta, v0)
        lower = jnp.where(residual > 0, midpoint, lower)
        upper = jnp.where(residual > 0, upper, midpoint)
        return lower, upper

    lower, upper = lax.fori_loop(0, 64, body_fun, (0.0, v0))
    velocity = 0.5 * (lower + upper)
    return jnp.where(s_target > s0, velocity, 0.0)


def IDM_v(rho: npt.NDArray, s0: float, T: float, delta: float, v0: float):
    """Evaluate the equilibrium IDM velocity as a function of density.

    ``inverse_IDM`` accepts the net vehicle spacing ``s`` rather than density.
    This wrapper performs the same ``s = 1 / rho - 1`` conversion used by the
    flux function and returns zero once the spacing reaches the minimum gap.
    Clipping density away from zero keeps the conversion finite.
    """

    rho_safe = jnp.maximum(rho, jnp.finfo(jnp.asarray(rho).dtype).eps)
    spacing = 1 / rho_safe - 1
    return inverse_IDM(spacing, s0, T, delta, v0)


def IDM_flux(rho: C.Cochain, s0: float, T: float, delta: float, v0: float):
    rho_coeffs = rho.coeffs.ravel()
    v = IDM_v(rho_coeffs, s0, T, delta, v0)
    return C.Cochain(rho.dim, rho.is_primal, rho.complex, rho_coeffs * v)


def define_flux_der(S: SimplicialComplex, flux: Callable, *, spatial=True):
    """Build a Rusanov wave-speed bound for local or nonlocal fluxes.

    A pointwise fundamental diagram has a diagonal flux Jacobian, in which case
    the row-wise absolute sum is exactly ``abs(dq/drho)``. DEC convolutions and
    other spatial corrections introduce off-diagonal entries; summing their
    absolute values gives a conservative local Lipschitz bound instead of
    silently discarding the coupling.
    """

    def flux_wrap(rho_coeffs, *args):
        rho = C.CochainP0(S, rho_coeffs)
        return flux(rho, *args).coeffs.flatten()

    der = jacfwd(flux_wrap)

    def der_auto(rho, *args):
        values = rho.coeffs.ravel()
        if spatial:
            speed_bound = jnp.sum(jnp.abs(der(values, *args)), axis=1)
        else:
            # One directional derivative gives the entire diagonal for a local flux.
            _, diagonal = jvp(
                lambda x: flux_wrap(x, *args), (values,), (jnp.ones_like(values),)
            )
            speed_bound = jnp.abs(diagonal)
        return C.CochainP0(rho.complex, speed_bound)

    return der_auto
