"""Shared Godunov simulation for calibration and evaluation."""

import jax.numpy as jnp

from sr_traffic.fd.diagrams import define_flux_der
from sr_traffic.utils.godunov import godunov_solver


def simulate_flux(data, flux, steps):
    """Evolve a flux from the initial state and sample at observation times."""
    fields = godunov_solver(
        data["rho_0"],
        data["S"],
        jnp.asarray(data["rho_bnd"][:, :steps]),
        flux,
        define_flux_der(data["S"], flux),
        data["delta_t_refined"],
        0.0,
        data["flats"],
        steps,
    )
    return tuple(field[:, :: data["step"]] for field in fields)
