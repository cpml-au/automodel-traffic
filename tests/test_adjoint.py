"""Check the adjoint against the original calibration solver."""

import jax
import numpy as np
import pytest

from sr_traffic.data.data import load_dataset
from sr_traffic.fd.adjoint import make_objectives
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.utils.metrics import observation_errors
from sr_traffic.utils.simulation import simulate_flux


@pytest.mark.parametrize(
    "name, parameters",
    [
        ("greenshields", [0.5, 0.65]),
        ("idm", [0.5, 0.5, 0.5, 0.5]),
        ("weidmann", [0.55, 0.65, 5.0]),
        ("triangular", [0.35, 2.5, 5.0]),
        ("del_castillo", [0.35, 0.6, 0.7, 3.2]),
    ],
)
@jax.enable_x64()
def test_adjoint_matches_original_solver(name, parameters):
    data, (_, _, calibration, _) = load_dataset("I80", "prediction")
    flux = BASELINES[name].flux
    observations = calibration[calibration[:, 0] < 4]
    steps = int(observations[-1, 0] * data["step"] + 1)

    @jax.jit
    def reference(x):
        rho, v, _ = simulate_flux(data, lambda state: flux(state, *x), steps)
        return observation_errors(observations, rho, v, "prediction")[2]

    x = np.array(parameters)
    forward, adjoint = make_objectives(data, observations, flux, "prediction")
    value, gradient = adjoint(x)
    np.testing.assert_allclose(forward(x), value, rtol=1e-10)
    h = 1e-7
    numerical = [
        (reference(x + d) - reference(x - d)) / (2 * h) for d in h * np.eye(len(x))
    ]
    np.testing.assert_allclose(value, reference(x), rtol=1e-10)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-4, atol=1e-5)
