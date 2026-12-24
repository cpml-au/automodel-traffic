"""The correction template shares the baseline prediction and scoring path."""

import jax
import jax.numpy as jnp
import pytest
import numpy as np
from dctkit.dec import cochain as C

from sr_traffic.data.data import load_dataset
from sr_traffic.fd.adjoint import make_objectives
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.evaluation import evaluate_correction, validation_summary
from sr_traffic.utils.metrics import observation_errors
from sr_traffic.utils.simulation import simulate_flux


@jax.enable_x64()
def test_validation_multiplier_scales_the_flux_before_simulation():
    data, (_, validation, _, _) = load_dataset("I80", "prediction")
    baseline = BASELINES["greenshields"]
    speed, jam_density = baseline.coefficients
    steps = int(validation[-1, 0]) * data["step"] + 1

    def multiplier(rho, parameters):
        (scale,) = parameters
        return C.CochainP0(rho.complex, 0 * rho.coeffs + scale)

    for scale in (1.0, 0.9):
        rho, v, _ = simulate_flux(
            data, lambda x: baseline.flux(x, speed * scale, jam_density), steps
        )
        expected = [
            observation_errors(block, rho, v, "prediction")
            for block in np.split(validation, 4)
        ]
        actual = evaluate_correction("greenshields", multiplier, (scale,), "validation")
        np.testing.assert_allclose(actual, expected, rtol=1e-8)
        er, ev, mean = validation_summary(actual)
        assert mean == pytest.approx(sum(float(row[2]) for row in expected) / 4)
        assert mean == pytest.approx(50 * (er**2 + ev**2))
        pooled = observation_errors(validation, rho, v, "prediction")[2]
        assert mean != pytest.approx(float(pooled))


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("spatial", [False, True])
@jax.enable_x64()
def test_correction_gradient_matches_independent_simulation(name, spatial):
    data, (_, _, calibration, _) = load_dataset("I80", "prediction")
    observations = calibration[calibration[:, 0] < 4]
    steps = int(observations[-1, 0]) * data["step"] + 1
    baseline = BASELINES[name]

    def multiplier(rho, parameters):
        a, b = parameters
        feature = rho.coeffs
        if spatial:
            kernel = C.CochainP0(rho.complex, jnp.ones_like(feature))
            avg = C.convolution(rho, kernel, kernel_window=3).coeffs * (
                (rho.complex.num_nodes - 1) / 3
            )
            feature = avg - rho.coeffs
        return C.CochainP0(rho.complex, jnp.exp(a + b * feature))

    @jax.jit
    def reference(parameters):
        def flux(rho):
            base = baseline.flux(rho, *baseline.coefficients)
            return C.cochain_mul(base, multiplier(rho, parameters))

        rho, v, _ = simulate_flux(data, flux, steps)
        return observation_errors(observations, rho, v, "prediction")[2]

    forward, adjoint = make_objectives(
        data,
        observations,
        baseline.flux,
        "prediction",
        multiplier=multiplier,
        coefficients=baseline.coefficients,
        spatial=spatial,
    )
    x = np.array([-0.01, 0.03])
    value, gradient = adjoint(x)
    np.testing.assert_allclose(value, reference(x), rtol=1e-10)
    np.testing.assert_allclose(forward(x), value, rtol=1e-10)
    h = 1e-7
    numerical = [
        (reference(x + d) - reference(x - d)) / (2 * h) for d in h * np.eye(len(x))
    ]
    np.testing.assert_allclose(gradient, numerical, rtol=1e-4, atol=1e-5)
