"""Checks for bounded calibration with adjoint gradients."""

import numpy as np
import pytest
import jax
from scipy.optimize import OptimizeResult
from scipy.stats import qmc

from sr_traffic.fd import diagrams
from sr_traffic.data.data import load_dataset
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.calibration import baseline_bounds, calibrate, select_starts
from sr_traffic.utils.simulation import simulate_flux


@jax.enable_x64()
def test_del_castillo_finite_i80_trajectory():
    data, _ = load_dataset("I80", "prediction")
    model = BASELINES["del_castillo"]
    assert model.coefficients[2] >= np.max(data["rho_bnd"])
    fields = simulate_flux(
        data, lambda rho: model.flux(rho, *model.coefficients), data["num_t_points"]
    )
    assert all(np.isfinite(field).all() for field in fields)


@pytest.mark.parametrize("configured, expected", [(0.0, 0.7), (0.8, 0.8)])
def test_del_castillo_covers_all_prescribed_densities(configured, expected):
    bounds = [[0, 0, configured, 1], [1, 1, 1, 10]]
    data = {"rho_bnd": np.array([[0.2, 0.4], [0.3, 0.7]])}
    actual = baseline_bounds(diagrams.del_castillo_flux, bounds, data)
    np.testing.assert_equal(actual, [[0, 0, expected, 1], [1, 1, 1, 10]])
    assert baseline_bounds(diagrams.triangular_flux, bounds, data) == bounds


def test_select_starts_keeps_lowest_error_in_each_neighborhood():
    points = np.array([[0.15, 0.1], [0.1, 0.1], [0.8, 0.8], [0.5, 0.5]])
    scores = np.array([2.0, 1.0, 3.0, 1000.0])
    assert select_starts(points, scores) == [1, 2]


def test_screening_uses_scaled_distances_and_seeded_samples(monkeypatch):
    seen = []
    starts = []
    gradients = []

    def forward(x):
        seen.append(tuple(x))
        return 0.0

    def adjoint(x):
        gradients.append(tuple(x))
        return 0.0, np.zeros_like(x)

    def record_start(objective, start, **kwargs):
        starts.append(start)
        value, _ = objective(start)
        return OptimizeResult(
            x=start, fun=value, success=True, message="converged", nfev=1
        )

    monkeypatch.setattr("sr_traffic.fd.calibration.minimize", record_start)
    bounds = [[0.0, 2.0], [1.0, 102.0]]
    calibrate(forward, adjoint, bounds)
    assert len(set(seen)) == len(seen) == 1025
    assert (0.5, 52.0) in seen
    assert len(starts) == 12
    assert sorted(gradients) == sorted(map(tuple, starts))
    scaled = (np.array(starts) - bounds[0]) / np.ptp(bounds, axis=0)
    for i, point in enumerate(scaled):
        assert np.all(np.linalg.norm(scaled[:i] - point, axis=1) >= 0.15)

    first = set(map(tuple, starts))
    starts.clear()
    calibrate(forward, adjoint, bounds)
    assert set(map(tuple, starts)) == first


@pytest.mark.parametrize(
    "flux, initial_size",
    [
        (diagrams.Greenshields_flux, 1024),
        (diagrams.IDM_flux, 1024),
        (diagrams.triangular_flux, 1024),
        (diagrams.del_castillo_flux, 1024),
        (diagrams.Weidmann_flux, 64),
    ],
)
def test_only_weidmann_uses_de_screening(flux, initial_size, monkeypatch):
    def check_screen(points, scores):
        assert points.shape == (1025, 3)
        np.testing.assert_allclose(points[0], 0.5)
        initial = qmc.LatinHypercube(d=3, seed=11).random(initial_size)
        stop = 1 + initial_size
        np.testing.assert_allclose(points[1:stop], initial)
        np.testing.assert_allclose(scores, np.sum((2 * points) ** 2, axis=1))
        return [np.argmin(scores)]

    monkeypatch.setattr("sr_traffic.fd.calibration.select_starts", check_screen)
    fit = calibrate(
        lambda x: x @ x,
        lambda x: (x @ x, 2 * x),
        [[0.0] * 3, [2.0] * 3],
        flux=flux,
    )
    assert fit.success
    np.testing.assert_allclose(fit.x, np.zeros(3), atol=1e-10)
    np.testing.assert_allclose(fit.jac, 2 * fit.x)


def test_bounded_calibration_handles_invalid_starts():
    def objective(x):
        if x[0] <= 0.5:
            return np.nan, np.full_like(x, np.nan)
        delta = x - [0.8, 6.0]
        return delta @ delta, 2 * delta

    fit = calibrate(lambda x: objective(x)[0], objective, [[0.0, 2.0], [1.0, 5.0]])
    np.testing.assert_allclose(fit.x, [0.8, 5.0], atol=1e-5)
    assert fit.fun == pytest.approx(1.0)


def test_calibration_rejects_nonfinite_gradients():
    def invalid(x):
        return 0.0, np.full_like(x, np.nan)

    with pytest.raises(ValueError, match="No valid calibration result"):
        calibrate(lambda x: 0.0, invalid, [[0.0], [1.0]])


def test_failed_line_search_scores_returned_point(monkeypatch):
    def failed_search(objective, start, **kwargs):
        return OptimizeResult(
            x=start, fun=1000.0, success=False, message="ABNORMAL", nfev=1
        )

    monkeypatch.setattr("sr_traffic.fd.calibration.minimize", failed_search)
    fit = calibrate(lambda x: x @ x, lambda x: (x @ x, 2 * x), [[0.0], [1.0]])
    assert fit.fun == pytest.approx(fit.x @ fit.x)
