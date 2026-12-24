"""Screen with LHS or Weidmann's DE search, then refine by adjoint L-BFGS-B."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import jax.numpy as jnp
import numpy as np
import yaml
from dctkit import config
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from sr_traffic.data.data import load_dataset
from sr_traffic.fd import diagrams
from sr_traffic.fd.adjoint import make_objectives
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.feasibility import make_feasibility_check
from sr_traffic.utils.metrics import observation_errors
from sr_traffic.utils.simulation import simulate_flux


def select_starts(unit_points, scores):
    """Keep low-error starts separated in the unit hypercube."""
    selected = []
    for index in np.argsort(scores, kind="stable"):
        if not np.isfinite(scores[index]) or scores[index] >= 1e3:
            continue
        if all(
            np.linalg.norm(unit_points[index] - unit_points[j]) >= 0.15
            for j in selected
        ):
            selected.append(index)
            if len(selected) == 12:
                break
    if not selected:
        raise ValueError("No valid calibration start within the configured bounds")
    return selected


def screen_lhs(forward, lower, upper, pool):
    sample = qmc.LatinHypercube(d=len(lower), seed=11).random(1024)
    points = np.vstack((np.full(len(lower), 0.5), sample))
    starts = qmc.scale(points, lower, upper)
    scores = np.array(list(pool.map(lambda x: float(forward(x)), starts)))
    return points, scores


def screen_de(forward, lower, upper, pool):
    """Keep every DE proposal in evaluation order, including rejected trials."""
    samples = [np.full((1, len(lower)), 0.5)]

    def score(unit):
        value = float(forward(lower + unit * (upper - lower)))
        return value if np.isfinite(value) and value < 1e3 else 1e3

    losses = [score(samples[0][0])]

    def evaluate_batch(function, points):
        samples.append(points.copy())
        values = list(pool.map(function, points))
        losses.extend(values)
        return values

    initial = qmc.LatinHypercube(d=len(lower), seed=11).random(64)
    differential_evolution(
        score,
        [(0.0, 1.0)] * len(lower),
        strategy="best1bin",
        init=initial,
        seed=11,
        maxiter=15,
        tol=0,
        atol=0,
        polish=False,
        updating="deferred",
        workers=evaluate_batch,
    )
    return np.vstack(samples), np.asarray(losses)


def calibrate(forward, adjoint, bounds, *, flux=None, feasible=None):
    """Rank starts by forward loss and use the adjoint only for refinement."""
    start = time.perf_counter()
    lower, upper = np.asarray(bounds, dtype=float)
    intervals = list(zip(lower, upper, strict=True))
    if flux is diagrams.Weidmann_flux:
        method, screen = "DE", screen_de
    else:
        method, screen = "LHS", screen_lhs
    print(f"Calibration started: {method} + adjoint L-BFGS-B", flush=True)

    def screen_loss(x):
        if feasible is not None and not feasible(x):
            return 1e3
        return forward(x)

    def objective(x):
        if feasible is not None and not feasible(x):
            return 1e3, np.zeros_like(x)
        value, gradient = adjoint(x)
        if not np.isfinite(value) or value >= 1e3 or not np.all(np.isfinite(gradient)):
            return 1e3, np.zeros_like(x)
        return float(value), np.asarray(gradient)

    def refine(index):
        fit = minimize(
            objective,
            starts[index],
            jac=True,
            method="L-BFGS-B",
            bounds=intervals,
            options={"maxiter": 100, "ftol": 1e-9, "maxls": 40},
        )
        if not fit.success:
            # A failed line search can report the loss of a rejected trial.
            fit.fun, fit.jac = objective(fit.x)
        print(
            f"Start {index}: {scores[index]} -> {fit.fun}, "
            f"{fit.nfev} evaluations, {fit.message}",
            flush=True,
        )
        return fit

    with ThreadPoolExecutor(max_workers=4) as pool:
        unit_points, scores = screen(screen_loss, lower, upper, pool)
        starts = qmc.scale(unit_points, lower, upper)
        selected = select_starts(unit_points, scores)
        elapsed = time.perf_counter() - start
        print(
            f"Selected {len(selected)} starts from {len(starts)} points in {elapsed} s",
            flush=True,
        )
        best = min(pool.map(refine, selected), key=lambda fit: fit.fun)
    if best.fun >= 1e3:
        raise ValueError("No valid calibration result from the selected starts")
    return best


def fit_correction(baseline_key, multiplier, bounds, *, spatial=False, final=False):
    """Fit on training rows, adding validation only for the selected model."""
    baseline = BASELINES[baseline_key]
    data, (train, _, calibration, _) = load_dataset("I80", "prediction")
    observations = calibration if final else train
    forward, adjoint = make_objectives(
        data,
        observations,
        baseline.flux,
        "prediction",
        multiplier=multiplier,
        coefficients=baseline.coefficients,
        spatial=spatial,
    )
    feasible = make_feasibility_check(data["S"], baseline, multiplier, spatial)
    return calibrate(forward, adjoint, bounds, flux=baseline.flux, feasible=feasible)


def baseline_bounds(flux, bounds, data):
    """Keep the Del Castillo power in its domain at all prescribed boundaries."""
    if flux is not diagrams.del_castillo_flux:
        return bounds
    constrained = np.array(bounds, dtype=float)
    constrained[0, 2] = max(constrained[0, 2], np.max(data["rho_bnd"]))
    return constrained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as config_file:
        settings = yaml.safe_load(config_file)

    config()
    task = settings["task"]
    flux = getattr(diagrams, settings["flux"])
    data_info, (_, _, observations, _) = load_dataset(settings["road_name"], task)
    forward, adjoint = make_objectives(data_info, observations, flux, task)
    tic = time.perf_counter()
    bounds = baseline_bounds(flux, settings["bounds"], data_info)
    best = calibrate(forward, adjoint, bounds, flux=flux)
    print(f"Done in {time.perf_counter() - tic} s!")
    print(f"Calibration E_data = {best.fun}")
    print(best.x.tolist())

    # Compute full-road diagnostics only after selecting the coefficients.
    rho_computed, v_computed, f_computed = simulate_flux(
        data_info, lambda rho: flux(rho, *best.x), data_info["num_t_points"]
    )
    _, _, error = observation_errors(observations, rho_computed, v_computed, task)
    np.testing.assert_allclose(error, best.fun, rtol=1e-8, atol=1e-10)

    v_computed = v_computed.at[:, 0].set(data_info["v"][:, 0])
    v_computed = v_computed.at[0, :].set(data_info["v"][0, :])
    v_computed = v_computed.at[-3:, :].set(data_info["v"][-3:, :])

    f_computed = f_computed.at[:, 0].set(data_info["flow"][:, 0])
    f_computed = f_computed.at[0, :].set(data_info["flow"][0, :])
    f_computed = f_computed.at[-3:, :].set(data_info["flow"][-3:, :])

    # compute errors
    rho_norm = jnp.sqrt(jnp.sum(jnp.square(data_info["density"])))
    v_norm = jnp.sqrt(jnp.sum(jnp.square(data_info["v"])))
    f_norm = jnp.sqrt(jnp.sum(jnp.square(data_info["flow"])))

    rho_error = (
        jnp.sqrt(jnp.sum(jnp.square(rho_computed - data_info["density"]))) / rho_norm
    )
    v_error = jnp.sqrt(jnp.sum(jnp.square(v_computed - data_info["v"]))) / v_norm
    f_error = jnp.sqrt(jnp.sum(jnp.square(f_computed - data_info["flow"]))) / f_norm

    print(rho_error, v_error, f_error)


if __name__ == "__main__":
    main()
