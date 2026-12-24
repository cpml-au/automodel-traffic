"""Evaluation metrics shared by traffic-model workflows."""

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata


def rank_errors(errors):
    """Rank finite errors within each column, leaving failed simulations unranked."""
    values = np.asarray(errors, dtype=float)
    return rankdata(
        np.where(np.isfinite(values), values, np.nan),
        axis=0,
        method="min",
        nan_policy="omit",
    )


def total_travel_time(
    density: npt.NDArray, time: npt.NDArray, position: npt.NDArray
) -> float:
    """Integrate density over time and road position."""
    return float(np.trapezoid(np.trapezoid(density, time, axis=1), position))


def relative_tts_error(
    true_density: npt.NDArray,
    model_density: npt.NDArray,
    time: npt.NDArray,
    position: npt.NDArray,
) -> float:
    """Return relative error in the space-time integral of density."""

    tts_true = total_travel_time(true_density, time, position)
    tts_model = total_travel_time(model_density, time, position)
    return float(np.abs((tts_model - tts_true) / tts_true))


def prediction_errors(true_rho, true_v, model_rho, model_v):
    """Return relative L2 errors and the aggregate calibration objective."""
    e_rho = jnp.linalg.norm(model_rho - true_rho) / jnp.linalg.norm(true_rho)
    e_v = jnp.linalg.norm(model_v - true_v) / jnp.linalg.norm(true_v)
    return e_rho, e_v, 50.0 * (e_rho**2 + e_v**2)


def observation_errors(observations, rho, velocity, task):
    """Match sampled fields to the interior rows returned by load_dataset."""
    if task == "prediction":
        times = slice(int(observations[0, 0]), int(observations[-1, 0]) + 1)
        indices = (slice(1, -3), times)
    elif task == "reconstruction":
        count = len(observations) // rho.shape[1]
        indices = (observations[:count, 0].astype(int) + 1, slice(None))
    else:
        raise ValueError(f"Unsupported task: {task}")

    return prediction_errors(
        observations[:, 1],
        observations[:, 2],
        rho[indices].ravel("F"),
        velocity[indices].ravel("F"),
    )
