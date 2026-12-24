"""Evaluate classical and multiplicatively corrected traffic fluxes."""

from typing import Dict

import numpy as np
import numpy.typing as npt
from dctkit.dec import cochain as C

from sr_traffic.data.data import load_dataset
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.feasibility import make_feasibility_check
from sr_traffic.utils.flat import primal_values
from sr_traffic.utils.metrics import observation_errors
from sr_traffic.utils.simulation import simulate_flux

_OTHER_COEFFICIENTS = {
    ("US101", "prediction"): {
        "greenshields": (0.79197062, 0.51105397),
        "weidmann": (0.5893936, 0.54700764, 0.541796),
        "triangular": (0.42595455, 1.40987626, 7.19902727),
        "idm": (0.13046561, 0.68253887, 0.05752636, 0.49775953),
    },
    ("US101", "reconstruction"): {
        "greenshields": (0.7639689, 0.53459349),
        "weidmann": (0.56370847, 0.53356334, 0.541796),
        "triangular": (0.42595455, 1.31832772, 7.19902727),
        "idm": (0.13046561, 0.74381154, 0.05752636, 0.54561196),
    },
    ("I80", "reconstruction"): {
        "greenshields": (0.67221695, 0.53916011),
        "weidmann": (0.58670242, 0.71605332, 0.32424757),
        "triangular": (0.37468432, 1.28975743, 7.48885539),
        "idm": (0.43936351, 0.95108984, 0.16251414, 0.58307378),
    },
}


def rescale_rho_v_f(
    rhoP0: npt.NDArray,
    rho: npt.NDArray,
    v: npt.NDArray,
    f: npt.NDArray,
    data_info: Dict,
):
    return (
        rhoP0 * data_info["density_max"],
        rho * data_info["density_max"],
        v * data_info["V"],
        f * data_info["density_max"] * data_info["V"],
    )


def simulate_models(data_info: Dict, road_name: str, task: str):
    """Simulate the classical baselines and prepare fields for plots and tables."""

    def simulate(flux, coefficients):
        rho, v, f = simulate_flux(
            data_info,
            lambda x: flux(x, *coefficients),
            data_info["num_t_points"],
        )
        rho_p = primal_values(data_info["S"], data_info["flats"], rho)[:-1]
        # The velocity at the initial time contributes to the calibration score.
        v = v.at[0, :].set(data_info["v"][0, :])
        v = v.at[-3:, :].set(data_info["v"][-3:, :])
        f = f.at[:, 0].set(data_info["flow"][:, 0])
        f = f.at[0, :].set(data_info["flow"][0, :])
        f = f.at[-3:, :].set(data_info["flow"][-3:, :])
        rho_p, rho, v, f = rescale_rho_v_f(rho_p, rho, v, f, data_info)
        return dict(rho=rho, rhoP0=rho_p, v=v, f=f)

    coefficients = (
        {key: model.coefficients for key, model in BASELINES.items()}
        if (road_name, task) == ("I80", "prediction")
        else _OTHER_COEFFICIENTS[road_name, task]
    )
    return {
        BASELINES[key].name: simulate(BASELINES[key].flux, values)
        for key, values in coefficients.items()
    }


VALIDATION_WINDOWS = ((64, 74), (75, 85), (86, 96), (97, 107))


def validation_errors(rows, density, velocity):
    """Score each inclusive I80 time window on the same continuous trajectory."""
    errors = []
    for start, end in VALIDATION_WINDOWS:
        window = rows[(rows[:, 0] >= start) & (rows[:, 0] <= end)]
        np.testing.assert_array_equal(
            np.unique(window[:, 0]), np.arange(start, end + 1)
        )
        errors.append(observation_errors(window, density, velocity, "prediction"))
    return np.asarray(errors, dtype=float)


def validation_summary(errors):
    """Use RMS component errors so 50 * (rho² + v²) is the mean window loss."""
    rho, velocity = np.sqrt(np.mean(errors[:, :2] ** 2, axis=0))
    return float(rho), float(velocity), float(np.mean(errors[:, 2]))


def simulate_correction(
    data, baseline_key, multiplier, parameters, steps, *, spatial=False
):
    """Simulate a physically admissible correction on the full road."""
    baseline = BASELINES[baseline_key]
    feasible = make_feasibility_check(data["S"], baseline, multiplier, spatial)
    if not feasible(parameters):
        raise ValueError("Correction violates the physical feasibility constraints")

    def flux(rho):
        base = baseline.flux(rho, *baseline.coefficients)
        return C.cochain_mul(base, multiplier(rho, parameters))

    return simulate_flux(data, flux, steps)


def evaluate_correction(
    baseline_key, multiplier, parameters, split="validation", *, spatial=False
):
    """Return one error triple per validation window, or one for the other splits."""
    data, (train, validation, calibration, test) = load_dataset("I80", "prediction")
    observations = {
        "train": train,
        "validation": validation,
        "calibration": calibration,
        "test": test,
    }[split]

    steps = int(observations[-1, 0]) * data["step"] + 1
    rho, v, _ = simulate_correction(
        data, baseline_key, multiplier, parameters, steps, spatial=spatial
    )
    if split == "validation":
        return validation_errors(observations, rho, v)
    return observation_errors(observations, rho, v, "prediction")
