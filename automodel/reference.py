"""Compute baseline scores for correction selection and plots."""

import json

import jax.numpy as jnp
from dctkit import config
from dctkit.dec import cochain as C

from sr_traffic.data.data import load_dataset
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.evaluation import (
    VALIDATION_WINDOWS,
    validation_errors,
    validation_summary,
)
from sr_traffic.utils.metrics import observation_errors
from sr_traffic.utils.simulation import simulate_flux


def identity_scores():
    config()
    data, (train, validation, _, _) = load_dataset("I80", "prediction")
    steps = int(validation[-1, 0]) * data["step"] + 1
    records = {}
    for key, baseline in BASELINES.items():

        def flux(rho):
            base = baseline.flux(rho, *baseline.coefficients)
            return C.cochain_mul(
                base, C.CochainP0(rho.complex, jnp.ones_like(rho.coeffs))
            )

        density, velocity, _ = simulate_flux(data, flux, steps)
        record = {"expression": "1", "parameter_count": 0}
        errors = validation_errors(validation, density, velocity)
        record["windows"] = {
            f"{lo}-{hi}": dict(rho_error=er, velocity_error=ev, error=loss)
            for (lo, hi), (er, ev, loss) in zip(VALIDATION_WINDOWS, errors, strict=True)
        }
        for name, (er, ev, score) in [
            ("train", observation_errors(train, density, velocity, "prediction")),
            ("validation", validation_summary(errors)),
        ]:
            record[name] = float(score)
            record[name + "_rho_error"] = float(er)
            record[name + "_velocity_error"] = float(ev)
        records[key] = record
    return records


if __name__ == "__main__":
    print(json.dumps(identity_scores(), indent=2, allow_nan=False))
