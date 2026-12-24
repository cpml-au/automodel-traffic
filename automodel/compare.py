"""Summarize the 225 attempts and verify the five archived I80 final scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from dctkit import config

import template
from review import KEYS, ROOT, load_model, records
from sr_traffic.data.data import load_dataset
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.complexity import selection_key
from sr_traffic.fd.evaluation import simulate_correction, validation_errors
from sr_traffic.utils.metrics import (
    observation_errors,
    relative_tts_error,
    total_travel_time,
)
from sr_traffic.utils.simulation import simulate_flux


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def simulate_pair(data, key, final):
    """Run the stored baseline and its selected correction on the same grid."""
    load_model(final["model"])
    assert template.EXPRESSION == final["expression"]
    baseline = BASELINES[key]
    steps = data["num_t_points"]
    base = simulate_flux(
        data, lambda x: baseline.flux(x, *baseline.coefficients), steps
    )
    corrected = simulate_correction(
        data,
        key,
        template.multiplier,
        final["parameters"],
        steps,
        spatial=template.SPATIAL,
    )
    return base, corrected


def main(root=ROOT):
    config()
    data, (_, validation, calibration, test) = load_dataset("I80", "prediction")
    interval = slice(int(test[0, 0]), int(test[-1, 0]) + 1)
    time = data["t_sampled_circ"][interval] * data["t_len"]
    edges = data["x_sampled"]
    position = (edges[1:] + edges[:-1]) / 2 * data["L_dim"]
    observed = data["density"][:, interval] * data["density_max"]
    observed_tts = total_travel_time(observed, time, position)

    def scores(fields):
        rho, velocity, _ = fields
        _, _, fit = observation_errors(calibration, rho, velocity, "prediction")
        er, ev, error = observation_errors(test, rho, velocity, "prediction")
        # Travel time includes the prescribed boundary cells, as in fd/results.py.
        predicted = np.asarray(rho)[:, interval] * data["density_max"]
        return dict(
            calibration=float(fit),
            test=float(error),
            test_rho=float(er),
            test_velocity=float(ev),
            test_tts_seconds=total_travel_time(predicted, time, position),
            test_tts_error=relative_tts_error(observed, predicted, time, position),
        )

    winners = json.loads((root / "meta_5/selection.json").read_text())
    rows = list(records(5, root))
    candidates = []
    for row in rows:
        last = row["bound_history"][-1]
        candidates.append(
            dict(
                baseline=row["baseline"],
                model=row["model"],
                family=row["family"],
                expression=row["expression"],
                tree_nodes=row["tree_nodes"],
                limit=last["limit"],
                hit=last["hit"],
                eligible=row.get("eligible", True),
                reason=row.get("reason"),
                train=row["train"],
                validation=row.get("validation"),
                parameters=row["parameters"],
                history=json.dumps(row["bound_history"]),
            )
        )

    summary = []
    for key in KEYS:
        winner = winners[key]
        final = json.loads((root / "final" / f"{key}.json").read_text())
        for field in ("baseline", "model", "expression", "spatial"):
            assert winner[field] == final[field]
        base_fields, corrected_fields = simulate_pair(data, key, final)
        base, corrected = scores(base_fields), scores(corrected_fields)
        baseline_windows = winner["baseline_windows"]
        np.testing.assert_allclose(
            list(baseline_windows.values()),
            validation_errors(validation, *base_fields[:2])[:, 2],
            rtol=1e-9,
        )
        attempts = [r for r in rows if r["baseline"] == key]
        eligible = [r for r in attempts if r.get("eligible", True)]
        selected = min(eligible, key=lambda r: selection_key(r, baseline_windows))
        assert selected["model"] == winner["model"]
        assert selected["validation"] == winner["validation"]
        np.testing.assert_allclose(
            [
                corrected["calibration"],
                corrected["test"],
                corrected["test_rho"],
                corrected["test_velocity"],
            ],
            [
                final["calibration"],
                final["test"],
                final["rho_error"],
                final["velocity_error"],
            ],
            rtol=1e-8,
            atol=1e-10,
        )
        summary.append(
            dict(
                baseline=key,
                attempted=len(attempts),
                eligible=len(eligible),
                expanded=sum(len(r["bound_history"]) > 1 for r in attempts),
                hits=sum(r["bound_history"][-1]["hit"] for r in eligible),
                model=winner["model"],
                expression=winner["expression"],
                tree_nodes=winner["tree_nodes"],
                train_parameters=winner["parameters"],
                train_limit=winner["bounds"][1][0],
                train=winner["train"],
                validation=winner["validation"],
                **{
                    f"validation_{label}": w["error"]
                    for label, w in winner["windows"].items()
                },
                final_parameters=final["parameters"],
                final_limit=final["bounds"][1][0],
                observed_test_tts_seconds=observed_tts,
                **{f"baseline_{name}": value for name, value in base.items()},
                **corrected,
                test_reduction_pct=100 * (1 - corrected["test"] / base["test"]),
            )
        )
    write_csv(root / "candidates.csv", candidates)
    write_csv(root / "final/comparison.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
