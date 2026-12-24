"""Regenerate the two I80 paper figures from the archived final fits."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dctkit import config

from compare import simulate_pair
from review import ROOT
from sr_traffic.data.data import load_dataset
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.utils.metrics import observation_errors

FIGURES = Path("paper/figures")
NAMES = [model.name for model in BASELINES.values()]
ROWS = ("Baseline", "Automodel")


def predictions(data, calibration, test):
    """Check all plotted trajectories against the full-precision comparison."""
    with (ROOT / "final/comparison.csv").open() as stream:
        scores = {row["baseline"]: row for row in csv.DictReader(stream)}
    pairs = []
    for key in BASELINES:
        row = scores[key]
        final = json.loads((ROOT / "final" / f"{key}.json").read_text())
        pair = []
        fields = simulate_pair(data, key, final)
        for prefix, (rho, v, _) in zip(("baseline_", ""), fields, strict=True):
            fit = observation_errors(calibration, rho, v, "prediction")[2]
            errors = observation_errors(test, rho, v, "prediction")
            names = ("calibration", "test_rho", "test_velocity", "test")
            np.testing.assert_allclose(
                [fit, *errors], [float(row[prefix + n]) for n in names], rtol=1e-8
            )
            pair.append([rho[1:-3], v[1:-3]])
        pairs.append(pair)
    # Row (baseline or corrected), diagram, field, position, time.
    return np.asarray(pairs).swapaxes(0, 1)


def plot_fields(observed, models, extent, split):
    fig, axes = plt.subplots(4, 6, figsize=(14, 8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.09, right=0.9, top=0.94, bottom=0.1, wspace=0.09, hspace=0.11
    )
    for ax, title in zip(axes[0], ["Measured", *NAMES], strict=True):
        ax.set_title(title, weight="bold", pad=9)
    for field, (label, cmap) in enumerate(
        [("Density (veh/ft)", "viridis"), ("Velocity (ft/s)", "magma")]
    ):
        values = models[:, :, field]
        lo = min(0, values.min())
        hi = max(observed[field].max(), values.max())
        rows = axes[2 * field : 2 * field + 2]
        for row, axes_row in enumerate(rows):
            axes_row[0].set_ylabel(ROWS[row], weight="bold")
            for ax, z in zip(axes_row, [observed[field], *values[row]], strict=True):
                image = ax.imshow(
                    z,
                    extent=extent,
                    origin="lower",
                    interpolation="nearest",
                    aspect="auto",
                    cmap=cmap,
                    vmin=lo,
                    vmax=hi,
                )
                ax.axvline(split, color="white", lw=1.4, ls="--")
                ax.set_yticks([100, 750, 1450])
                ax.set_xticks([150, 450, 750])
                ax.tick_params(length=0)
                ax.spines[:].set_visible(False)
        bar = fig.colorbar(image, ax=rows, pad=0.012, fraction=0.025, aspect=17)
        bar.set_label(label, weight="bold")
        bar.outline.set_visible(False)
    fig.supxlabel("Time (s)", y=0.017)
    fig.supylabel("Position (ft)", x=0.003)
    fig.savefig(FIGURES / "rho_v_f_plot_I80_prediction_automodel.png", dpi=300)
    plt.close(fig)


def plot_velocity(actual, predicted):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.099, right=0.99, top=0.92, bottom=0.155, wspace=0.09, hspace=0.11
    )
    for ax, title in zip(axes[0], NAMES, strict=True):
        ax.set_title(title, weight="bold", pad=9)
    for row, color in enumerate(("#31578a", "#00776e")):
        axes[row, 0].set_ylabel(ROWS[row], weight="bold")
        for ax, velocity in zip(axes[row], predicted[row], strict=True):
            ax.scatter(actual, velocity, s=3, color=color, alpha=0.2, linewidths=0)
            negative = velocity < 0
            ax.scatter(
                actual[negative],
                velocity[negative],
                s=10,
                facecolors="none",
                edgecolors=color,
                linewidths=0.8,
            )
            ax.plot([0, 45], [0, 45], color="#c6381b", lw=1.3)
            ax.set(
                xlim=(0, 45),
                ylim=(-5, 45),
                xticks=[0, 20, 40],
                yticks=[0, 20, 40],
                aspect="equal",
            )
            ax.set_axisbelow(True)
            ax.grid(color="#e1e5eb", lw=0.7)
            ax.spines[:].set_color("#aeb6bf")
    fig.supxlabel("Measured velocity (ft/s)", y=0.02)
    fig.supylabel("Predicted velocity (ft/s)", x=0.008)
    fig.savefig(FIGURES / "pred_actual_velocity_I80_prediction_automodel.png", dpi=300)
    plt.close(fig)


def main():
    config()
    data, (_, _, calibration, test) = load_dataset("I80", "prediction")
    # Match the interior cells and primal velocity samples used by load_dataset.
    scale = np.array([data["density_max"], data["V"]])[:, None, None]
    observed = np.array([data["density"][1:-3], data["vP0"][1:-4]]) * scale
    models = predictions(data, calibration, test) * scale
    times = data["t_sampled_circ"] * data["t_len"]
    start = int(test[0, 0])
    dt = times[1] - times[0]
    x = data["x_sampled"] * data["L_dim"]
    extent = (times[0] - dt / 2, times[-1] + dt / 2, x[1], x[-4])

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})
    plot_fields(observed, models, extent, times[start] - dt / 2)
    plot_velocity(observed[1, :, start:], models[:, :, 1, :, start:])


if __name__ == "__main__":
    main()
