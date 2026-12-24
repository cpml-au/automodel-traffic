import numpy as np
import jax.numpy as jnp
from dctkit import config
from sr_traffic.data.data import load_dataset
from sr_traffic.fd.evaluation import rescale_rho_v_f, simulate_models
from sr_traffic.utils.metrics import prediction_errors, rank_errors, relative_tts_error
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import numpy.typing as npt
from typing import Dict
import argparse
from pathlib import Path

config()

RESULTS_ROOT = Path(__file__).resolve().parents[3] / "results"


def plot_diagrams(
    results: Dict,
    rhoP0: npt.NDArray,
    v: npt.NDArray,
    f: npt.NDArray,
    name_diagram: str,
    test_name: str,
    train_idx: npt.NDArray,
    test_idx: npt.NDArray,
    task: str,
):

    if name_diagram == "velocity":
        diagram = v
        diagram_idx = "v"
    elif name_diagram == "flux":
        diagram = f
        diagram_idx = "f"
    if task == "prediction":
        train_idx_slice = (slice(None), train_idx)
        test_idx_slice = (slice(None), test_idx)
    elif task == "reconstruction":
        train_idx_slice = (train_idx, slice(None))
        test_idx_slice = (test_idx, slice(None))
    models_names = list(results.keys())
    num_models = len(models_names)

    fig_dim = (3 * num_models, 4)
    fig, axes = plt.subplots(1, num_models, figsize=fig_dim)
    for i in range(num_models):
        name = models_names[i]
        axes[i].scatter(
            results[name]["rhoP0"][1:-3, 1:].flatten(),
            results[name][diagram_idx][1:-3, 1:].flatten(),
            marker=".",
            s=5,
            label="Model",
            c="#ff0000",
            zorder=1,
        )
        axes[i].scatter(
            rhoP0[train_idx_slice].flatten(),
            diagram[train_idx_slice].flatten(),
            marker=".",
            s=5,
            label="Calibration Data",
            c="#4757fb",
            zorder=0,
        )
        axes[i].scatter(
            rhoP0[test_idx_slice].flatten(),
            diagram[test_idx_slice].flatten(),
            marker=".",
            s=5,
            label="Test Data",
            c="#0ea4f0",
            zorder=0,
        )
        axes[i].set_xlabel(r"$\rho$ (veh/ft)")
        axes[i].set_ylabel(r"$\rho\,V(\rho)$ (veh/s)")
        axes[i].set_yticks([0, 1, 2, 3])
        axes[i].set_title(name)

    handles, labels = axes[i].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        bbox_to_anchor=(0.63, 1.15),
        ncol=3,
        fancybox=True,
        shadow=True,
        fontsize=18,
        markerscale=3,
    )
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / f"{name_diagram}_{test_name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.clf()


def make_rect(xy: npt.NDArray, width: float, height: float, color: str):
    return patches.Rectangle(
        xy,
        width,
        height,
        linewidth=2,
        edgecolor=color,
        facecolor="none",
        clip_on=False,
        zorder=10,
    )


def rho_v_plot(
    results,
    data_info,
    v,
    x_sampled_circ,
    test_name,
    x_ticks,
    y_ticks,
    cb_ticks,
    road_name,
    task,
):
    models_names = list(results.keys())
    num_models = len(models_names)
    data_list = [data_info["density"], v]
    data_names = ["rho", "v"]
    cbar_names = [r"$\rho$ (veh/ft)", r"$v$ (ft/s)"]

    fig, axes = plt.subplots(2, 1 + num_models, figsize=(3.4 * (1 + num_models), 5.4))

    x_mesh, t_mesh = np.meshgrid(x_sampled_circ[:-3], data_info["t_sampled_circ"])

    cmap = "rainbow"

    if task == "prediction":
        rect_0_train = make_rect((2.5, 10), 535.0, 1500.0, "red")
        rect_1_train = make_rect((2.5, 10), 535.0, 1500.0, "red")
        rect_0_test = make_rect((542.5, 10), 355, 1500.0, "#FF7F50")
        rect_1_test = make_rect((542.5, 10), 355, 1500.0, "#FF7F50")

        rect_train = [rect_0_train, rect_1_train]
        rect_test = [rect_0_test, rect_1_test]
    elif task == "reconstruction":
        if road_name == "I80":
            x_idx = [
                50.0,
                310.0,
                430.0,
                610.0,
                770.0,
                1050.0,
                1210.0,
                1330.0,
                1430.0,
            ]
            x_magn = [40.0, 20.0, 80.0, 20.0, 20.0, 40.0, 40.0, 20.0, 40.0]
            t_start_end = [2.5, 895.0]
        elif road_name == "US101":
            x_idx = [
                10.0,
                50.0,
                310.0,
                430.0,
                610.0,
                770.0,
                1050.0,
                1230.0,
                1450.0,
                1510.0,
                1670.0,
                1750.0,
                1810.0,
            ]
            x_magn = [
                20.0,
                40.0,
                20.0,
                60.0,
                20.0,
                20.0,
                40.0,
                20.0,
                20.0,
                20.0,
                20.0,
                40.0,
                60.0,
            ]
            t_start_end = [2.5, 2695]

    for i, data_entry in enumerate(data_list):
        vmin = np.min(data_entry.T)
        vmax = np.max(data_entry.T)

        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        data_plot = axes[i, 0].contourf(
            t_mesh, x_mesh, data_entry[:-3].T, levels=100, cmap=cmap, norm=norm
        )
        for j in range(num_models):
            axes[i, j + 1].contourf(
                t_mesh,
                x_mesh,
                results[models_names[j]][data_names[i]][:-3].T,
                levels=100,
                cmap=cmap,
                norm=norm,
            )
            # Title
            if i == 0:
                if task == "prediction":
                    axes[i, 0].add_patch(rect_train[i])
                    axes[i, 0].add_patch(rect_test[i])
                elif task == "reconstruction":
                    for k in range(len(x_idx)):
                        rect = make_rect(
                            (t_start_end[0], x_idx[k]),
                            t_start_end[1],
                            x_magn[k],
                            "#FF00FF",
                        )
                        axes[i, 0].add_patch(rect)

                axes[i, 0].set_title("Data")
                axes[i, j + 1].set_title(models_names[j])

        # Add one colorbar per row
        fig.colorbar(
            data_plot,
            ax=axes[i, :],
            orientation="vertical",
            fraction=0.05,
            pad=0.01,
            label=cbar_names[i],
            ticks=cb_ticks[i],
        )

    # Axis labels
    for i in range(2):
        axes[i, 0].set_ylabel("x (ft)")
    for j in range(num_models + 1):
        axes[-1, j].set_xlabel("t (s)")

    for i in range(2):
        for j in range(num_models + 1):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    # Axis ticks
    for i in range(2):
        axes[i, 0].set_yticks(y_ticks)
    for j in range(num_models + 1):
        axes[-1, j].set_xticks(x_ticks)

    plt.savefig(
        RESULTS_DIR / f"rho_v_f_plot_{test_name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.clf()


def predicted_true_plots(results: Dict, v: npt.NDArray, f: npt.NDArray, test_name: str):
    count = len(results)
    for key, label, observed in (("f", "Flux", f), ("v", "Velocity", v)):
        fig, axes = plt.subplots(1, count, figsize=(3 * count, count))
        actual = observed.flatten()
        for ax, (name, model) in zip(axes, results.items(), strict=True):
            ax.scatter(actual, model[key].flatten(), marker=".", s=5, c="#0ea4f0")
            ax.set_aspect("equal")
            ax.scatter(actual, actual, marker=".", s=5, c="#ff0000")
            ax.set(xlabel=f"{label} true", ylabel=f"{label} predicted", title=name)
        fig.tight_layout()
        fig.savefig(
            RESULTS_DIR / f"pred_actual_{label.lower()}_{test_name}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def format_rows(rows, ranked_columns):
    """Format the same values and full-precision ranks for Markdown and LaTeX."""
    ranks = rank_errors([row[1:] for row in rows])
    markdown, latex = [], []
    for (name, *values), row_ranks in zip(rows, ranks, strict=True):
        md_row, tex_row = [name], [name]
        for j, (value, rank) in enumerate(zip(values, row_ranks, strict=True)):
            text = f"{value:.3f}" if np.isfinite(value) else "NaN"
            if j in ranked_columns and np.isfinite(rank):
                text += f" ({rank:g})"
            md_row.append(f"**{text}**" if rank == 1 else text)
            tex_row.append(f"\\textbf{{{text}}}" if rank == 1 else text)
        markdown.append(md_row)
        latex.append(tex_row)
    return markdown, latex


def save_tables(results, train_idx, test_idx, road_name, task, t_vec, x_vec):
    """Compute each calibration and test score once for both reports."""
    if task == "prediction":
        train_slice = (slice(1, -3), train_idx)
        test_slice = (slice(1, -3), test_idx)
        tts_slice = (slice(None), test_idx)
        tts_t = t_vec[test_idx]
        tts_x = x_vec
    else:
        train_slice = (train_idx, slice(None))
        test_slice = (test_idx, slice(None))
        tts_slice = test_slice
        tts_t = t_vec
        tts_x = x_vec[test_idx]

    def errors(model, indices):
        return prediction_errors(
            data_info["density"][indices],
            v[indices],
            model["rho"][indices],
            model["v"][indices],
        )

    score_rows = []
    rows = []
    for name, model in results.items():
        _, _, calibration_score = errors(model, train_slice)
        e_rho_test, e_v_test, e_data_test = errors(model, test_slice)
        score_rows.append((name, float(calibration_score), float(e_data_test)))
        e_tts_test = relative_tts_error(
            np.asarray(data_info["density"])[tts_slice],
            np.asarray(model["rho"])[tts_slice],
            np.asarray(tts_t),
            np.asarray(tts_x),
        )
        rows.append(
            (
                name,
                float(e_rho_test),
                float(e_v_test),
                float(e_data_test),
                float(e_tts_test),
            )
        )

    output_path = RESULTS_DIR / "error_table.tex"
    markdown_rows, latex_rows = format_rows(rows, ranked_columns={2})
    caption = (
        "Held-out relative density, velocity, and total-travel-time errors for "
        f"the {road_name} {task} task. Ranks use finite test scores only."
    )
    label = f"tab:{output_path.stem}_{road_name.lower()}_{task}"

    table = (
        r"""\begin{table}[H]
        \caption{"""
        + caption
        + r"""}
        \begin{center}
            \begin{tabular}{c c c c c}
                \toprule
                Model & $E^{\text{ts}}_\rho$ & $E^{\text{ts}}_v$
                & $E^{\text{ts}}_{data}$ (rank) & $E^{\text{ts}}_{TTS}$\\
                \midrule
    """
        + "\n".join(["            " + " & ".join(row) + r"\\" for row in latex_rows])
        + r"""
                \bottomrule
            \end{tabular}
        \end{center}
        \label{"""
        + label
        + r"""}
    \end{table}
"""
    )

    output_path.write_text(table, encoding="utf-8")
    markdown_table = "\n".join(
        [
            f"## Relative errors — {road_name} {task}",
            "",
            caption,
            "",
            "`python src/sr_traffic/fd/results.py "
            f"--road_name {road_name} --task {task}`",
            "",
            "| Model | $E^{\\mathrm{ts}}_\\rho$ | $E^{\\mathrm{ts}}_v$ | "
            "$E^{\\mathrm{ts}}_{data}$ (rank) | $E^{\\mathrm{ts}}_{TTS}$ |",
            "|---|---:|---:|---:|---:|",
            *["| " + " | ".join(row) + " |" for row in markdown_rows],
            "",
        ]
    )
    output_path.with_suffix(".md").write_text(markdown_table, encoding="utf-8")

    output_path = RESULTS_DIR / "score_table.tex"
    markdown_rows, latex_rows = format_rows(score_rows, ranked_columns={0, 1})
    caption = (
        "Unpenalized data error on the calibration and test partitions for "
        f"the {road_name} {task} task. Lower is better."
    )
    markdown = "\n".join(
        [
            f"## Data-error scores — {road_name} {task}",
            "",
            caption,
            "",
            "`python src/sr_traffic/fd/results.py "
            f"--road_name {road_name} --task {task}`",
            "",
            "| Model | Calibration $E_{data}$ | Test $E_{data}$ |",
            "|---|---:|---:|",
            *["| " + " | ".join(row) + " |" for row in markdown_rows],
            "",
        ]
    )
    output_path.with_suffix(".md").write_text(markdown, encoding="utf-8")

    latex = (
        "\\begin{table}[H]\n"
        f"\\caption{{{caption}}}\n"
        "\\begin{center}\n"
        "\\begin{tabular}{c c c}\n"
        "\\toprule\n"
        "Model & $E^{\\mathrm{cal}}_{data}$ & $E^{\\mathrm{ts}}_{data}$\\\\\n"
        "\\midrule\n"
        + "\n".join(" & ".join(row) + r"\\" for row in latex_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{center}\n"
        f"\\label{{tab:{output_path.stem}_{road_name.lower()}_{task}}}\n"
        "\\end{table}\n"
    )
    output_path.write_text(latex, encoding="utf-8")


parser = argparse.ArgumentParser()
parser.add_argument("--road_name", type=str, required=True)
parser.add_argument("--task", type=str, required=True)

args = parser.parse_args()

road_name = args.road_name
task = args.task
test_name = f"{road_name}_{task}"
RESULTS_DIR = RESULTS_ROOT / road_name / task
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

data_info, (_, _, X_training, X_test) = load_dataset(road_name, task)

x_sampled_circ = (data_info["x_sampled"][1:] + data_info["x_sampled"][:-1]) / 2
results = simulate_models(data_info, road_name, task)
rhoP0, data_info["density"], v, f = rescale_rho_v_f(
    data_info["rhoP0"][:-1],
    data_info["density"],
    data_info["vP0"][:-1],
    data_info["fP0"][:-1],
    data_info,
)

if road_name == "US101":
    cb_ticks = [[0, 0.1, 0.2], [2, 36, 70]]
    x_ticks = [0, 1350, 2700]
    y_ticks = [10, 990, 1970]
elif road_name == "I80":
    velocity_ticks = [1, 40, 75] if task == "prediction" else [1, 30, 65]
    cb_ticks = [[0, 0.1, 0.2], velocity_ticks]
    x_ticks = [0, 450, 900]
    y_ticks = [10, 760, 1510]


if task == "prediction":
    train_idx = jnp.arange(X_training[0, 0], X_training[-1, 0] + 1, dtype=jnp.int64)
    test_idx = jnp.arange(X_test[0, 0], X_test[-1, 0] + 1, dtype=jnp.int64)
elif task == "reconstruction":
    num_tr = int(X_training.shape[0] / len(data_info["t_sampled_circ"]))
    num_test = int(X_test.shape[0] / len(data_info["t_sampled_circ"]))
    train_idx = X_training[:num_tr, 0].astype(np.int64) + 1
    # add missing indexes removed for the BC
    shape = data_info["density"].shape[0]
    train_idx = np.concatenate((train_idx, [0, shape - 3, shape - 2, shape - 1]))
    test_idx = X_test[:num_test, 0].astype(np.int64) + 1


x_sampled_circ *= data_info["L_dim"]
data_info["t_sampled_circ"] *= data_info["t_len"]


# plot params
fontsize = 15
plt.rcParams["font.size"] = fontsize
plt.rcParams["font.sans-serif"] = "Dejavu Sans"
plt.rcParams["font.family"] = "sans-serif"

plot_diagrams(results, rhoP0, v, f, "flux", test_name, train_idx, test_idx, task)
plot_diagrams(results, rhoP0, v, f, "velocity", test_name, train_idx, test_idx, task)


rho_v_plot(
    results,
    data_info,
    v,
    x_sampled_circ,
    test_name,
    x_ticks,
    y_ticks,
    cb_ticks,
    road_name,
    task,
)

# predicted-true plots
predicted_true_plots(results, v, f, test_name)


save_tables(
    results,
    train_idx,
    test_idx,
    road_name,
    task,
    data_info["t_sampled_circ"],
    x_sampled_circ,
)
