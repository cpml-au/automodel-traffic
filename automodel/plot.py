"""Show train and validation errors for each cumulative validation winner."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from reference import identity_scores
from review import ROOT

NAMES = {
    "greenshields": "Greenshields",
    "idm": "IDM",
    "weidmann": "Weidmann",
    "triangular": "Triangular",
    "del_castillo": "Del Castillo",
}


def panels(records):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.81, bottom=0.1, hspace=0.33)
    fig.delaxes(axes[-1, -1])
    return fig, axes.flatten()[: len(records)]


def save_svg(fig, path):
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )


def main(root=ROOT):
    rounds = [identity_scores()]
    for m in range(1, 6):
        rounds.append(json.loads((root / f"meta_{m}/selection.json").read_text()))

    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "i80"})
    fig, axes = panels(rounds[0])
    fig.text(0.055, 0.928, "I80 prediction", fontsize=18, weight="bold")
    fig.text(
        0.055,
        0.877,
        "Each round shows the training and mean validation errors of the selected correction.",
    )
    fig.supylabel("Data error  (lower is better)", fontsize=11, x=0.02, y=0.45)

    for ax, key in zip(axes.flat, rounds[0], strict=True):
        ax.set_title(NAMES[key], loc="left", fontsize=12, weight="bold")
        ax.tick_params(labelbottom=True)
        ax.set_xticks(range(6), ["Baseline", "R1", "R2", "R3", "R4", "R5"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#e2e7ec")
        ax.yaxis.set_major_locator(MaxNLocator(6))
        for split, color, marker in [
            ("train", "#c65f18", "s"),
            ("validation", "#006e86", "o"),
        ]:
            scores = [row[key][split] for row in rounds]
            ax.plot(scores, marker=marker, lw=2, color=color, label=split.title())
            ax.text(5.2, scores[-1], f"{scores[-1]:.3f}", va="center", color=color)
        ax.set_xlim(-0.15, 6.05)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 0.35),
        frameon=False,
        ncol=2,
    )
    save_svg(fig, root / "progress.svg")
    plot_windows(rounds[0], rounds[-1], root)


def plot_windows(baselines, winners, root):
    """Compare the locked fit and its uncorrected baseline over time."""
    fig, axes = panels(baselines)
    fig.text(0.055, 0.928, "I80 validation", fontsize=18, weight="bold")
    fig.text(
        0.055,
        0.877,
        "Each pair compares the baseline and selected correction on the same interval.",
    )
    fig.supylabel("Data error  (lower is better)", fontsize=11, x=0.02, y=0.45)
    for ax, key in zip(axes.flat, baselines, strict=True):
        ax.set_title(NAMES[key], loc="left", fontsize=12, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7ec")
        for records, label, offset, color in [
            (baselines, "Baseline", -0.19, "#a9b5c5"),
            (winners, "Selected", 0.19, "#006e86"),
        ]:
            windows = records[key]["windows"]
            values = [w["error"] for w in windows.values()]
            ax.bar(
                [i + offset for i in range(4)], values, 0.36, color=color, label=label
            )
        ax.tick_params(labelbottom=True)
        ax.set_xticks(range(4), list(windows))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.97, 0.35),
    )
    save_svg(fig, root / "windows.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
