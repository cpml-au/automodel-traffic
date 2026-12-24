"""Rank verified proposals by size and window errors, then replay the top fits."""

import argparse
from collections import Counter
import csv
import json
import runpy
from pathlib import Path

import numpy as np
import template
from reference import identity_scores
from sr_traffic.fd.complexity import selection_key

ROOT = Path("automodel/adaptive_50_400")
KEYS = tuple(template.BASELINES)
FAMILIES = ("pointwise", "average", "differential")
LIMITS = (50, 100, 200, 400)


def attempts(round_number=5):
    for m in range(1, round_number + 1):
        for agent in range(1, 4):
            for attempt in range(1, 4):
                yield Path(f"meta_{m}/agent_{agent}/attempt_{attempt}")


def model_path(relative, key):
    filename = "del_castillo.py" if key == "del_castillo" else "model.py"
    return ROOT / relative / filename


def load_model(path):
    spec = runpy.run_path(str(path))
    template.EXPRESSION = spec["EXPRESSION"]
    template.SPATIAL = spec["SPATIAL"]
    template.multiplier = spec["multiplier"]
    template.BOUNDS = spec["BOUNDS"]


def records(round_number, output=ROOT):
    for relative in attempts(round_number):
        m, agent, attempt = [int(x.split("_")[-1]) for x in relative.parts]
        for key in KEYS:
            record = json.loads((output / relative / f"{key}.json").read_text())
            assert record["model"] == str(model_path(relative, key))
            assert record["baseline"] == key
            history = record["bound_history"]
            assert [step["limit"] for step in history] == list(LIMITS[: len(history)])
            assert all(step["hit"] for step in history[:-1])
            last = history[-1]
            assert not last["hit"] or last["limit"] == LIMITS[-1]
            assert last["parameters"] == record["parameters"]
            record.pop("log")
            if record.get("eligible", True):
                assert record["feasible"] and np.isfinite(record["validation"])
                windows = record["windows"]
                assert list(windows) == [
                    f"{lo}-{hi}" for lo, hi in template.VALIDATION_WINDOWS
                ]
                assert record["validation"] == np.mean(
                    [w["error"] for w in windows.values()]
                )
                assert record["tree_nodes"] == template.tree_nodes(record["expression"])
            yield dict(round=m, agent=agent, attempt=attempt, **record)


def rank(round_number, output=ROOT):
    rows = list(records(round_number, output))
    baselines = identity_scores()
    ranking = []
    best = {}
    for key in dict.fromkeys(r["baseline"] for r in rows):
        attempts = [r for r in rows if r["baseline"] == key]
        counts = {name: 3 * min(round_number, 4) for name in FAMILIES}
        if round_number == 5:
            counts["combination"] = 9
        assert Counter(r["family"] for r in attempts) == counts
        assert len({r["expression"] for r in attempts}) == len(attempts)
        baseline_windows = {
            label: w["error"] for label, w in baselines[key]["windows"].items()
        }
        candidates = sorted(
            (r for r in attempts if r.get("eligible", True)),
            key=lambda r: selection_key(r, baseline_windows),
        )
        for row in candidates[:2]:
            load_model(row["model"])
            assert template.EXPRESSION == row["expression"]
            _, _, metrics, windows = template.main(
                ["--baseline", key, "--parameters", *map(str, row["parameters"])]
            )
            for label, scores in windows.items():
                for metric, value in scores.items():
                    np.testing.assert_allclose(
                        value, row["windows"][label][metric], rtol=1e-9, atol=1e-10
                    )
            np.testing.assert_allclose(
                metrics,
                [row["rho_error"], row["velocity_error"], row["validation"]],
                rtol=1e-9,
                atol=1e-10,
            )
            row["replay_validation"] = float(metrics[2])
            print(row["model"], row["expression"], flush=True)
        for n, row in enumerate(candidates, 1):
            entry = dict(rank=n, **row)
            for label, scores in entry.pop("windows").items():
                entry[f"validation_{label}"] = scores["error"]
            ranking.append(entry)
        best[key] = dict(candidates[0], baseline_windows=baseline_windows)
    folder = output / f"meta_{round_number}"
    excluded = [r for r in rows if not r.get("eligible", True)]
    if not excluded:
        (folder / "ineligible.csv").unlink(missing_ok=True)
    else:
        with (folder / "ineligible.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=excluded[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(excluded)
    leaders = {}
    for row in ranking:
        leaders.setdefault((row["baseline"], row["family"]), row)
    for name, entries in [("ranking", ranking), ("family_winners", leaders.values())]:
        with (folder / f"{name}.csv").open("w", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=ranking[0].keys(), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(entries)
    (folder / "selection.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=range(1, 6))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    rank(args.round, args.output)
