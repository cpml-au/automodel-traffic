"""Check the archived I80 correction records and expressions."""

import csv
import json
import math
import runpy
from pathlib import Path


def test_archived_search(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    from sr_traffic.fd.baselines import BASELINES
    from sr_traffic.fd.complexity import selection_key

    archive = Path("automodel/adaptive_50_400")
    with (archive / "final/comparison.csv").open() as stream:
        summary = {r["baseline"]: r for r in csv.DictReader(stream)}
    rows = []
    for m in range(1, 6):
        folder = archive / f"meta_{m}"
        rows.extend(
            json.loads(p.read_text()) for p in folder.glob("agent_*/attempt_*/*.json")
        )
        selections = json.loads((folder / "selection.json").read_text())
        with (folder / "ranking.csv").open() as stream:
            ranking = list(csv.DictReader(stream))
        assert selections.keys() == BASELINES.keys()
        for key, selected in selections.items():
            candidates = [
                r for r in rows if r["baseline"] == key and r.get("eligible", True)
            ]
            expected = sorted(
                candidates, key=lambda r: selection_key(r, selected["baseline_windows"])
            )
            assert [r["model"] for r in ranking if r["baseline"] == key] == [
                r["model"] for r in expected
            ]
            assert selected["model"] == expected[0]["model"]
    assert len(rows) == 225
    assert sum(r.get("eligible", True) for r in rows) == 217
    assert sum(len(r["bound_history"]) > 1 for r in rows) == 6
    for row in rows:
        model = runpy.run_path(row["model"])
        assert model["EXPRESSION"] == row["expression"]
        assert model["SPATIAL"] == row["spatial"]
        count = row["parameter_count"]
        assert model["BOUNDS"] == [[-50.0] * count, [50.0] * count]

    for key in BASELINES:
        attempts = [r for r in rows if r["baseline"] == key]
        assert len(attempts) == 45
        winner = selections[key]
        final = json.loads((archive / "final" / f"{key}.json").read_text())
        assert winner["model"] == final["model"] == summary[key]["model"]
        assert float(summary[key]["test"]) == final["test"]
        observed = float(summary[key]["observed_test_tts_seconds"])
        for prefix in ("baseline_", ""):
            predicted = float(summary[key][prefix + "test_tts_seconds"])
            error = float(summary[key][prefix + "test_tts_error"])
            assert math.isclose(error, abs(predicted - observed) / observed)
