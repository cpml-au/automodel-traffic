"""Check the correction selection and final refit protocol."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import dctkit
import numpy as np
import pytest

from sr_traffic.fd import calibration, evaluation
from sr_traffic.fd.baselines import BASELINES

TEMPLATE = Path(__file__).resolve().parents[1] / "automodel" / "template.py"


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], ["fit train", "score train", "score validation"]),
        (["--final"], ["fit calibration", "score calibration", "score test"]),
        (["--parameters", "0.25"], ["score validation"]),
    ],
)
def test_correction_stages(monkeypatch, capsys, args, expected):
    calls = []
    baseline = BASELINES["greenshields"]

    def objectives(data, observations, flux, task, **kwargs):
        assert flux is baseline.flux
        assert kwargs["coefficients"] == baseline.coefficients
        calls.append(f"fit {observations}")
        return None, None

    def score(key, multiplier, parameters, split, *, spatial):
        assert not spatial
        assert parameters == [0.25]
        calls.append(f"score {split}")
        if split == "validation":
            return np.array([[0.1, 0.1, 1.0]] * 3 + [[0.3, 0.3, 9.0]])
        return 0.1, 0.2, 2.5

    monkeypatch.setattr(sys, "argv", [str(TEMPLATE), *args])
    monkeypatch.setattr(dctkit, "config", lambda: None)
    partitions = ("train", "validation", "calibration", "test")
    monkeypatch.setattr(
        calibration, "load_dataset", lambda *args: ({"S": None}, partitions)
    )
    monkeypatch.setattr(
        calibration, "make_feasibility_check", lambda *args: lambda x: True
    )
    monkeypatch.setattr(calibration, "make_objectives", objectives)
    fit = SimpleNamespace(x=np.array([0.25]), fun=2.5)
    monkeypatch.setattr(calibration, "calibrate", lambda *args, **kwargs: fit)
    monkeypatch.setattr(evaluation, "evaluate_correction", score)

    runpy.run_path(str(TEMPLATE), run_name="__main__")
    assert calls == expected
    output = capsys.readouterr().out
    if "--final" in args:
        assert "Validation" not in output
    else:
        assert output.count("Validation ") == 4
        assert output.rstrip().endswith("E_data = 3.000000000")


def test_final_requires_refitting(monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(TEMPLATE), "--final", "--parameters", "0"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(TEMPLATE), run_name="__main__")
    assert exc.value.code == 2


def test_adaptive_fit_expands_all_coefficients_and_restarts_for_final(monkeypatch):
    monkeypatch.syspath_prepend(str(TEMPLATE.parent))
    import template

    calls = []

    def fit(key, multiplier, bounds, *, spatial, final):
        limit = bounds[1][0]
        assert bounds == [[-limit, -limit], [limit, limit]]
        assert key == "del_castillo" and spatial
        calls.append((limit, final))
        x = [0.25, -limit] if not final else [min(limit, 55.0), 0.1]
        return SimpleNamespace(x=np.array(x), fun=1.0)

    def evaluate(key, multiplier, parameters, split, *, spatial):
        row = (0.1, 0.1, 1.0)
        return np.array([row] * 4) if split == "validation" else row

    monkeypatch.setattr(template, "BOUNDS", [[-50.0] * 2, [50.0] * 2])
    monkeypatch.setattr(template, "SPATIAL", True)
    monkeypatch.setattr(template, "fit_correction", fit)
    monkeypatch.setattr(template, "config", lambda: None)
    monkeypatch.setattr(template, "evaluate_correction", evaluate)
    args = ["--baseline", "del_castillo"]
    assert template.main(args)[0] == [0.25, -400.0]
    assert template.main([*args, "--final"])[0] == [55.0, 0.1]
    assert calls == [
        (50, False),
        (100, False),
        (200, False),
        (400, False),
        (50, True),
        (100, True),
    ]


@pytest.mark.parametrize("mismatch", [True, False])
def test_reject_unverified_fit(monkeypatch, mismatch):
    monkeypatch.syspath_prepend(str(TEMPLATE.parent))
    import template

    def score(key, multiplier, parameters, split, *, spatial):
        if split == "train":
            return 0.1, 0.1, 2.0 if mismatch else 1.0
        return np.full((4, 3), np.nan)

    monkeypatch.setattr(template, "config", lambda: None)
    monkeypatch.setattr(template, "evaluate_correction", score)
    monkeypatch.setattr(
        template,
        "fit_correction",
        lambda *a, **kw: SimpleNamespace(x=np.array([0.25]), fun=1.0),
    )
    with pytest.raises(template.FitMismatch if mismatch else template.NonfiniteScore):
        template.main([])
