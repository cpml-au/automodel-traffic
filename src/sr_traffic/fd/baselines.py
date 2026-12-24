"""Calibrated I80 prediction baselines."""

from dataclasses import dataclass
from typing import Callable

from sr_traffic.fd import diagrams


@dataclass(frozen=True)
class Baseline:
    """A classical flux and its coefficients for the I80 prediction task."""

    name: str
    flux: Callable
    coefficients: tuple[float, ...]


BASELINES = {
    "greenshields": Baseline(
        "Greenshields",
        diagrams.Greenshields_flux,
        (0.6273446508865418, 0.5437462562260419),
    ),
    "idm": Baseline(
        "IDM",
        diagrams.IDM_flux,
        (
            0.054537445645510475,
            1.0,
            0.014701913787230545,
            0.91118625772986,
        ),
    ),
    "weidmann": Baseline(
        "Weidmann",
        diagrams.Weidmann_flux,
        (0.4527939025386116, 0.5482125263262116, 0.6531561361434107),
    ),
    "triangular": Baseline(
        "Triangular",
        diagrams.triangular_flux,
        (0.3572316494593755, 1.6223801668259077, 6.185665171957011),
    ),
    "del_castillo": Baseline(
        "Del Castillo",
        diagrams.del_castillo_flux,
        (
            0.35307630540464213,
            0.6541152860619525,
            0.6386554386496447,
            1.8996031390236774,
        ),
    ),
}
