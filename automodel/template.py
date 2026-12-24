"""Validate one I80 correction, or refit and test the selected structure."""

import argparse

import jax.numpy as jnp
import numpy as np
from dctkit import config
from dctkit.dec import cochain as C

from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.calibration import fit_correction
from sr_traffic.fd.complexity import tree_nodes
from sr_traffic.fd.evaluation import (
    VALIDATION_WINDOWS,
    evaluate_correction,
    validation_summary,
)

BOUNDS = [[-50.0], [50.0]]  # Initial bounds, one entry per coefficient in each list.
EXPRESSION = "exp(slope * rho)"  # Count nodes in the multiplier alone.
SPATIAL = False  # Set True when the multiplier couples neighboring densities.


class FitMismatch(AssertionError):
    """The full simulation did not reproduce the optimized training loss."""

    def __init__(self, fit, score):
        super().__init__(f"Optimizer loss {fit.fun} differs from replay {score}")
        self.fit = fit
        self.score = float(score)


class NonfiniteScore(ValueError):
    """The fitted parameters produced nonfinite errors when scored."""

    def __init__(self, split, fit_score):
        super().__init__(f"Nonfinite {split} errors")
        self.fit_score = fit_score


def multiplier(rho, parameters):
    """Return a dimensionless primal 0-cochain. A zero slope gives g = 1."""
    (slope,) = parameters
    return C.CochainP0(rho.complex, jnp.exp(slope * rho.coeffs))


def fit_adaptive(baseline, *, final):
    """Restart screening and refinement if any coefficient reaches an endpoint."""
    for scale in (1, 2, 4, 8):
        bounds = np.asarray(BOUNDS, dtype=float) * scale
        print(f"Correction bounds = {bounds.tolist()}")
        fit = fit_correction(
            baseline, multiplier, bounds.tolist(), spatial=SPATIAL, final=final
        )
        print(f"Coefficients = {fit.x.tolist()}, E_data = {fit.fun:.9f}")
        if not np.any(fit.x == bounds):
            break
    return fit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=BASELINES, default="greenshields")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--parameters",
        type=float,
        nargs="+",
        help="Score fixed coefficients on validation without fitting.",
    )
    mode.add_argument(
        "--final",
        action="store_true",
        help="Refit the selected correction on train + validation, then score test.",
    )
    args = parser.parse_args(argv)
    config()
    parameters = args.parameters
    fit_score = None
    if parameters is None:
        fit = fit_adaptive(args.baseline, final=args.final)
        parameters = fit.x.tolist()
        fit_split = "calibration" if args.final else "train"
        _, _, fit_score = evaluate_correction(
            args.baseline, multiplier, parameters, fit_split, spatial=SPATIAL
        )
        if not np.isclose(fit_score, fit.fun, rtol=1e-8, atol=1e-10):
            raise FitMismatch(fit, fit_score)
        print(f"Fitted coefficients = {parameters}")
        print(f"{fit_split} E_data = {fit_score:.9f}")

    split = "test" if args.final else "validation"
    errors = evaluate_correction(
        args.baseline, multiplier, parameters, split, spatial=SPATIAL
    )
    if not np.all(np.isfinite(errors)):
        raise NonfiniteScore(split, fit_score)
    windows = {}
    if args.final:
        rho, velocity, score = errors
    else:
        for (start, end), (er, ev, loss) in zip(
            VALIDATION_WINDOWS, errors, strict=True
        ):
            windows[f"{start}-{end}"] = dict(
                rho_error=er, velocity_error=ev, error=loss
            )
            print(f"Validation {start}-{end} E_data = {loss:.9f}")
        rho, velocity, score = validation_summary(errors)
        print(f"Nodes = {tree_nodes(EXPRESSION)}")
    print(f"{args.baseline} ({split})")
    print(f"E_rho = {rho:.6f}  E_v = {velocity:.6f}  E_data = {score:.9f}")
    return parameters, fit_score, (rho, velocity, score), windows


if __name__ == "__main__":
    main()
