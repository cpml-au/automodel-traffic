"""Constrained correction calibration and validation ranking."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dctkit.dec import cochain as C

from sr_traffic.data.data import load_dataset
from sr_traffic.fd import calibration, diagrams
from sr_traffic.fd.baselines import BASELINES
from sr_traffic.fd.complexity import selection_key, tree_nodes
from sr_traffic.fd.feasibility import make_feasibility_check, physical_density_limit


@pytest.mark.parametrize("key", BASELINES)
@pytest.mark.parametrize("spatial", [False, True])
@jax.enable_x64()
def test_physical_curve(key, spatial):
    data, _ = load_dataset("I80", "prediction")
    mesh = data["S"]
    baseline = BASELINES[key]
    upper = physical_density_limit(baseline)
    jam_flux = baseline.flux(
        C.CochainP0(mesh, jnp.array([upper])), *baseline.coefficients
    )
    assert abs(float(jam_flux.coeffs[0, 0])) < 1e-10

    def multiplier(rho, params):
        scale, slope = params
        assert len(rho.coeffs) == (mesh.num_nodes if spatial else 79)
        return C.CochainP0(rho.complex, scale + slope * rho.coeffs)

    check = make_feasibility_check(mesh, baseline, multiplier, spatial)
    assert check([1.0, 0.0])
    assert not check([0.0, 0.0])
    assert not check([np.inf, 0.0])
    assert not check([1.0, 10.0])


@jax.enable_x64()
def test_spatial_check_uses_uniform_fields_and_tests_boundary_positivity():
    data, _ = load_dataset("I80", "prediction")

    def multiplier(rho, params):
        edge = jnp.diff(rho.coeffs[:, 0])
        value = jnp.where(jnp.all(edge == 0), 1.0, -1.0)
        factors = jnp.full_like(rho.coeffs, value).at[0].set(params[0])
        return C.CochainP0(rho.complex, factors)

    check = make_feasibility_check(data["S"], BASELINES["idm"], multiplier, True)
    assert check([1.0])
    assert not check([-1.0])


@pytest.mark.parametrize("flux", [diagrams.Weidmann_flux, diagrams.IDM_flux])
def test_infeasible_candidates_never_reach_simulation(flux):
    def forward(x):
        assert x[0] <= 0.5
        return float((x[0] - 0.7) ** 2)

    def adjoint(x):
        return forward(x), 2 * (x - 0.7)

    result = calibration.calibrate(
        forward, adjoint, [[0.0], [1.0]], flux=flux, feasible=lambda x: x[0] <= 0.5
    )
    assert result.x[0] == pytest.approx(0.5)


def test_complexity_counts_repeated_terminals():
    assert tree_nodes("exp(a*rho)") == 4
    assert tree_nodes("exp(a*(ahead(rho) - rho))") == 7
    assert tree_nodes("exp(a * (mean_ahead(rho,3) - rho))") == 8


def test_compact_corrections_must_improve_every_window():
    baseline = dict(enumerate([3, 5, 6, 8]))

    def key(nodes, errors):
        windows = {i: {"error": e} for i, e in enumerate(errors)}
        record = dict(validation=np.mean(errors), tree_nodes=nodes, windows=windows)
        return selection_key(record, baseline)

    compact = key(10, [2, 4, 5, 7])
    assert compact < key(11, [1, 1, 1, 1])
    assert compact < key(7, [1, 1, 1, 8])
    assert compact < key(7, [1, 1, 1, 9])
    assert key(9, [2, 4, 5, 7]) < key(10, [1, 1, 1, 1])
    assert key(10, [1, 4, 5, 7]) < compact
    assert key(20, [1, 1, 1, 1]) < key(7, [1, 1, 1, 8])
    assert key(11, [1, 1, 1, 1]) < key(20, [1, 1, 1, 1])
