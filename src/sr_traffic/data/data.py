"""Traffic observations, mesh preparation and calibration splits."""

import math
from pathlib import Path

import numpy as np
from dctkit.mesh import util
from sklearn.model_selection import train_test_split

from sr_traffic.utils.flat import define_flats, primal_values


def preprocess_data(road_name: str):
    road_path = Path(__file__).parent / road_name
    if road_name == "US101":
        prefix = "NGSIM_US101"
        L_dim = 2080 - 40
        t_len_dim = 45 * 60
    elif road_name == "I80":
        prefix = "NGSIM_I80_4pm"
        L_dim = 1600 - 20
        t_len_dim = 15 * 60
    else:
        raise ValueError(f"Unsupported road: {road_name}")

    v_int_dim = np.loadtxt(road_path / f"{prefix}_Velocity_Data.txt")[1:-1]
    density_int_dim = np.loadtxt(road_path / f"{prefix}_Density_Data.txt")[1:-1]
    flow_int_dim = v_int_dim * density_int_dim

    # dimensionless variables
    x_max = 1.0
    V = 100.0
    t_len = L_dim / V
    t_max = t_len_dim / t_len
    delta_x = 20.0 / L_dim
    delta_t = 5.0 / t_len
    x_sampled = np.linspace(0, x_max, math.ceil(x_max / delta_x) + 1)
    t_sampled = np.linspace(0, t_max, math.ceil(t_max / delta_t) + 1)

    density_max = np.max(density_int_dim)
    density_int = density_int_dim / density_max
    v_int = v_int_dim / V
    flow_int = flow_int_dim / (density_max * V)

    # generate_mesh and define simplicial complex
    mesh, _ = util.generate_line_mesh(len(x_sampled), L=1.0, x_min=0.0)
    S = util.build_complex_from_mesh(mesh, space_dim=1)
    S.get_hodge_star()
    S.get_dual_edge_vectors()

    t_sampled_circ = (t_sampled[:-1] + t_sampled[1:]) / 2

    delta_t_refined = 0.025 * delta_t
    num_t_points = (
        round(((t_sampled_circ[-1] - t_sampled_circ[0])) / delta_t_refined) + 1
    )
    step = round(delta_t / delta_t_refined)

    flats = define_flats(S)
    t_circ_refined = np.linspace(t_sampled_circ[0], t_sampled_circ[-1], num_t_points)
    # The solver prescribes the first and last three cells at each refined step.
    boundary = np.stack(
        [
            np.interp(t_circ_refined, t_sampled_circ, density_int[i])
            for i in (0, -3, -2, -1)
        ]
    )
    return {
        "flats": flats,
        "density": density_int,
        "v": v_int,
        "flow": flow_int,
        "rhoP0": primal_values(S, flats, density_int),
        "vP0": primal_values(S, flats, v_int),
        "fP0": primal_values(S, flats, flow_int),
        "x_sampled": x_sampled,
        "t_sampled_circ": t_sampled_circ,
        "S": S,
        "delta_t_refined": delta_t_refined,
        "num_t_points": num_t_points,
        "step": step,
        "rho_0": density_int[:, 0],
        "rho_bnd": boundary,
        "density_max": density_max,
        "t_len": t_len,
        "L_dim": L_dim,
        "V": V,
    }


def load_dataset(road_name: str, task: str):
    """Prepare a road and its training, validation, calibration and test rows."""
    data = preprocess_data(road_name)
    fields = (data["density"][1:-3], data["vP0"][1:-4], data["fP0"][1:-4])
    cells, times = fields[0].shape

    if task == "prediction":
        calibration, test = train_test_split(
            np.arange(times), test_size=0.4, shuffle=False
        )
        train, validation = train_test_split(calibration, test_size=0.4, shuffle=False)

        def rows(indices):
            return np.column_stack(
                (
                    np.repeat(indices, cells),
                    *(field[:, indices].ravel("F") for field in fields),
                )
            )

        splits = tuple(rows(idx) for idx in (train, validation, calibration, test))
    elif task == "reconstruction":
        calibration, test = train_test_split(
            np.arange(cells), test_size=0.8, random_state=42
        )

        def spatial_rows(indices):
            indices = np.sort(indices)
            return np.column_stack(
                (
                    np.tile(indices, times),
                    *(field[indices, :].ravel("F") for field in fields),
                )
            )

        splits = (
            np.empty((0, 4)),
            np.empty((0, 4)),
            spatial_rows(calibration),
            spatial_rows(test),
        )
    else:
        raise ValueError(f"Unsupported task: {task}")
    return data, splits
