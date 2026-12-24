"""Piecewise-constant reconstruction of cell values on mesh faces."""

from functools import partial

import jax.numpy as jnp
from dctkit.dec import cochain as C
from dctkit.dec.flat import flat
from jax import vmap


def define_flats(mesh):
    """Pad the missing outer face on each side of the dual mesh."""
    edges = C.CochainD1(mesh, mesh.dual_edges_vectors)

    def left(c):
        return (
            jnp.zeros((mesh.num_nodes, 1), dtype=c.coeffs.dtype).at[:-1].set(c.coeffs)
        )

    def right(c):
        return jnp.zeros((mesh.num_nodes, 1), dtype=c.coeffs.dtype).at[1:].set(c.coeffs)

    return {
        "linear_left": partial(flat, weights=None, edges=edges, interp_func=left),
        "linear_right": partial(flat, weights=None, edges=edges, interp_func=right),
    }


def primal_values(mesh, flats, field):
    """Interpolate a space-by-time field onto primal nodes."""

    def project(values):
        return C.star(flats["linear_left"](C.CochainD0(mesh, values))).coeffs[:, 0]

    return vmap(project)(field.T).T
