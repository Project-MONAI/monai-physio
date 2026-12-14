"""Views and movies of saved lattice-Boltzmann (LB) flow fields.

A results folder written by a :class:`WarpFlowLB` run holds ``lattice.npz``
(``origin_m``, ``spacing_m`` and the grid indices ``nodes`` of the fluid
nodes) besides the files every :class:`VisualizeFlowFieldsBase` reads;
``velocity_m_s.npy`` and ``pressure_pa.npy`` hold the fields at the fluid
nodes. Fields are shown on the voxels whose eight corners are fluid nodes.
A moving wall's run also saves ``fluid_nodes.npy`` (frames x nodes), whether
each lattice node is fluid in each frame; the pressure is NaN where it is
not, and only voxels fluid in every frame are shown.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from ..process_flow_boundaries import ProcessFlowBoundaries
from .visualize_flow_fields_base import VisualizeFlowFieldsBase


class VisualizeFlowFieldsLB(VisualizeFlowFieldsBase):
    """Render saved lattice velocity and pressure frames on fluid voxels."""

    #: Corner offsets of a VTK voxel.
    VOXEL_CORNERS = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ]
    )

    def _load_grid(self, results: Path) -> pv.UnstructuredGrid:
        """Return the fluid voxels of ``lattice.npz``, the nodes as points."""
        lattice = np.load(results / "lattice.npz")
        nodes = np.asarray(lattice["nodes"], dtype=np.int64)
        index = np.full(nodes.max(axis=0) + 2, -1, dtype=np.int64)
        index[tuple(nodes.T)] = np.arange(len(nodes))
        moving = results / "fluid_nodes.npy"
        if moving.is_file():
            always = np.load(moving, mmap_mode="r").all(axis=0)
            index[tuple(nodes[~always].T)] = -1
        corners = nodes[:, None, :] + self.VOXEL_CORNERS
        voxels = index[corners[..., 0], corners[..., 1], corners[..., 2]]
        voxels = voxels[(voxels >= 0).all(axis=1)]
        return pv.UnstructuredGrid(
            np.c_[np.full(len(voxels), 8), voxels].ravel(),
            np.full(len(voxels), pv.CellType.VOXEL, dtype=np.uint8),
            lattice["origin_m"] + lattice["spacing_m"] * nodes,
        )

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """Fixed color limits of a field over the given frames, NaN skipped."""
        if field != "pressure":
            return super().field_limits(field, frames)
        pressure = np.asarray(self.pressure[frames]) / ProcessFlowBoundaries.MMHG_PA
        return float(np.nanmin(pressure)), float(np.nanmax(pressure))
