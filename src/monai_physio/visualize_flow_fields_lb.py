"""Views and movies of saved lattice-Boltzmann (LB) flow fields.

A results folder written by a :class:`WarpFlowLB` run holds ``lattice.npz``
(``origin_m``, ``spacing_m`` and the grid indices ``nodes`` of the fluid
nodes) besides the files every :class:`VisualizeFlowFieldsBase` reads;
``velocity_m_s.npy`` and ``pressure_pa.npy`` hold the fields at the fluid
nodes. Fields are shown on the voxels whose eight corners are fluid nodes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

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
        corners = nodes[:, None, :] + self.VOXEL_CORNERS
        voxels = index[corners[..., 0], corners[..., 1], corners[..., 2]]
        voxels = voxels[(voxels >= 0).all(axis=1)]
        return pv.UnstructuredGrid(
            np.c_[np.full(len(voxels), 8), voxels].ravel(),
            np.full(len(voxels), pv.CellType.VOXEL, dtype=np.uint8),
            lattice["origin_m"] + lattice["spacing_m"] * nodes,
        )
