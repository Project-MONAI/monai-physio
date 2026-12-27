"""The OpenUSD file of a lattice-Boltzmann (LB) aortic blood-flow result.

:class:`AortaVisualizeFlowLB` gives :class:`AortaVisualizeFlow` the domain of
:class:`AortaWorkflowSimulateFlow3DLB` and :class:`AortaWorkflowSimulateFlowFSILB`,
the voxels between the fluid lattice nodes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .visualize_flow import AortaVisualizeFlow, FlowLumen


class AortaVisualizeFlowLB(AortaVisualizeFlow):
    """Write the 3D results of the lattice-Boltzmann aorta flow workflows."""

    SOLVER = "lattice_boltzmann"
    #: The six tetrahedra around the diagonal of a voxel, as corners
    #: ``i + 2 j + 4 k`` for the corner at grid offset (i, j, k). Neighboring
    #: voxels split the face they share along the same diagonal.
    VOXEL_TETRAHEDRA = np.array(
        [
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ]
    )

    def _flow_tetrahedra(
        self, result: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the fluid voxels, each split into six tetrahedra.

        A voxel is fluid when its eight corners are fluid nodes in every frame.
        Nodes of no fluid voxel are left out. The fields keep their values at
        the nodes; between them they are linear in each tetrahedron.
        """
        lattice, frames = result["lattice"], result["frames"]
        nodes = np.asarray(lattice["nodes"], dtype=np.int64)
        index = np.full(nodes.max(axis=0) + 2, -1, dtype=np.int64)
        index[tuple(nodes.T)] = np.arange(len(nodes))
        if "fluid_nodes" in frames:
            always = np.asarray(frames["fluid_nodes"]).all(axis=0)
            index[tuple(nodes[~always].T)] = -1
        offsets = np.arange(8)[:, None] >> np.arange(3) & 1
        corners = nodes[:, None, :] + offsets
        voxels = index[corners[..., 0], corners[..., 1], corners[..., 2]]
        voxels = voxels[(voxels >= 0).all(axis=1)]
        used, tetrahedra = np.unique(
            voxels[:, self.VOXEL_TETRAHEDRA], return_inverse=True
        )
        points_m = np.asarray(lattice["origin_m"]) + lattice["spacing_m"] * nodes[used]
        return points_m * 1e3, tetrahedra.reshape(-1, 4), used

    def _flow_lumen(self, result: Mapping[str, Any]) -> FlowLumen:
        """Return the lumen surface that the lattice was made from.

        The boundary of the voxels is a staircase. Each point of the surface
        has the pressure of the node of the tetrahedra nearest to it in the
        undeformed lumen.
        """
        lattice, frames = result["lattice"], result["frames"]
        points_mm, _, nodes = self._flow_tetrahedra(result)
        surface_mm = np.asarray(lattice["surface_points_mm"], dtype=np.float64)
        return FlowLumen(
            surface_mm,
            lattice["surface_faces"],
            lattice["surface_regions"],
            nodes[self._nearest_rows(points_mm, surface_mm)],
            frames.get("wall_displacement_m"),
        )
