"""Files of the lattice-Boltzmann (LB) aortic blood-flow results.

:class:`AortaVisualizeFlowLB` writes the result layout of
:class:`AortaWorkflowSimulateFlow3DLB` (fields at the fluid lattice nodes,
read by :class:`monai_physio.view.VisualizeFlowFieldsLB`), besides the plots and
series of :class:`AortaVisualizeFlow`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from .visualize_flow import AortaVisualizeFlow


class AortaVisualizeFlowLB(AortaVisualizeFlow):
    """Write the 3D results of the lattice-Boltzmann aorta flow workflows."""

    # Frames of the moving-wall workflow only; removed when absent.
    MOVING_WALL_FIELDS = ("fluid_nodes", "wall_displacement_m")

    def save_results_3d(
        self, result: Mapping[str, Any], output_directory: str
    ) -> dict[str, str]:
        """Write the fields for :class:`VisualizeFlowFieldsLB` and the series.

        Files written to *output_directory* (created if absent):

        - ``lattice.npz`` - ``origin_m``, ``spacing_m`` and the grid indices
          ``nodes`` of the fluid nodes, and the lumen surface
          ``surface_points_m``, ``surface_faces`` and ``surface_regions``.
        - ``time.npz`` - the frames' ``frame_times_s`` and
          ``frame_inlet_flow_m3_s``.
        - ``<field>.npy`` - every other array of ``result["frames"]``:
          ``velocity_m_s.npy`` and ``pressure_pa.npy`` at the fluid nodes,
          and for a moving wall ``fluid_nodes.npy`` and
          ``wall_displacement_m.npy`` (removed when the result has none).
        - ``steps.npz``, ``run.json`` and ``summary.json`` of
          :meth:`save_series`.

        Args:
            result: The result of
                :meth:`AortaWorkflowSimulateFlow3DLB.process`.
            output_directory: Directory to write into.

        Returns:
            File kind -> path of the saved file: ``"lattice"``, ``"time"``,
            each field's key, ``"steps"``, ``"run"`` and ``"summary"``.
        """
        os.makedirs(output_directory, exist_ok=True)
        frames = result["frames"]
        fields = [key for key in frames if key not in ("times_s", "inlet_flow_m3_s")]
        paths = {
            "lattice": os.path.join(output_directory, "lattice.npz"),
            "time": os.path.join(output_directory, "time.npz"),
            **{key: os.path.join(output_directory, f"{key}.npy") for key in fields},
        }
        lattice = result["lattice"]
        np.savez_compressed(
            paths["lattice"],
            origin_m=np.asarray(lattice["origin_m"]),
            spacing_m=lattice["spacing_m"],
            nodes=np.asarray(lattice["nodes"]),
            surface_points_m=np.asarray(lattice["surface_points_mm"]) * 1e-3,
            surface_faces=lattice["surface_faces"],
            surface_regions=lattice["surface_regions"],
        )
        np.savez_compressed(
            paths["time"],
            frame_times_s=np.asarray(frames["times_s"]),
            frame_inlet_flow_m3_s=np.asarray(frames["inlet_flow_m3_s"]),
        )
        for key in fields:
            np.save(paths[key], np.asarray(frames[key]))
        # A rigid result must not inherit a moving-wall result's fields.
        for key in self.MOVING_WALL_FIELDS:
            stale = os.path.join(output_directory, f"{key}.npy")
            if key not in fields and os.path.exists(stale):
                os.remove(stale)
        paths.update(self.save_series(result, output_directory))
        return paths
