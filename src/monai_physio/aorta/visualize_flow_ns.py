"""Files of the Navier-Stokes (NS) aortic blood-flow results.

:class:`AortaVisualizeFlowNS` writes the result layouts of
:class:`AortaWorkflowSimulateFlow1DNS` (centerline fields) and of
:class:`AortaWorkflowSimulateFlow3DNS` and
:class:`AortaWorkflowSimulateFlowFSINS` (P2/P1 fields on the lumen mesh,
read by :class:`monai_physio.view.VisualizeFlowFieldsNS`), besides the plots and
series of :class:`AortaVisualizeFlow`. :meth:`AortaVisualizeFlowNS.save_flow_usd`
writes the 3D fields as one OpenUSD file for ``monai-physio-view``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import pyvista as pv

from ..convert_vtk_to_usd import ConvertVTKToUSD
from ..process_flow_boundaries import ProcessFlowBoundaries
from ..process_volumetric_mesh import ProcessVolumetricMesh
from .visualize_flow import AortaVisualizeFlow
from .workflow_simulate_flow_base import AortaWorkflowSimulateFlowBase


class AortaVisualizeFlowNS(AortaVisualizeFlow):
    """Write the 1D and 3D results of the Navier-Stokes aorta flow workflows."""

    def save_results_1d(
        self, result: Mapping[str, Any], output_directory: str
    ) -> dict[str, str]:
        """Write the centerline, lumen surface, fields and summary.

        Files written to *output_directory* (created if absent):

        - ``centerline.vtp`` - the centerline with last-beat point data
          ``systolic_pressure_mmhg``, ``diastolic_pressure_mmhg``,
          ``mean_pressure_mmhg``, ``peak_velocity_m_s`` and
          ``flow_fraction``.
        - ``lumen_surface.vtp`` - the tagged lumen surface of the geometry.
        - ``fields.npz`` - every array of ``result["sections"]`` and
          ``result["series"]``, the outlet arrays as
          ``outlet_flow_m3_s_<name>`` and ``outlet_pressure_pa_<name>``.
        - ``summary.json`` - ``result["summary"]``.

        Args:
            result: The result of
                :meth:`AortaWorkflowSimulateFlow1DNS.process`.
            output_directory: Directory to write into.

        Returns:
            File kind (``"centerline"``, ``"surface"``, ``"fields"``,
            ``"summary"``) -> path of the saved file.
        """
        os.makedirs(output_directory, exist_ok=True)
        series = result["series"]
        beat_s = 60.0 / float(result["summary"]["heart_rate_bpm"])
        last = AortaWorkflowSimulateFlowBase._last_beat(series["times_s"], beat_s)
        pressure = (
            np.asarray(series["pressure_pa"])[last] / ProcessFlowBoundaries.MMHG_PA
        )
        centerline = result["geometry"]["centerline"].copy()
        centerline.point_data["systolic_pressure_mmhg"] = pressure.max(axis=0)
        centerline.point_data["diastolic_pressure_mmhg"] = pressure.min(axis=0)
        centerline.point_data["mean_pressure_mmhg"] = pressure.mean(axis=0)
        centerline.point_data["peak_velocity_m_s"] = np.abs(
            np.asarray(series["velocity_m_s"])[last]
        ).max(axis=0)
        centerline.point_data["flow_fraction"] = np.asarray(
            result["sections"]["flow_fraction"]
        )

        paths = {
            "centerline": os.path.join(output_directory, "centerline.vtp"),
            "surface": os.path.join(output_directory, "lumen_surface.vtp"),
            "fields": os.path.join(output_directory, "fields.npz"),
            "summary": os.path.join(output_directory, "summary.json"),
        }
        centerline.save(paths["centerline"])
        result["geometry"]["surface"].save(paths["surface"])
        np.savez_compressed(
            paths["fields"], **self._array_items({**result["sections"], **series})
        )
        self._save_json(result["summary"], paths["summary"])
        return paths

    def save_results_3d(
        self, result: Mapping[str, Any], output_directory: str
    ) -> dict[str, str]:
        """Write the fields for :class:`VisualizeFlowFieldsNS` and the series.

        Files written to *output_directory* (created if absent):

        - ``mesh.npz`` - ``points_m``, ``tetrahedra``, ``edges`` (the P2 edge
          node order, :meth:`ProcessVolumetricMesh.tetrahedron_edges`),
          ``boundary_faces`` and ``boundary_regions`` of the lumen mesh.
        - ``time.npz`` - the frames' ``frame_times_s`` and
          ``frame_inlet_flow_m3_s``.
        - ``<field>.npy`` - every other array of ``result["frames"]``:
          ``velocity_m_s.npy`` and ``pressure_pa.npy`` (and the FSI
          workflow's ``displacement_m.npy``).
        - ``steps.npz``, ``run.json`` and ``summary.json`` of
          :meth:`save_series`.

        A ``displacement_m.npy`` already in *output_directory* is removed when the
        result has no displacement, so the viewer does not move a rigid
        result's wall.

        Args:
            result: The result of
                :meth:`AortaWorkflowSimulateFlow3DNS.process` or
                :meth:`AortaWorkflowSimulateFlowFSINS.process`.
            output_directory: Directory to write into.

        Returns:
            File kind -> path of the saved file: ``"mesh"``, ``"time"``,
            each field's key (``"velocity_m_s"``, ``"pressure_pa"``, ...),
            ``"steps"``, ``"run"`` and ``"summary"``.
        """
        os.makedirs(output_directory, exist_ok=True)
        frames = result["frames"]
        fields = [key for key in frames if key not in ("times_s", "inlet_flow_m3_s")]
        paths = {
            "mesh": os.path.join(output_directory, "mesh.npz"),
            "time": os.path.join(output_directory, "time.npz"),
            **{key: os.path.join(output_directory, f"{key}.npy") for key in fields},
        }
        mesh = result["mesh"]
        # int64, as the solver uses: the viewer's edge keys reach the vertex
        # count squared, which overflows int32 above 46340 vertices.
        tetrahedra = np.asarray(mesh["tetrahedra"], dtype=np.int64)
        np.savez_compressed(
            paths["mesh"],
            points_m=np.asarray(mesh["points_mm"]) * 1e-3,
            tetrahedra=tetrahedra,
            edges=ProcessVolumetricMesh.tetrahedron_edges(tetrahedra),
            boundary_faces=mesh["boundary_faces"],
            boundary_regions=mesh["boundary_regions"],
        )
        np.savez_compressed(
            paths["time"],
            frame_times_s=np.asarray(frames["times_s"]),
            frame_inlet_flow_m3_s=np.asarray(frames["inlet_flow_m3_s"]),
        )
        for key in fields:
            np.save(paths[key], np.asarray(frames[key]))
        stale = os.path.join(output_directory, "displacement_m.npy")
        if "displacement_m" not in fields and os.path.isfile(stale):
            os.remove(stale)
        paths.update(self.save_series(result, output_directory))
        return paths

    def save_flow_usd(self, result: Mapping[str, Any], output_usd_file: str) -> str:
        """Write the saved 3D frames as one time-sampled tetrahedral USD mesh.

        The file holds one ``UsdGeom.TetMesh`` (``/World/aorta_flow/Mesh``) of
        the lumen's linear tetrahedra, in the frame of every MONAI Physio USD
        file (metres, Y up; see :func:`monai_physio.vtk_to_usd.lps_to_usd`):

        - points, time-sampled: the mesh points moved by the frame's wall
          displacement when the result has one;
        - ``primvars:vtk_point_velocity_m_s`` - velocity [m/s] at the vertices,
          a vector in the axes of the USD file;
        - ``primvars:vtk_point_pressure_pa`` - pressure [Pa] at the vertices.

        The velocity at the mid-edge P2 nodes is not stored, so the file's
        velocity is the piecewise-linear interpolant of the vertex values.
        Time code *i* is frame *i*; ``timeCodesPerSecond`` is the reciprocal
        of the frame interval, so the file plays in real time and time code 0
        is the first saved frame (``frames["times_s"][0]``).

        Args:
            result: The result of
                :meth:`AortaWorkflowSimulateFlow3DNS.process` or
                :meth:`AortaWorkflowSimulateFlowFSINS.process`.
            output_usd_file: Path of the USD file to write.

        Returns:
            *output_usd_file*.
        """
        mesh, frames = result["mesh"], result["frames"]
        points_mm = np.asarray(mesh["points_mm"], dtype=np.float64)
        tetrahedra = np.asarray(mesh["tetrahedra"], dtype=np.int64)
        times_s = np.asarray(frames["times_s"], dtype=np.float64)
        cells = np.c_[np.full(len(tetrahedra), 4), tetrahedra].ravel()
        cell_types = np.full(len(tetrahedra), pv.CellType.TETRA, dtype=np.uint8)
        grids = []
        for index in range(len(times_s)):
            points = points_mm
            if "displacement_m" in frames:
                points = points_mm + 1e3 * np.asarray(frames["displacement_m"][index])
            grid = pv.UnstructuredGrid(cells, cell_types, points)
            # The vertices are the first P2 nodes. Vectors take the axis swap
            # that the converter applies to the points (LPS to Y up).
            velocity = np.asarray(frames["velocity_m_s"][index][: len(points_mm)])
            grid.point_data["velocity_m_s"] = np.c_[
                velocity[:, 0], velocity[:, 2], -velocity[:, 1]
            ].astype(np.float32)
            grid.point_data["pressure_pa"] = np.asarray(
                frames["pressure_pa"][index], dtype=np.float32
            )
            grids.append(grid)
        interval_s = float(times_s[1] - times_s[0]) if len(times_s) > 1 else 1.0
        ConvertVTKToUSD(
            "aorta_flow",
            grids,
            frames_per_second=1.0 / interval_s,
            time_codes=((times_s - times_s[0]) / interval_s).tolist(),
            output_tet_mesh=True,
            log_level=self.log_level,
        ).convert(output_usd_file)
        return output_usd_file
