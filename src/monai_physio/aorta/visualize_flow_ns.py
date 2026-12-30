"""The OpenUSD file of a Navier-Stokes (NS) aortic blood-flow result.

:class:`AortaVisualizeFlowNS` gives :class:`AortaVisualizeFlow` the domain of
:class:`AortaWorkflowSimulateFlow3DNS` and :class:`AortaWorkflowSimulateFlowFSINS`,
the lumen mesh. :meth:`AortaVisualizeFlowNS.save_flow_usd_1d` writes the
centerline fields of :class:`AortaWorkflowSimulateFlow1DNS`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pyvista as pv
from pxr import UsdGeom, Vt

from ..convert_vtk_to_usd import (
    DataType,
    GenericArray,
    create_primvar,
    lps_points_to_usd,
)
from ..usd_schema import describe_fields, write_attributes
from .visualize_flow import AortaVisualizeFlow, FlowLumen
from .workflow_simulate_flow_base import AortaWorkflowSimulateFlowBase


class AortaVisualizeFlowNS(AortaVisualizeFlow):
    """Write the 1D and 3D results of the Navier-Stokes aorta flow workflows."""

    SOLVER = "navier_stokes"

    def save_flow_usd_1d(
        self,
        result: Mapping[str, Any],
        output_usd_file: str,
        frame_interval_s: float = 0.03,
        case_usd_file: Optional[str] = None,
    ) -> str:
        """Write the last beat of a 1D result as one time-sampled OpenUSD file.

        The file is in the frame of every MONAI Physio USD file (metres, Y up)
        and holds the prepared aorta as ``/World/aorta`` and, under
        ``/World/aorta_flow``:

        - ``Centerline`` - a linear ``UsdGeom.BasisCurves`` through the
          sections. Its widths are the diameters of circles with the areas of
          the sections, so that it is drawn as the tube the 1D model solves.
          Its ``vertex`` primvars are ``physio:mean_velocity_m_s``, the
          section-mean velocity along the centerline [m/s], which colors it
          first, ``physio:pressure_pa`` and ``physio:flow_m3_s``.
        - ``Mesh`` - the lumen surface, translucent. Each point has the
          velocity and pressure of the nearest section.

        Time code *i* is the *i*-th written sample, and the file plays in real
        time. As in :meth:`save_flow_usd`, ``Conditions`` holds the inflow and
        the outlets, and attributes describe the fields, the blood, the cardiac
        cycle, the simulation and the first view.

        Args:
            result: The result of
                :meth:`AortaWorkflowSimulateFlow1DNS.process`.
            output_usd_file: Path of the USD file to write.
            frame_interval_s: Time between the written samples, rounded to a
                whole number of simulated steps.
            case_usd_file: File that holds the aorta; see :meth:`save_flow_usd`.

        Returns:
            *output_usd_file*.
        """
        series = result["series"]
        times_s = np.asarray(series["times_s"])
        beat_s = 60.0 / float(result["summary"]["heart_rate_bpm"])
        stride = max(1, round(frame_interval_s / float(times_s[1] - times_s[0])))
        last = AortaWorkflowSimulateFlowBase._last_beat(times_s, beat_s)
        rows = np.flatnonzero(last)[::stride]
        fields = {
            name: np.asarray(series[key], dtype=np.float32)[rows]
            for name, key in (
                ("mean_velocity_m_s", "velocity_m_s"),
                ("pressure_pa", "pressure_pa"),
                ("flow_m3_s", "flow_m3_s"),
            )
        }
        centerline = result["geometry"]["centerline"]
        points_mm = np.asarray(centerline.points, dtype=np.float64)
        surface = result["geometry"]["surface"]
        nearest = self._nearest_rows(points_mm, np.asarray(surface.points))
        surfaces = []
        for index in range(len(rows)):
            lumen = pv.PolyData(np.asarray(surface.points), surface.faces)
            for name in ("mean_velocity_m_s", "pressure_pa"):
                lumen.point_data[name] = fields[name][index][nearest]
            surfaces.append(lumen)
        stage = self._convert_frames(surfaces, times_s[rows], output_usd_file)
        self._set_lumen_look(
            UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/{self.USD_NAME}/Mesh")), 0.2
        )

        curves = UsdGeom.BasisCurves.Define(stage, f"/World/{self.USD_NAME}/Centerline")
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateCurveVertexCountsAttr([len(points_mm)])
        points = lps_points_to_usd(points_mm)
        curves.CreatePointsAttr(points)
        diameter_m = 2.0 * np.sqrt(np.asarray(result["sections"]["area_m2"]) / np.pi)
        widths = Vt.FloatArray.FromNumpy(diameter_m.astype(np.float32))
        curves.CreateWidthsAttr(widths)
        curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        curves.CreateExtentAttr(UsdGeom.Curves.ComputeExtent(points, widths))
        for name, values in fields.items():
            for index, row in enumerate(values):
                create_primvar(
                    curves,
                    GenericArray(name, row, 1, DataType.FLOAT),
                    float(index),
                )
        describe_fields(curves.GetPrim(), *fields)
        describe_fields(
            stage.GetPrimAtPath(f"/World/{self.USD_NAME}/Mesh"),
            "mean_velocity_m_s",
            "pressure_pa",
        )
        write_attributes(
            curves.GetPrim(),
            "PhysioSurfaceDisplayAPI",
            {"color_by": "mean_velocity_m_s"},
        )
        self._write_run(
            stage,
            result,
            float(times_s[rows[0]]),
            np.asarray(series["inlet_flow_m3_s"])[rows],
            case_usd_file,
        )
        stage.Save()
        return output_usd_file

    def _flow_tetrahedra(
        self, result: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the linear tetrahedra of the lumen mesh and their vertices.

        The velocity at the mid-edge P2 nodes is left out, so the velocity of
        the USD file is the piecewise-linear interpolant of the vertex values.
        """
        points_mm = np.asarray(result["mesh"]["points_mm"], dtype=np.float64)
        tetrahedra = np.asarray(result["mesh"]["tetrahedra"], dtype=np.int64)
        # The vertices are the first P2 nodes.
        return points_mm, tetrahedra, np.arange(len(points_mm))

    def _flow_lumen(
        self, result: Mapping[str, Any], points_mm: np.ndarray, nodes: np.ndarray
    ) -> FlowLumen:
        """Return the boundary of the lumen mesh."""
        mesh, frames = result["mesh"], result["frames"]
        vertices, faces = np.unique(
            np.asarray(mesh["boundary_faces"], dtype=np.int64), return_inverse=True
        )
        return FlowLumen(
            points_mm[vertices],
            faces.reshape(-1, 3),
            mesh["boundary_regions"],
            nodes[vertices],
            np.asarray(frames["displacement_m"])[:, vertices]
            if "displacement_m" in frames
            else None,
        )
