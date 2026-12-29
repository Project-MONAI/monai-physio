"""Files and plots of aortic blood-flow results, for any solver.

:class:`AortaVisualizeFlow` writes what every flow workflow result holds:
the pressure-and-flow plot of the last two beats, the per-step series, run
record and summary, and the 3D fields as one OpenUSD file.
:class:`AortaVisualizeFlowNS` and :class:`AortaVisualizeFlowLB` add the
domains of the Navier-Stokes (NS) and lattice-Boltzmann (LB) workflows.  The
workflows themselves write no files.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple, Optional

import numpy as np
import pyvista as pv
from pxr import Gf, Usd, UsdGeom
from scipy.spatial import cKDTree

from ..convert_vtk_to_usd import (
    ConversionSettings,
    ConvertVTKToUSD,
    DataType,
    GenericArray,
    MaterialManager,
    MeshData,
    UsdMeshConverter,
    add_framing_camera,
    lps_points_to_usd,
)
from ..monai_physio_base import MONAIPhysioBase
from ..process_flow_boundaries import ProcessFlowBoundaries
from ..usd_schema import FIELD_PREFIX, SCHEMA_VERSION, write_attributes
from .process_flow_usd import AortaProcessFlowUSD
from .workflow_simulate_flow_base import AortaWorkflowSimulateFlowBase


class FlowLumen(NamedTuple):
    """The lumen surface of a 3D result, as :class:`AortaVisualizeFlow` writes it."""

    #: Points of the imaged lumen, LPS [mm].
    points_mm: np.ndarray
    #: (F, 3) corners of the triangles.
    faces: np.ndarray
    #: (F,) 0 for the wall, else the region of the port.
    regions: np.ndarray
    #: Row of each point in the pressure frames.
    nodes: np.ndarray
    #: Frames x points x 3 displacement [m, LPS]; ``None`` for a rigid wall.
    displacement_m: Optional[np.ndarray]


class AortaVisualizeFlow(MONAIPhysioBase):
    """Write the plots, series, summary and OpenUSD file of an aorta flow result."""

    #: Name of the prim under ``/World`` that holds the flow in a USD file.
    USD_NAME = "aorta_flow"
    #: Solver of the results, as named in a USD file.
    SOLVER: ClassVar[str]
    #: What the fields of a USD file are; see ``PhysioFieldAPI``.
    USD_FIELDS: ClassVar[Mapping[str, Mapping[str, str]]] = {
        "velocity_m_s": {
            "quantity": "velocity",
            "unit": "m/s",
            "rank": "vector",
            "colormap": "turbo",
        },
        "mean_velocity_m_s": {
            "quantity": "velocity",
            "unit": "m/s",
            "rank": "scalar",
            "colormap": "turbo",
        },
        "pressure_pa": {
            "quantity": "pressure",
            "unit": "Pa",
            "rank": "scalar",
            "colormap": "plasma",
        },
        "displacement_m": {
            "quantity": "displacement",
            "unit": "m",
            "rank": "vector",
            "colormap": "viridis",
        },
        "flow_m3_s": {
            "quantity": "flow_rate",
            "unit": "m3/s",
            "rank": "scalar",
            "colormap": "turbo",
        },
    }
    #: USD color of the lumen surface.
    LUMEN_COLOR = (0.796, 0.839, 0.886)

    def __init__(self, log_level: int | str = logging.INFO) -> None:
        """Initialize AortaVisualizeFlow.

        Args:
            log_level: Logging level.  Default: ``logging.INFO``.
        """
        super().__init__(class_name=self.__class__.__name__, log_level=log_level)

    def save_plots(self, result: Mapping[str, Any], output_directory: str) -> str:
        """Plot the last two beats of pressure and flow to ``pressure_flow.png``.

        The top panel shows the root and distal-outlet pressures, the next
        one the inflow and each outlet's flow; when ``result["series"]``
        holds ``"max_displacement_m"``, a moving wall's, a third shows the
        lumen volume change and the largest wall displacement.

        Args:
            result: The result of a workflow's ``process``.
            output_directory: Directory to write into (created if absent).

        Returns:
            Path of the saved PNG.
        """
        # A plain Figure renders with Agg, without a GUI backend.
        from matplotlib.figure import Figure

        os.makedirs(output_directory, exist_ok=True)
        series = result["series"]
        times = np.asarray(series["times_s"])
        beat_s = 60.0 / float(result["summary"]["heart_rate_bpm"])
        shown = AortaWorkflowSimulateFlowBase._last_beat(times, 2 * beat_s)
        root = (
            np.asarray(series["root_pressure_pa"])[shown]
            / ProcessFlowBoundaries.MMHG_PA
        )
        distal = (
            np.asarray(series["outlet_pressure_pa"]["distal"])[shown]
            / ProcessFlowBoundaries.MMHG_PA
        )
        path = os.path.join(output_directory, "pressure_flow.png")
        wall = "max_displacement_m" in series
        rows = 3 if wall else 2
        fig = Figure(figsize=(8.0, 2.0 + 2.0 * rows))
        axes = fig.subplots(rows, 1, sharex=True)
        top, middle = axes[0], axes[1]
        top.plot(times[shown], root, label="root")
        top.plot(times[shown], distal, label="distal", linestyle="--")
        top.set_ylabel("Pressure (mmHg)")
        top.legend(loc="upper right")
        middle.plot(
            times[shown],
            np.asarray(series["inlet_flow_m3_s"])[shown] * 1e6,
            label="inflow",
            color="black",
        )
        for name, values in series["outlet_flow_m3_s"].items():
            middle.plot(times[shown], np.asarray(values)[shown] * 1e6, label=name)
        middle.set_ylabel("Flow (mL/s)")
        middle.legend(loc="upper right")
        if wall:
            self._plot_wall(axes[2], series, shown)
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        return path

    def save_overlay_plot(
        self,
        series: Mapping[str, Mapping[str, Any]],
        beat_s: float,
        path: str,
    ) -> str:
        """Overlay the last beat of several results' pressures and flows.

        The top panel shows each result's root and distal-outlet pressure,
        the bottom one each outlet's flow: one color per outlet, one line
        style per result. Times are from the start of each result's last
        beat, so results of different beat counts overlay.

        Args:
            series: Result label -> its ``result["series"]`` (or the same
                keys read back from ``steps.npz``); the results share their
                outlets.
            beat_s: Beat duration in seconds.
            path: PNG file to write (its directory is created if absent).

        Returns:
            *path*.

        Raises:
            ValueError: If there are more than four results.
        """
        from matplotlib.figure import Figure

        styles = ("-", "--", ":", "-.")
        if len(series) > len(styles):
            raise ValueError(f"At most {len(styles)} results, got {len(series)}")
        outlets = list(
            dict.fromkeys(
                name
                for values in series.values()
                for name in values["outlet_flow_m3_s"]
            )
        )
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig = Figure(figsize=(9.0, 7.0))
        top, bottom = fig.subplots(2, 1, sharex=True)
        for (label, values), style in zip(series.items(), styles):
            times = np.asarray(values["times_s"])
            shown = AortaWorkflowSimulateFlowBase._last_beat(times, beat_s)
            in_beat = times[shown] - (times[-1] - beat_s)
            for k, (name, pressure) in enumerate(
                (
                    ("root", values["root_pressure_pa"]),
                    ("distal", values["outlet_pressure_pa"]["distal"]),
                )
            ):
                top.plot(
                    in_beat,
                    np.asarray(pressure)[shown] / ProcessFlowBoundaries.MMHG_PA,
                    color=f"C{k}",
                    linestyle=style,
                    label=f"{label} {name}",
                )
            for name, flow in values["outlet_flow_m3_s"].items():
                bottom.plot(
                    in_beat,
                    np.asarray(flow)[shown] * 1e6,
                    color=f"C{outlets.index(name)}",
                    linestyle=style,
                    label=f"{label} {name}",
                )
        top.set_ylabel("Pressure (mmHg)")
        top.legend(loc="upper right", fontsize="small")
        bottom.set_ylabel("Outlet flow (mL/s)")
        bottom.set_xlabel("Time in the last beat (s)")
        bottom.legend(loc="upper right", fontsize="small", ncol=2)
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        return path

    @staticmethod
    def _plot_wall(axis: Any, series: Mapping[str, Any], shown: np.ndarray) -> None:
        """Plot the lumen volume change and the largest wall displacement."""
        times = np.asarray(series["times_s"])
        volume = np.asarray(series["volume_m3"])
        axis.plot(
            times[shown],
            (volume[shown] - volume[shown].min()) * 1e6,
            label="lumen volume change (mL)",
        )
        axis.plot(
            times[shown],
            np.asarray(series["max_displacement_m"])[shown] * 1e3,
            label="largest wall displacement (mm)",
            linestyle="--",
        )
        axis.set_ylabel("Wall")
        axis.legend(loc="upper right")

    def save_series(
        self, result: Mapping[str, Any], output_directory: str
    ) -> dict[str, str]:
        """Write the per-step series, the run record and the summary.

        Files written to *output_directory* (created if absent):

        - ``steps.npz`` - every array of ``result["series"]``, the outlet
          arrays as ``outlet_flow_m3_s_<name>`` and
          ``outlet_pressure_pa_<name>``.
        - ``run.json`` - ``result["run"]``, when the result has one.
        - ``summary.json`` - ``result["summary"]``.

        Args:
            result: The result of a workflow's ``process``.
            output_directory: Directory to write into.

        Returns:
            File kind (``"steps"``, ``"run"``, ``"summary"``) -> path of the
            saved file.
        """
        os.makedirs(output_directory, exist_ok=True)
        paths = {"steps": os.path.join(output_directory, "steps.npz")}
        if "run" in result:
            paths["run"] = os.path.join(output_directory, "run.json")
        paths["summary"] = os.path.join(output_directory, "summary.json")
        np.savez_compressed(paths["steps"], **self._array_items(result["series"]))
        if "run" in result:
            self._save_json(result["run"], paths["run"])
        self._save_json(result["summary"], paths["summary"])
        return paths

    def save_flow_usd(
        self,
        result: Mapping[str, Any],
        output_usd_file: str,
        case_usd_file: Optional[str] = None,
    ) -> str:
        """Write the saved 3D frames as one time-sampled OpenUSD file.

        The file is in the frame of every MONAI Physio USD file (metres, Y up;
        see :func:`monai_physio.vtk_to_usd.lps_to_usd`), with vectors in its
        axes. ``/World/aorta`` is the prepared aorta and its materials, and
        ``/World/aorta_flow`` the run, which holds:

        - ``Mesh`` - a ``UsdGeom.TetMesh`` of the solver's domain, which moves
          with the wall when the solver's mesh does, with the primvars
          ``physio:velocity_m_s`` and ``physio:pressure_pa`` at its points, and
          ``physio:displacement_m`` when they move. Its purpose is ``guide``:
          viewers do not draw the tetrahedra, and ``monai-physio-view`` shows
          the flow in them.
        - ``Lumen`` - the surface of the lumen, which moves with the wall, with
          ``physio:pressure_pa``, the wall and the ports as regions and, for a
          moving wall, ``physio:displacement_m`` from the imaged lumen.
        - ``Wall`` - for a moving wall, a ``UsdGeom.TetMesh`` of the wall at
          rest, with its clamped points and its supported faces. Its purpose is
          ``guide`` too.
        - ``Conditions`` - the inflow, also over time, the outlets and what holds
          the wall.

        The points of what moves are time samples, and their default value is
        the shape at rest, which the simulation started from.

        Time code *i* is frame *i*, and the file plays in real time. The
        attributes of :mod:`monai_physio.usd_schema` describe the fields, the
        blood and the wall, the cardiac cycle, the settings of the simulation and
        the first view: the frame of peak inflow, with the flow shown as
        particles. :meth:`AortaProcessFlowUSD.load_run` starts the run again
        from the file.

        Args:
            result: The result of a 3D or fluid-structure workflow's
                ``process``, of the solver of this class.
            output_usd_file: Path of the USD file to write.
            case_usd_file: A file of :meth:`AortaProcessFlowUSD.save_case` that
                holds the aorta. The run file then refers to it, and holds only
                what differs from it. By default the run file holds everything.

        Returns:
            *output_usd_file*.
        """
        frames = result["frames"]
        points_mm, tetrahedra, nodes = self._flow_tetrahedra(result)
        times_s = np.asarray(frames["times_s"], dtype=np.float64)
        cells = np.c_[np.full(len(tetrahedra), 4), tetrahedra].ravel()
        cell_types = np.full(len(tetrahedra), pv.CellType.TETRA, dtype=np.uint8)
        grids = []
        for index in range(len(times_s)):
            points = points_mm
            if "displacement_m" in frames:
                moved_m = np.asarray(frames["displacement_m"][index])
                points = points_mm + 1e3 * moved_m
            grid = pv.UnstructuredGrid(cells, cell_types, points)
            if "displacement_m" in frames:
                grid.point_data["displacement_m"] = self._to_y_up(moved_m)
            grid.point_data["velocity_m_s"] = self._to_y_up(
                np.asarray(frames["velocity_m_s"][index])[nodes]
            )
            grid.point_data["pressure_pa"] = np.asarray(frames["pressure_pa"][index])[
                nodes
            ].astype(np.float32)
            grids.append(grid)
        stage = self._convert_frames(
            grids, times_s, output_usd_file, output_tet_mesh=True
        )
        mesh = stage.GetPrimAtPath(f"/World/{self.USD_NAME}/Mesh")
        UsdGeom.TetMesh(mesh).CreatePurposeAttr(UsdGeom.Tokens.guide)
        self._set_rest_shape(UsdGeom.TetMesh(mesh), points_mm)
        self._describe_fields(mesh, *grids[0].point_data.keys())
        write_attributes(
            mesh,
            "PhysioFlowDisplayAPI",
            {"mode": "particles", "seeding": "whole lumen"},
        )
        lumen, regions = self._write_lumen(
            stage, result, self._flow_lumen(result, points_mm, nodes)
        )
        self._write_run(
            stage,
            result,
            float(times_s[0]),
            np.asarray(frames["inlet_flow_m3_s"]),
            case_usd_file,
            lumen=lumen,
            regions=regions,
        )
        stage.Save()
        return output_usd_file

    def _flow_tetrahedra(
        self, result: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the domain of a 3D result as tetrahedra.

        Returns:
            The points in LPS mm, the (T, 4) corners of the tetrahedra, and for
            each point its row in the velocity and pressure frames.
        """
        raise NotImplementedError

    def _flow_lumen(
        self, result: Mapping[str, Any], points_mm: np.ndarray, nodes: np.ndarray
    ) -> FlowLumen:
        """Return the lumen surface of a 3D result.

        Args:
            result: The result of a workflow's ``process``.
            points_mm: Points of :meth:`_flow_tetrahedra`.
            nodes: Row of each of these points in the frames.
        """
        raise NotImplementedError

    @staticmethod
    def _set_rest_shape(mesh: UsdGeom.PointBased, points_mm: np.ndarray) -> None:
        """Make the shape at rest the default value of points that move."""
        points = lps_points_to_usd(points_mm)
        mesh.GetPointsAttr().Set(points)
        mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))

    @staticmethod
    def _to_y_up(vectors: np.ndarray) -> np.ndarray:
        """Turn LPS vectors to the axes of the USD file, as its points are."""
        turned = np.c_[vectors[:, 0], vectors[:, 2], -vectors[:, 1]]
        return np.asarray(turned, dtype=np.float32)

    def _write_lumen(
        self, stage: Usd.Stage, result: Mapping[str, Any], lumen: FlowLumen
    ) -> tuple[UsdGeom.Mesh, np.ndarray]:
        """Add the lumen surface, which is what a viewer draws.

        Returns:
            The surface, and the region of each of its triangles.
        """
        frames = result["frames"]
        faces = np.asarray(lumen.faces, dtype=np.int32)
        names = ["pressure_pa"]
        if lumen.displacement_m is not None:
            names.append("displacement_m")
        meshes = []
        for index in range(len(frames["times_s"])):
            points = lumen.points_mm
            pressure = np.asarray(frames["pressure_pa"][index])[lumen.nodes]
            arrays = [
                GenericArray(
                    "pressure_pa", pressure.astype(np.float32), 1, DataType.FLOAT
                )
            ]
            if lumen.displacement_m is not None:
                moved_m = np.asarray(lumen.displacement_m[index])
                points = points + 1e3 * moved_m
                arrays.append(
                    GenericArray(
                        "displacement_m", self._to_y_up(moved_m), 3, DataType.FLOAT
                    )
                )
            meshes.append(
                MeshData(
                    points=points,
                    face_vertex_counts=np.full(len(faces), 3, dtype=np.int32),
                    face_vertex_indices=faces.ravel(),
                    generic_arrays=arrays,
                )
            )
        surface = UsdMeshConverter(
            stage,
            ConversionSettings(),
            MaterialManager(stage),
        ).create_time_varying_mesh(
            meshes,
            f"/World/{self.USD_NAME}/Lumen",
            [float(index) for index in range(len(meshes))],
            bind_material=False,
        )
        self._set_rest_shape(surface, lumen.points_mm)
        self._set_lumen_look(surface, 1.0)
        self._describe_fields(surface.GetPrim(), *names)
        # The tetrahedra are not drawn, so the camera is placed anew.
        add_framing_camera(stage)
        return surface, np.asarray(lumen.regions, dtype=np.int32)

    def _describe_fields(self, prim: Usd.Prim, *names: str) -> None:
        """Say what the fields of a prim are, and the range of the scalar ones."""
        for name in names:
            values: dict[str, Any] = dict(self.USD_FIELDS[name])
            primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(f"{FIELD_PREFIX}{name}")
            samples = primvar.GetAttr().GetTimeSamples()
            if values["rank"] == "scalar" and samples:
                frames = [np.asarray(primvar.Get(time)) for time in samples]
                values["display_range"] = Gf.Vec2d(
                    min(float(frame.min()) for frame in frames),
                    max(float(frame.max()) for frame in frames),
                )
            write_attributes(prim, "PhysioFieldAPI", values, instance=name)

    def _write_run(
        self,
        stage: Usd.Stage,
        result: Mapping[str, Any],
        start_s: float,
        inlet_flow_m3_s: np.ndarray,
        case_usd_file: Optional[str],
        **surface: Any,
    ) -> None:
        """Write the cardiac cycle, the first view and the set-up of the run.

        Args:
            stage: Stage with one frame per time code.
            result: The result of a workflow's ``process``.
            start_s: Simulated time of time code 0.
            inlet_flow_m3_s: Inflow at each time code.
            case_usd_file: File that holds the aorta, if not this one.
            surface: ``lumen`` and ``regions`` of
                :meth:`AortaProcessFlowUSD.write_setup`.
        """
        parameters = result["flow_parameters"]
        beat_s = 60.0 / parameters.heart_rate_bpm
        phase = None
        if "beat_start_s" in result:
            phase = 100.0 * ((result["beat_start_s"] + start_s) / beat_s % 1.0)
        world = stage.GetPrimAtPath("/World")
        write_attributes(
            world,
            "PhysioSceneAPI",
            {
                "schema_version": SCHEMA_VERSION,
                "cycle": "cardiac",
                "cycle_period_s": beat_s,
                "phase_at_zero_percent": phase,
                "time_basis": "physical",
            },
        )
        write_attributes(
            world,
            "PhysioViewAPI",
            {
                "camera": "/World/Camera",
                "start_time_s": float(np.argmax(inlet_flow_m3_s))
                / stage.GetTimeCodesPerSecond(),
            },
        )
        setup = AortaProcessFlowUSD(log_level=self.log_level)
        if case_usd_file is not None:
            setup.refer_to_case(stage, case_usd_file)
        setup.write_setup(
            stage,
            result,
            f"/World/{self.USD_NAME}",
            inlet_flow_m3_s,
            solver=self.SOLVER,
            start_s=start_s,
            **surface,
        )

    def _convert_frames(
        self,
        meshes: list[Any],
        times_s: np.ndarray,
        output_usd_file: str,
        *,
        output_tet_mesh: bool = False,
    ) -> Usd.Stage:
        """Write one mesh per evenly spaced time as a USD file that plays in
        real time, and return its stage."""
        interval_s = float(times_s[1] - times_s[0]) if len(times_s) > 1 else 1.0
        converter = ConvertVTKToUSD(
            self.USD_NAME,
            meshes,
            frames_per_second=1.0 / interval_s,
            time_codes=[float(index) for index in range(len(meshes))],
            output_tet_mesh=output_tet_mesh,
            log_level=self.log_level,
        )
        return converter.convert(output_usd_file)

    @staticmethod
    def _nearest_rows(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Return for each target the row of the nearest point."""
        return np.asarray(cKDTree(points).query(targets)[1])

    @classmethod
    def _set_lumen_look(cls, lumen: UsdGeom.Gprim, opacity: float) -> None:
        """Give a lumen surface its color and an opacity that shows the inside."""
        lumen.CreateDisplayColorAttr([cls.LUMEN_COLOR])
        lumen.CreateDisplayOpacityAttr([opacity])

    @staticmethod
    def load_series(path: str) -> dict[str, Any]:
        """Read a ``steps.npz`` of :meth:`save_series` back into a series.

        Returns:
            The arrays of the file, with ``outlet_flow_m3_s`` and
            ``outlet_pressure_pa`` as outlet name -> array again.
        """
        series: dict[str, Any] = {"outlet_flow_m3_s": {}, "outlet_pressure_pa": {}}
        with np.load(path) as steps:
            for key in steps.files:
                nested = next(
                    (
                        name
                        for name in ("outlet_flow_m3_s", "outlet_pressure_pa")
                        if key.startswith(f"{name}_")
                    ),
                    None,
                )
                if nested is None:
                    series[key] = steps[key]
                else:
                    series[nested][key[len(nested) + 1 :]] = steps[key]
        return series

    @staticmethod
    def _save_json(data: Any, path: str) -> None:
        """Write *data* as indented JSON."""
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    @staticmethod
    def _array_items(arrays: Mapping[str, Any]) -> dict[str, Any]:
        """Return *arrays* flat for ``np.savez``: ``key_name`` for nested dicts."""
        flat: dict[str, Any] = {}
        for key, value in arrays.items():
            if isinstance(value, Mapping):
                for name, values in value.items():
                    flat[f"{key}_{name}"] = np.asarray(values)
            else:
                flat[key] = np.asarray(value)
        return flat
