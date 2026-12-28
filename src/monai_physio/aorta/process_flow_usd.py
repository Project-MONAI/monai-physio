"""The set-up of an aortic blood-flow simulation in a USD file.

:class:`AortaProcessFlowUSD` writes what a flow workflow started from: the aorta
with its regions and materials, the inflow, the outlets and the settings. It also
reads them back, so that a simulation can be run again from its USD file alone::

    workflow, inputs = AortaProcessFlowUSD().load_run("aorta_flow.usd")
    result = workflow.process(**inputs)

:class:`AortaVisualizeFlow` writes the results into the same file. The aorta can
also be a file of its own, a case, that the files of several runs share
(:meth:`AortaProcessFlowUSD.save_case`). The prims and attributes are described in
``docs/developer/usd_medical_schema.rst``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Optional, Union

import numpy as np
import pyvista as pv
from pxr import Sdf, Tf, Usd, UsdGeom, Vt
from scipy.spatial import cKDTree

from .. import __version__
from ..anatomy_taxonomy import TISSUES
from ..convert_vtk_to_usd import lps_points_to_usd
from ..monai_physio_base import MONAIPhysioBase
from ..process_flow_boundaries import Windkessel
from ..usd_schema import (
    FIELD_PREFIX,
    SCHEMA_VERSION,
    attribute_name,
    cite,
    read_attributes,
    read_regions,
    write_attributes,
    write_material,
    write_part,
    write_regions,
)
from .flow_parameters import AortaFlowParameters
from .process_flow import AortaProcessFlow
from .process_geometry import AortaProcessGeometry
from .workflow_simulate_flow_1d_ns import AortaWorkflowSimulateFlow1DNS
from .workflow_simulate_flow_3d_lb import AortaWorkflowSimulateFlow3DLB
from .workflow_simulate_flow_3d_ns import AortaWorkflowSimulateFlow3DNS

#: The workflows whose runs can be started again from their file.
AortaStoredWorkflow = Union[
    AortaWorkflowSimulateFlow1DNS,
    AortaWorkflowSimulateFlow3DLB,
    AortaWorkflowSimulateFlow3DNS,
]


class _StoredOutlets(AortaProcessFlow):
    """Flow tools that end each outlet in the Windkessel that a file holds."""

    def __init__(
        self, conditions: Mapping[str, Mapping[str, Any]], log_level: int | str
    ) -> None:
        """Keep the ``rcr`` conditions of a run by outlet name."""
        super().__init__(log_level=log_level)
        self.conditions = conditions

    def windkessels(
        self, flow_parameters: AortaFlowParameters, outlet_names: Sequence[str]
    ) -> dict[str, Windkessel]:
        """Return the model of each outlet, at its initial pressure."""
        return {
            name: Windkessel(
                self.conditions[name]["proximal_resistance_pa_s_m3"],
                self.conditions[name]["distal_resistance_pa_s_m3"],
                self.conditions[name]["compliance_m3_pa"],
                self.conditions[name]["initial_pressure_pa"],
            )
            for name in outlet_names
        }


class AortaProcessFlowUSD(MONAIPhysioBase):
    """Write and read the anatomy, conditions and settings of a flow simulation."""

    #: Prim of the aorta, in a run file and in a case file.
    PART_PATH: ClassVar[str] = "/World/aorta"
    #: Name of the region that is no port.
    WALL: ClassVar[str] = "wall"
    #: Workflows that :meth:`load_run` can start again.
    WORKFLOWS: ClassVar[Mapping[str, type[AortaStoredWorkflow]]] = {
        workflow.__name__: workflow
        for workflow in (
            AortaWorkflowSimulateFlow1DNS,
            AortaWorkflowSimulateFlow3DNS,
            AortaWorkflowSimulateFlow3DLB,
        )
    }
    #: Settings whose attribute has another name than the workflow's.
    RENAMED_SETTINGS: ClassVar[Mapping[str, str]] = {"beats": "cycles"}

    def __init__(self, log_level: int | str = logging.INFO) -> None:
        """Initialize AortaProcessFlowUSD.

        Args:
            log_level: Logging level.  Default: ``logging.INFO``.
        """
        super().__init__(class_name=self.__class__.__name__, log_level=log_level)

    # ─────────────────────────── Case files ────────────────────────────────

    def save_case(
        self,
        geometry: Mapping[str, Any],
        flow_parameters: AortaFlowParameters,
        output_usd_file: str,
    ) -> str:
        """Write the aorta and its materials to a file that runs can share.

        Give the file to :meth:`AortaVisualizeFlow.save_flow_usd`; images can be
        added with :meth:`monai_physio.ConvertImageToUSD.add_to_usd`. A run file
        refers to the case and holds what differs from it, so do not change a
        case that has runs: write another one.

        Args:
            geometry: A result of :meth:`AortaProcessGeometry.prepare`.
            flow_parameters: The blood and wall properties.
            output_usd_file: Path of the USD file to write.

        Returns:
            *output_usd_file*.
        """
        stage = Usd.Stage.CreateNew(output_usd_file)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(world)
        write_attributes(world, "PhysioSceneAPI", {"schema_version": SCHEMA_VERSION})
        self._write_part(stage, geometry, flow_parameters, wall=True)
        stage.Save()
        return output_usd_file

    @staticmethod
    def refer_to_case(stage: Usd.Stage, case_usd_file: str) -> None:
        """Add the parts and images of a case to the scene of a run.

        Raises:
            FileNotFoundError: If there is no such case.
        """
        case = Path(case_usd_file).resolve()
        if not case.is_file():
            raise FileNotFoundError(f"No case file {case}")
        run = Path(stage.GetRootLayer().realPath).resolve()
        path = case.as_posix()
        # A relative path lets the folder of both files move. None leads to
        # another Windows drive.
        if case.drive == run.drive:
            path = Path(os.path.relpath(case, run.parent)).as_posix()
            path = path if path.startswith("..") else f"./{path}"
        stage.GetDefaultPrim().GetReferences().AddReference(path)

    # ─────────────────────────── Writing a run ─────────────────────────────

    def write_setup(
        self,
        stage: Usd.Stage,
        result: Mapping[str, Any],
        run_path: str,
        inflow_m3_s: np.ndarray,
        *,
        solver: str,
        start_s: float,
        lumen: Optional[UsdGeom.Mesh] = None,
        regions: Optional[np.ndarray] = None,
    ) -> None:
        """Write what the simulation of a result started from.

        A result that lacks some of it, such as one whose geometry is not known,
        gives a file without those parts.

        Args:
            stage: Stage with one frame per time code.
            result: The result of a workflow's ``process``.
            run_path: Prim of the run.
            inflow_m3_s: Inflow at each time code.
            solver: Name of the solver.
            start_s: Simulated time of time code 0.
            lumen: Surface of a 3D result, whose regions are named.
            regions: Region of each face of *lumen*, 0 for the wall.
        """
        geometry = result.get("geometry", {})
        moving = lumen is not None and bool(
            UsdGeom.PrimvarsAPI(lumen).HasPrimvar(f"{FIELD_PREFIX}displacement_m")
        )
        self._write_part(stage, geometry, result["flow_parameters"], wall=moving)
        # Whatever draws the run draws its own surface.
        for child in stage.GetPrimAtPath(self.PART_PATH).GetChildren():
            UsdGeom.Imageable(child).CreatePurposeAttr(UsdGeom.Tokens.guide)
        surface = UsdGeom.Mesh(stage.GetPrimAtPath(f"{self.PART_PATH}/Surface"))
        if lumen is not None and regions is not None:
            write_regions(lumen, self._region_faces(geometry, regions))
            surface = surface or lumen

        parameters = result["flow_parameters"]
        settings = {
            self.RENAMED_SETTINGS.get(name, name): value
            for name, value in result.get("settings", {}).items()
        }
        write_attributes(
            stage.GetPrimAtPath(run_path),
            "PhysioSimulationAPI",
            {
                "solver": solver,
                "workflow": result.get("workflow"),
                "software_version": f"monai-physio {__version__}",
                "anatomy": self.PART_PATH,
                "heart_rate_bpm": parameters.heart_rate_bpm,
                "systolic_pressure_mmhg": parameters.systolic_pressure_mmhg,
                "diastolic_pressure_mmhg": parameters.diastolic_pressure_mmhg,
                "start_time_s": start_s,
                **settings,
            },
        )
        self._write_conditions(
            stage, result, f"{run_path}/Conditions", surface, inflow_m3_s, moving
        )

    def _write_part(
        self,
        stage: Usd.Stage,
        geometry: Mapping[str, Any],
        parameters: AortaFlowParameters,
        *,
        wall: bool,
    ) -> None:
        """Write the aorta, or what differs from the aorta of a case."""
        part = UsdGeom.Xform.Define(stage, self.PART_PATH).GetPrim()
        write_part(part, "aorta")
        materials = [("fluid", "newtonian", "blood")]
        if wall:
            materials.append(("solid", "neo_hookean", "aortic_wall"))
        names = {
            "fluid": ("density_kg_m3", "viscosity_pa_s"),
            "solid": ("young_modulus_pa", "poisson_ratio", "wall_thickness_mm"),
        }
        for physics, model, tissue in materials:
            values = {name: getattr(parameters, name) for name in names[physics]}
            known = read_attributes(part, "PhysioMaterialAPI", instance=physics)
            if known != {"model": model, **values}:
                write_material(part, physics, model, TISSUES[tissue], values)
        if {"surface", "centerline", "ports"} <= set(geometry):
            self._write_surface(stage, geometry)
            self._write_centerline(stage, geometry["centerline"])

    def _write_surface(self, stage: Usd.Stage, geometry: Mapping[str, Any]) -> None:
        """Write what the case does not have of the lumen surface and its regions."""
        surface = geometry["surface"]
        points = lps_points_to_usd(np.asarray(surface.points))
        corners = np.asarray(surface.regular_faces, dtype=np.int32).ravel()
        faces = self._region_faces(geometry, np.asarray(surface.cell_data["Region"]))
        mesh = UsdGeom.Mesh.Define(stage, f"{self.PART_PATH}/Surface")
        if np.array_equal(
            np.asarray(mesh.GetPointsAttr().Get()), np.asarray(points)
        ) and np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), corners):
            known = read_regions(mesh)
            named = {Tf.MakeValidIdentifier(name): i for name, i in faces.items()}
            if set(known) != set(named) or any(
                not np.array_equal(known[name], index) for name, index in named.items()
            ):
                write_regions(mesh, faces)
            return
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(np.full(len(corners) // 3, 3, dtype=np.int32))
        mesh.CreateFaceVertexIndicesAttr(corners)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
        write_regions(mesh, faces)

    def _write_centerline(self, stage: Usd.Stage, centerline: pv.PolyData) -> None:
        """Write the centerline with the arc length and lumen area along it.

        A case that has the same is not repeated.
        """
        points = lps_points_to_usd(np.asarray(centerline.points))
        area_mm2 = np.asarray(centerline.point_data["area_mm2"], dtype=np.float64)
        curve = UsdGeom.BasisCurves.Define(stage, f"{self.PART_PATH}/Centerline")
        primvars = UsdGeom.PrimvarsAPI(curve)
        if np.array_equal(
            np.asarray(curve.GetPointsAttr().Get()), np.asarray(points)
        ) and all(
            np.array_equal(
                primvars.GetPrimvar(f"{FIELD_PREFIX}{name}").Get(),
                np.asarray(centerline.point_data[name], dtype=np.float64),
            )
            for name in ("arc_length_mm", "area_mm2")
        ):
            return
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateCurveVertexCountsAttr([len(points)])
        curve.CreatePointsAttr(points)
        widths = Vt.FloatArray.FromNumpy(
            (2e-3 * np.sqrt(area_mm2 / np.pi)).astype(np.float32)
        )
        curve.CreateWidthsAttr(widths)
        curve.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        curve.CreateExtentAttr(UsdGeom.Curves.ComputeExtent(points, widths))
        for name, quantity, unit in (
            ("arc_length_mm", "arc_length", "mm"),
            ("area_mm2", "area", "mm2"),
        ):
            primvars.CreatePrimvar(
                f"{FIELD_PREFIX}{name}",
                Sdf.ValueTypeNames.DoubleArray,
                UsdGeom.Tokens.vertex,
            ).Set(np.asarray(centerline.point_data[name], dtype=np.float64))
            write_attributes(
                curve.GetPrim(),
                "PhysioFieldAPI",
                {"quantity": quantity, "unit": unit, "rank": "scalar"},
                instance=name,
            )

    def _region_faces(
        self, geometry: Mapping[str, Any], regions: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Return region name -> its faces: the wall, then the ports in order.

        A region that no port of the geometry has is named by its number.

        Raises:
            ValueError: If :meth:`AortaProcessGeometry.check_port_names` refuses
                the names of the ports.
        """
        names = {0: self.WALL}
        ports = geometry.get("ports", {})
        AortaProcessGeometry.check_port_names(ports)
        for name, port in ports.items():
            names[int(port["label_id"])] = name
        for region in np.unique(regions):
            names.setdefault(int(region), f"region_{region}")
        faces = {name: np.flatnonzero(regions == i) for i, name in names.items()}
        return {name: index for name, index in faces.items() if len(index)}

    def _write_conditions(
        self,
        stage: Usd.Stage,
        result: Mapping[str, Any],
        path: str,
        surface: UsdGeom.Mesh,
        inflow_m3_s: np.ndarray,
        moving: bool,
    ) -> None:
        """Write the inflow, the outlets, and what holds the wall."""
        parameters = result["flow_parameters"]
        UsdGeom.Scope.Define(stage, path)
        known = read_regions(surface) if surface else {}

        def write(name: str, kind: str, region: str, **values: Any) -> Usd.Prim:
            name = Tf.MakeValidIdentifier(name)
            region = Tf.MakeValidIdentifier(region)
            prim = UsdGeom.Scope.Define(stage, f"{path}/{name}").GetPrim()
            target = f"{surface.GetPath()}/{region}" if region in known else None
            values = {"type": kind, "applies_to": target, **values}
            write_attributes(prim, "PhysioConditionAPI", values)
            return prim

        ports = result.get("geometry", {}).get("ports", {})
        inlets = [name for name, port in ports.items() if port["role"] == "inlet"]
        outlets = [name for name, port in ports.items() if port["role"] == "outlet"]
        inlet = inlets[0] if inlets else "root"
        inflow = write(
            inlet,
            "flow",
            inlet,
            smoothing_s=parameters.inflow_smoothing_s,
            **result.get("inflow", {}),
        )
        for index, flow in enumerate(inflow_m3_s):
            write_attributes(
                inflow, "PhysioConditionAPI", {"flow_m3_s": float(flow)}, time=index
            )
        models = result.get("outlets", {})
        if not models and outlets and parameters.total_resistance_pa_s_m3 is not None:
            # A result of another program than the workflows has the totals only.
            models = AortaProcessFlow(log_level=self.log_level).windkessels(
                parameters, outlets
            )
        for name, model in models.items():
            if isinstance(model, Windkessel):
                write(
                    name,
                    "rcr",
                    name,
                    proximal_resistance_pa_s_m3=model.proximal_resistance,
                    distal_resistance_pa_s_m3=model.distal_resistance,
                    compliance_m3_pa=model.compliance,
                    initial_pressure_pa=model.pressure,
                )
        write(self.WALL, "no_slip", self.WALL)
        stiffness = parameters.tether_stiffness_pa_m
        if moving and stiffness is not None:
            tether = write("tether", "spring", self.WALL, stiffness_pa_m=stiffness)
            cite(
                tether.GetAttribute(
                    attribute_name("PhysioConditionAPI", "stiffness_pa_m")
                ),
                TISSUES["aortic_wall"].properties["tether_stiffness_pa_m"],
            )

    # ─────────────────────────── Reading a run ─────────────────────────────

    def load_run(self, usd_file: str) -> tuple[AortaStoredWorkflow, dict[str, Any]]:
        """Return a workflow and its inputs, to run a simulation again.

        The workflow has the settings and the outlets of the run, so it does not
        calibrate them anew. Points are stored with 32 bits, so the geometry is
        that of the first run to about 1e-5 mm: a 1D result repeats to rounding
        error, and a 3D one differs in the detail of its eddies. A 3D
        Navier-Stokes run starts from its mesh.

        Args:
            usd_file: File of :meth:`AortaVisualizeFlowNS.save_flow_usd_1d` or
                :meth:`AortaVisualizeFlow.save_flow_usd`.

        Returns:
            The workflow, and the arguments of its ``process``.

        Raises:
            ValueError: If the file holds no run of :attr:`WORKFLOWS`, or not all
                that the run started from. A run with a moving wall cannot be
                started again: the file has no mesh of the wall.
        """
        stage = Usd.Stage.Open(usd_file)
        name = attribute_name("PhysioSimulationAPI", "solver")
        run = next((prim for prim in stage.Traverse() if prim.HasAttribute(name)), None)
        if run is None:
            raise ValueError(f"{usd_file} has no simulation")
        simulation = read_attributes(run, "PhysioSimulationAPI")
        workflow_name = str(simulation.get("workflow"))
        if workflow_name not in self.WORKFLOWS:
            raise ValueError(
                f"{usd_file} holds a run of {workflow_name}, which cannot be "
                f"started from a file; {sorted(self.WORKFLOWS)} can"
            )
        anatomy = simulation.get("anatomy")
        part = stage.GetPrimAtPath(anatomy) if anatomy else None
        conditions = {
            prim.GetName(): read_attributes(prim, "PhysioConditionAPI")
            for prim in Usd.PrimRange(run)
            if prim.HasAttribute(attribute_name("PhysioConditionAPI", "type"))
        }
        inflow = next((c for c in conditions.values() if c["type"] == "flow"), {})
        outlets = {n: c for n, c in conditions.items() if c["type"] == "rcr"}
        missing = self._missing(run, part, simulation, inflow, outlets)
        if missing:
            raise ValueError(f"{usd_file} lacks {', '.join(missing)} of its run")
        workflow = self.WORKFLOWS[workflow_name](
            self._read_parameters(part, simulation, inflow, outlets),
            log_level=self.log_level,
        )
        workflow.flow_tools = _StoredOutlets(outlets, self.log_level)
        workflow.set_calibrate_outlets(False)
        for setting in workflow.SETTINGS:
            value = simulation[self.RENAMED_SETTINGS.get(setting, setting)]
            getattr(workflow, f"set_{setting}")(value)
        geometry = self._read_geometry(part)
        inputs: dict[str, Any] = {
            "inflow_m3_s": np.array(inflow["interval_flow_m3_s"]),
            "inflow_interval_s": inflow["interval_s"],
            "geometry": geometry,
        }
        if isinstance(workflow, AortaWorkflowSimulateFlow3DNS):
            labels = {name: p["label_id"] for name, p in geometry["ports"].items()}
            inputs["mesh"] = self._read_mesh(run, labels)
        return workflow, inputs

    @staticmethod
    def _child(prim: Optional[Usd.Prim], kind: Any) -> Any:
        """Return the first child of a prim that is of a schema class, if any."""
        children = prim.GetChildren() if prim else []
        return next((kind(child) for child in children if child.IsA(kind)), None)

    def _missing(
        self,
        run: Usd.Prim,
        part: Optional[Usd.Prim],
        simulation: Mapping[str, Any],
        inflow: Mapping[str, Any],
        outlets: Mapping[str, Mapping[str, Any]],
    ) -> list[str]:
        """Return what :meth:`load_run` needs and a file does not have."""
        workflow = self.WORKFLOWS[simulation["workflow"]]
        settings = {self.RENAMED_SETTINGS.get(n, n) for n in workflow.SETTINGS}
        settings |= {
            "heart_rate_bpm",
            "systolic_pressure_mmhg",
            "diastolic_pressure_mmhg",
        }
        blood = (
            read_attributes(part, "PhysioMaterialAPI", instance="fluid") if part else {}
        )
        surface = self._child(part, UsdGeom.Mesh)
        regions = read_regions(surface) if surface else {}
        curve = self._child(part, UsdGeom.BasisCurves)
        model = {
            "proximal_resistance_pa_s_m3",
            "distal_resistance_pa_s_m3",
            "compliance_m3_pa",
            "initial_pressure_pa",
        }
        complete = {
            "the anatomy": bool(part),
            "the settings": settings <= set(simulation),
            "the blood": {"density_kg_m3", "viscosity_pa_s"} <= set(blood),
            "the surface of the aorta": {"root", "distal"} <= set(regions),
            "the centerline": curve is not None
            and all(
                UsdGeom.PrimvarsAPI(curve).HasPrimvar(f"{FIELD_PREFIX}{name}")
                for name in ("arc_length_mm", "area_mm2")
            ),
            "the inflow": {"interval_flow_m3_s", "interval_s", "smoothing_s"}
            <= set(inflow),
            "the outlets": bool(outlets)
            and set(regions) - {self.WALL, "root"} <= set(outlets)
            and all(model <= set(outlet) for outlet in outlets.values()),
            "the mesh": workflow is not AortaWorkflowSimulateFlow3DNS
            or None
            not in (self._child(run, UsdGeom.TetMesh), self._child(run, UsdGeom.Mesh)),
        }
        return [name for name, there in complete.items() if not there]

    @staticmethod
    def _read_parameters(
        part: Usd.Prim,
        simulation: Mapping[str, Any],
        inflow: Mapping[str, Any],
        outlets: Mapping[str, Mapping[str, Any]],
    ) -> AortaFlowParameters:
        """Return the flow parameters, with the totals and shares of the outlets."""
        proximal = {n: c["proximal_resistance_pa_s_m3"] for n, c in outlets.items()}
        resistance = {
            n: proximal[n] + c["distal_resistance_pa_s_m3"] for n, c in outlets.items()
        }
        total = 1.0 / sum(1.0 / value for value in resistance.values())
        first = next(iter(outlets))
        blood = read_attributes(part, "PhysioMaterialAPI", instance="fluid")
        return AortaFlowParameters(
            heart_rate_bpm=simulation["heart_rate_bpm"],
            systolic_pressure_mmhg=simulation["systolic_pressure_mmhg"],
            diastolic_pressure_mmhg=simulation["diastolic_pressure_mmhg"],
            inflow_smoothing_s=inflow["smoothing_s"],
            total_resistance_pa_s_m3=total,
            total_compliance_m3_pa=sum(c["compliance_m3_pa"] for c in outlets.values()),
            proximal_fraction=proximal[first] / resistance[first],
            flow_fractions={n: total / value for n, value in resistance.items()},
            initial_pressure_pa=outlets[first]["initial_pressure_pa"],
            density_kg_m3=blood["density_kg_m3"],
            viscosity_pa_s=blood["viscosity_pa_s"],
        )

    @staticmethod
    def _points_mm(prim: UsdGeom.PointBased) -> np.ndarray:
        """Return the points of a prim that does not move, in LPS mm."""
        x, y, z = (
            1e3
            * np.asarray(
                prim.GetPointsAttr().Get(Usd.TimeCode.EarliestTime()), dtype=np.float64
            ).T
        )
        return np.stack([x, -z, y], axis=1)

    def _read_geometry(self, part: Usd.Prim) -> dict[str, Any]:
        """Return the entries of a prepared geometry that the workflows read."""
        surface = self._child(part, UsdGeom.Mesh)
        curve = self._child(part, UsdGeom.BasisCurves)
        centerline = pv.lines_from_points(self._points_mm(curve))
        for name in ("arc_length_mm", "area_mm2"):
            centerline.point_data[name] = np.asarray(
                UsdGeom.PrimvarsAPI(curve).GetPrimvar(f"{FIELD_PREFIX}{name}").Get()
            )
        faces = np.asarray(surface.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        lumen = pv.PolyData.from_regular_faces(self._points_mm(surface), faces)
        labels: dict[str, int] = {}
        regions = np.zeros(len(faces), dtype=np.int32)
        for name, index in read_regions(surface).items():
            if name != self.WALL:
                labels[name] = AortaProcessGeometry.FIRST_PORT_LABEL + len(labels)
                regions[index] = labels[name]
        lumen.cell_data["Region"] = regions
        ports = AortaProcessGeometry(log_level=self.log_level).measure_ports(
            lumen, labels, centerline
        )
        return {"surface": lumen, "centerline": centerline, "ports": ports}

    def _read_mesh(
        self, run: Usd.Prim, labels: Mapping[str, int]
    ) -> dict[str, np.ndarray]:
        """Return the lumen mesh of a Navier-Stokes run, with its regions.

        Args:
            run: Prim of the run.
            labels: Port name -> region of its faces.
        """
        volume = self._child(run, UsdGeom.TetMesh)
        lumen = self._child(run, UsdGeom.Mesh)
        points_mm = self._points_mm(volume)
        # The points of the lumen are some of the points of the mesh.
        vertices = np.asarray(cKDTree(points_mm).query(self._points_mm(lumen))[1])
        faces = np.asarray(
            lumen.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.EarliestTime())
        )
        regions = np.zeros(len(faces) // 3, dtype=np.int32)
        for name, index in read_regions(lumen).items():
            if name != self.WALL:
                regions[index] = labels[name]
        return {
            "points_mm": points_mm,
            "tetrahedra": np.asarray(
                volume.GetTetVertexIndicesAttr().Get(Usd.TimeCode.EarliestTime())
            ),
            "boundary_faces": vertices[faces].reshape(-1, 3),
            "boundary_regions": regions,
        }
