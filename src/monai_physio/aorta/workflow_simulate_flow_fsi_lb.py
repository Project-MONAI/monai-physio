"""Workflow for 3D lattice-Boltzmann (LB) blood flow in an aorta with a moving wall.

The workflow prepares an aorta labelmap with :class:`AortaProcessGeometry`
(or takes a prepared geometry), meshes the lumen and a wall shell around it
together with netgen (:meth:`AortaProcessGeometry.fsi_mesh`), fills the
lumen surface with the lattice of :class:`AortaWorkflowSimulateFlow3DLB` and
couples it to the prestressed Neo-Hookean wall of
:class:`AortaWorkflowSimulateFlowFSIBase` with :class:`WarpFluidStructureLB`
(fluid-structure interaction, FSI): every time step moves the lattice's wall
and iterates the blood and the wall to agreement with an interface
quasi-Newton method.

The solver needs a CUDA GPU and NVIDIA cuDSS
(:meth:`monai_physio.WarpCuDssFactor.find_library`).

Typical usage::

    import itk
    from monai_physio import SegmentNVSegmentCTMRI
    from monai_physio.aorta import (
        AortaFlowParameters,
        AortaProcessFlow,
        AortaVisualizeFlowLB,
        AortaWorkflowSimulateFlowFSILB,
    )

    taxonomy = SegmentNVSegmentCTMRI().taxonomy
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=124.0, diastolic_pressure_mmhg=82.0
    )
    lv_volume_ml = AortaProcessFlow.lv_volumes_ml(
        (itk.imread(f) for f in frame_files), [taxonomy.label_id("ventricle_left")]
    )
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_ml, flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlowFSILB(flow_parameters)
    workflow.set_aorta_label_ids((taxonomy.label_id("aorta"),))
    workflow.set_branch_label_ids(
        {
            "BCT": taxonomy.label_id("brachiocephalic_trunk"),
            "LCCA": taxonomy.label_id("common_carotid_artery_left"),
            "LSA": taxonomy.label_id("subclavian_artery_left"),
        }
    )
    result = workflow.process(
        itk.imread("labelmap.mha"),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    visualize = AortaVisualizeFlowLB()
    visualize.save_series(result, "./out")
    visualize.save_flow_usd(result, "./out/aorta_flow.usd")
    visualize.save_plots(result, "./out")
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Optional

import itk
import numpy as np

from ..process_flow_boundaries import ProcessFlowBoundaries
from ..warp_flow_lb import WarpFlowLB
from ..warp_fluid_structure_lb import WarpFluidStructureLB
from .flow_parameters import AortaFlowParameters
from .workflow_simulate_flow_3d_lb import AortaWorkflowSimulateFlow3DLB
from .workflow_simulate_flow_fsi_base import AortaWorkflowSimulateFlowFSIBase


class AortaWorkflowSimulateFlowFSILB(
    AortaWorkflowSimulateFlowFSIBase, AortaWorkflowSimulateFlow3DLB
):
    """Simulate 3D lattice-Boltzmann blood flow in an aorta whose wall moves.

    The lattice, its inflow, outlets and summary are those of
    :class:`AortaWorkflowSimulateFlow3DLB`; the wall, its compliance and the
    calibration of the outlets are those of
    :class:`AortaWorkflowSimulateFlowFSIBase`, where the calibration counts
    the lattice compliance with the wall's.  The lumen surface is that of the
    FSI mesh, whose wall vertices are the wall's inner points.  The lattice
    extends ``margin_mm`` outside it, into which the wall may move.

    The coupling relaxation is ``1 / (1 + g)`` with ``g`` the wall over the
    lattice compliance (see :class:`WarpFluidStructureLB`).
    """

    _DEFAULT_DT_S = 0.0025

    #: Interface quasi-Newton settings of :class:`WarpFluidStructureLB`
    #: besides the relaxation, those of
    #: :attr:`AortaWorkflowSimulateFlowFSINS.COUPLING`.
    COUPLING: ClassVar[dict[str, Any]] = {
        "reuse": 2,
        "tolerance": 1e-3,
        "absolute_tolerance": 1e-8,
        "max_iterations": 20,
    }
    SETTINGS: ClassVar[tuple[str, ...]] = (
        *AortaWorkflowSimulateFlow3DLB.SETTINGS,
        "geometry_spacing_mm",
        "element_size_mm",
        "collar_mm",
        "margin_mm",
    )
    #: Keys of a given mesh (:meth:`AortaProcessGeometry.fsi_mesh`).
    MESH_KEYS: ClassVar[tuple[str, ...]] = (
        "points_mm",
        "boundary_faces",
        "boundary_regions",
        *AortaWorkflowSimulateFlowFSIBase.WALL_MESH_KEYS,
    )
    STEP_KEYS: ClassVar[dict[str, tuple[str, Any]]] = {
        **AortaWorkflowSimulateFlow3DLB.STEP_KEYS,
        **AortaWorkflowSimulateFlowFSIBase.COUPLING_STEP_KEYS,
        "lattice_seconds": ("lattice_seconds", np.float64),
        "wall_seconds": ("wall_seconds", np.float64),
    }

    def __init__(
        self,
        flow_parameters: Optional[AortaFlowParameters] = None,
        log_level: int | str = logging.INFO,
    ) -> None:
        """Initialize the workflow; see :class:`AortaWorkflowSimulateFlow3DLB`."""
        super().__init__(flow_parameters=flow_parameters, log_level=log_level)
        self.geometry_spacing_mm = 1.25
        self.margin_mm = 2.0

    def set_geometry_spacing_mm(self, geometry_spacing_mm: float) -> None:
        """Set the grid spacing of the prepared geometry.

        It sets the size of the lumen surface's triangles and of the wall's
        elements; the lattice spacing is :meth:`set_spacing_mm`.

        Args:
            geometry_spacing_mm: Spacing in millimetres. Default: 1.25

        Raises:
            ValueError: If it is not positive.
        """
        if not geometry_spacing_mm > 0:
            raise ValueError(
                f"geometry_spacing_mm must be > 0, got {geometry_spacing_mm}"
            )
        self.geometry_spacing_mm = geometry_spacing_mm

    def set_margin_mm(self, margin_mm: float) -> None:
        """Set how far outside the lumen surface the lattice extends.

        A run stops with an error if the wall moves farther.

        Args:
            margin_mm: Margin in millimetres. Default: 2.0

        Raises:
            ValueError: If it is not positive.
        """
        if not margin_mm > 0:
            raise ValueError(f"margin_mm must be > 0, got {margin_mm}")
        self.margin_mm = margin_mm

    # ─────────────────────────── Main workflow ─────────────────────────────

    def process(
        self,
        labelmap_image: Optional[itk.Image] = None,
        *,
        inflow_m3_s: np.ndarray,
        inflow_interval_s: float,
        geometry: Optional[Mapping[str, Any]] = None,
        mesh: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Simulate coupled lattice flow and wall motion in an aorta.

        Args:
            labelmap_image: Labelmap holding the aorta and, optionally, its
                branches; prepared by :meth:`AortaProcessGeometry.prepare` at
                *geometry_spacing_mm* with the wall thickness to mesh (see
                :class:`AortaWorkflowSimulateFlowFSIBase`).  Give this or
                *geometry*.
            inflow_m3_s: Mean inflow of each interval of a periodic series,
                for example from :meth:`AortaProcessFlow.lv_inflow`.
            inflow_interval_s: Duration of each inflow interval in seconds.
            geometry: A :meth:`AortaProcessGeometry.prepare` result, used in
                place of preparing *labelmap_image*; the Young's modulus is
                scaled to its ``wall_thickness_mm``.
            mesh: Lumen and wall meshes with the keys :attr:`MESH_KEYS` of
                :meth:`AortaProcessGeometry.fsi_mesh`, used in place of
                meshing the geometry.  Every lumen point on a wall triangle
                (region 0) must be a wall point.

        Returns:
            ``dict`` with the keys of
            :meth:`AortaWorkflowSimulateFlow3DLB.process`, where
            ``'lattice'`` also holds the wall mesh keys and the lattice holds
            every node that may be fluid.  Added:

            - ``'series'`` - (T,) the coupling statistics and lumen volume of
              :meth:`AortaWorkflowSimulateFlowFSINS.process`, and the
              wall-clock seconds ``'lattice_seconds'`` and ``'wall_seconds'``
              of the blood and the wall (:meth:`WarpFluidStructureLB.step`).
            - ``'frames'`` - (F, surface points, 3)
              ``'wall_displacement_m'`` of the lumen surface and (F, nodes)
              ``'fluid_nodes'``, whether each lattice node is fluid; the
              pressure is NaN and the velocity zero at the others.
            - ``'run'`` - the wall settings, the reference pressure, the
              coupling settings and the lattice, wall and total compliances.
            - ``'summary'`` - the 3D summary, with the speed percentile over
              fluid nodes only, plus the wall and coupling metrics of
              :meth:`AortaWorkflowSimulateFlowFSIBase._wall_summary`.

        Raises:
            ValueError: As :meth:`AortaWorkflowSimulateFlowFSINS.process`
                does, or if the lattice exceeds the memory limit.
            RuntimeError: If the solver or a coupled step diverges, if the
                wall moves beyond the margin, or if the static wall solve of
                the compliance does not converge.
        """
        spacing_mm = self.geometry_spacing_mm
        return self._simulate(
            labelmap_image,
            self.aorta_label_ids,
            self.branch_label_ids,
            inflow_m3_s=inflow_m3_s,
            inflow_interval_s=inflow_interval_s,
            geometry=geometry,
            beats=self.beats,
            dt_s=self.dt_s,
            frame_interval_s=self.frame_interval_s,
            calibrate_outlets=self.calibrate_outlets,
            prepare_options={
                "spacing_mm": spacing_mm,
                "wall_thickness_mm": self._wall_thickness_mm(spacing_mm),
            },
            domain_options={
                "mesh": mesh,
                "element_size_mm": self.element_size_mm,
                "collar_mm": self.collar_mm,
            },
            solver_options={},
        )

    # ─────────────────────────── Model hooks ───────────────────────────────

    def _prepare_domain(
        self,
        geometry: Mapping[str, Any],
        *,
        mesh: Optional[Mapping[str, Any]] = None,
        element_size_mm: float = 2.0,
        **mesh_options: Any,
    ) -> dict[str, Any]:
        """Return the FSI mesh's lumen surface and wall; the lattice comes later."""
        if mesh is None:
            mesh = self._mesh(geometry, element_size_mm, **mesh_options)
        missing = [key for key in self.MESH_KEYS if key not in mesh]
        if missing:
            raise ValueError(f"The mesh lacks {missing}; it needs {self.MESH_KEYS}")
        regions = np.asarray(mesh["boundary_regions"])
        absent = [
            name
            for name, port in geometry["ports"].items()
            if port["label_id"] not in regions
        ]
        if absent:
            raise ValueError(f"The mesh has no boundary region of ports {absent}")
        used, faces = np.unique(np.asarray(mesh["boundary_faces"]), return_inverse=True)
        return {
            "surface_points_mm": np.asarray(mesh["points_mm"], dtype=np.float64)[used],
            "surface_faces": faces.reshape(-1, 3),
            "surface_regions": regions,
            **{key: mesh[key] for key in self.WALL_MESH_KEYS},
            "nonconforming_faces": mesh.get("nonconforming_faces"),
        }

    def _build_stepper(
        self,
        geometry: Mapping[str, Any],
        domain: Any,
        outlets: Sequence[str],
        inflow: tuple[np.ndarray, float],
        *,
        dt_s: float,
        calibrate_outlets: bool,
        **options: Any,
    ) -> tuple[Any, AortaFlowParameters, dict[str, Any]]:
        """Build the wall, measure its compliance, calibrate and couple.

        Also adds the lattice to *domain*.
        """
        given = self.flow_parameters
        wall, wall_run = self._build_wall(geometry, domain)
        solver: Optional[WarpFlowLB] = None
        try:
            wall_compliance = self._wall_compliance(
                wall,
                domain["surface_points_mm"] * 1e-3,
                domain["surface_faces"],
                domain["surface_regions"],
                (
                    given.diastolic_pressure_mmhg * ProcessFlowBoundaries.MMHG_PA,
                    given.systolic_pressure_mmhg * ProcessFlowBoundaries.MMHG_PA,
                ),
            )
            lattice_compliance = self.lattice_compliance_m3_pa(
                domain, dt_s, given.density_kg_m3
            )
            flow_parameters = self._calibrate(
                *inflow,
                dt_s,
                calibrate_outlets,
                wall_compliance_m3_pa=wall_compliance + lattice_compliance,
                substeps=self.lattice_substeps(dt_s),
            )
            solver = self._lattice(
                domain,
                geometry["ports"],
                outlets,
                flow_parameters,
                dt_s,
                margin_m=self.margin_mm * 1e-3,
            )
            coupling = {
                "relaxation": 1.0 / (1.0 + wall_compliance / lattice_compliance),
                **self.COUPLING,
            }
            coupled = WarpFluidStructureLB(
                solver,
                wall,
                reference_pressure=flow_parameters.initial_pressure_pa,
                **coupling,
            )
        except BaseException:
            wall.close()
            if solver is not None:
                solver.close()
            raise
        run: dict[str, Any] = {
            "geometry_spacing_mm": self._geometry_spacing_mm(geometry),
            "margin_mm": self.margin_mm,
            "reference_pressure_mmhg": flow_parameters.initial_pressure_pa
            / ProcessFlowBoundaries.MMHG_PA,
            "coupling": coupling,
            **wall_run,
            "total_compliance_m3_pa": flow_parameters.total_compliance_m3_pa
            + wall_compliance
            + lattice_compliance,
            "wall_compliance_m3_pa": wall_compliance,
            "lattice_compliance_m3_pa": lattice_compliance,
        }
        return coupled, flow_parameters, run

    def _frame_extras(self, stepper: Any) -> dict[str, np.ndarray]:
        """Return the wall displacement of the lumen surface and fluid nodes."""
        coupled: WarpFluidStructureLB = stepper
        displacement = np.zeros_like(coupled.fluid.surface_points)
        displacement[coupled.vertices] = coupled.wall.displacement()[coupled.interface]
        return {
            "wall_displacement_m": displacement,
            "fluid_nodes": coupled.fluid.fluid_nodes(),
        }

    def _step_message(self, step: Mapping[str, Any]) -> str:
        """Return the wall, coupling and lattice statistics of a step."""
        lattice = AortaWorkflowSimulateFlow3DLB._step_message(self, step)
        return f"{super()._step_message(step)} {lattice}"

    # ─────────────────────────── Summary ───────────────────────────────────

    def _summarize(
        self, result: Mapping[str, Any], near_outlet: np.ndarray
    ) -> dict[str, Any]:
        """Return the metrics of the last simulated beat (see :meth:`process`)."""
        summary = super()._summarize(result, near_outlet)
        frames = result["frames"]
        speed = np.linalg.norm(np.asarray(frames["velocity_m_s"]), axis=2)
        summary["speed_99_9_percentile_m_s"] = float(
            np.percentile(speed[np.asarray(frames["fluid_nodes"])], 99.9)
        )
        lattice = result["lattice"]
        summary.update(
            self._wall_summary(
                result,
                lattice["surface_points_mm"],
                lattice["surface_faces"],
                lattice["surface_regions"],
                frames["wall_displacement_m"],
            )
        )
        return summary
