"""Workflow for 3D Navier-Stokes (NS) blood flow in an aorta with a moving wall.

The workflow prepares an aorta labelmap with :class:`AortaProcessGeometry`
(or takes a prepared geometry), meshes the lumen and a wall shell around it
together with netgen (:meth:`AortaProcessGeometry.fsi_mesh`) and couples the
flow model of :class:`AortaWorkflowSimulateFlow3DNS` to a quasi-static
Neo-Hookean wall with :class:`WarpFluidStructureNS` (fluid-structure
interaction, FSI), the model of
``experiments/BloodFlow-3D-FSI-Simpleware-Warp``: the wall is prestressed so
that the imaged lumen is its shape at the outlets' initial pressure,
clamped in a collar around every port and tethered on its outer surface,
and every time step iterates the blood and the wall to agreement with an
interface quasi-Newton method.

The solver needs a CUDA GPU and NVIDIA cuDSS
(:meth:`monai_physio.WarpCuDssFactor.find_library`).

Typical usage::

    import itk
    from monai_physio import SegmentNVSegmentCTMRI
    from monai_physio.aorta import (
        AortaFlowParameters,
        AortaProcessFlow,
        AortaVisualizeFlowNS,
        AortaWorkflowSimulateFlowFSINS,
    )

    # Label ids of the segmenter that wrote the labelmaps.
    taxonomy = SegmentNVSegmentCTMRI().taxonomy
    # The patient's measured blood pressure, an input of the simulation.
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=124.0, diastolic_pressure_mmhg=82.0
    )
    # The generator reads one frame at a time: a long series of labelmaps
    # may not fit in memory.
    lv_volume_ml = AortaProcessFlow.lv_volumes_ml(
        (itk.imread(f) for f in frame_files), [taxonomy.label_id("ventricle_left")]
    )
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_ml, flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlowFSINS(flow_parameters)
    result = workflow.process(
        itk.imread("labelmap.mha"),
        aorta_label_ids=(taxonomy.label_id("aorta"),),
        branch_label_ids={
            "BCT": taxonomy.label_id("brachiocephalic_trunk"),
            "LCCA": taxonomy.label_id("common_carotid_artery_left"),
            "LSA": taxonomy.label_id("subclavian_artery_left"),
        },
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    visualize = AortaVisualizeFlowNS()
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
from ..warp_flow_ns import WarpFlowNS
from ..warp_fluid_structure_ns import WarpFluidStructureNS
from .flow_parameters import AortaFlowParameters
from .workflow_simulate_flow_3d_ns import AortaWorkflowSimulateFlow3DNS
from .workflow_simulate_flow_fsi_base import AortaWorkflowSimulateFlowFSIBase


class AortaWorkflowSimulateFlowFSINS(
    AortaWorkflowSimulateFlowFSIBase, AortaWorkflowSimulateFlow3DNS
):
    """Simulate 3D blood flow in an aorta whose wall moves with the blood.

    The blood model, its inflow, outlets and summary are those of
    :class:`AortaWorkflowSimulateFlow3DNS`; this class adds the wall.
    ``flow_parameters`` also supplies the wall's Young's modulus, Poisson
    ratio, thickness and tether stiffness.  The wall, its compliance and the
    calibration of the outlets are those of
    :class:`AortaWorkflowSimulateFlowFSIBase`.
    """

    _DEFAULT_DT_S = 0.0025

    def __init__(
        self,
        flow_parameters: Optional[AortaFlowParameters] = None,
        log_level: int | str = logging.INFO,
    ) -> None:
        """Initialize the workflow; see :class:`AortaWorkflowSimulateFlowBase`."""
        super().__init__(flow_parameters=flow_parameters, log_level=log_level)
        self.spacing_mm = 1.25

    def set_spacing_mm(self, spacing_mm: float) -> None:
        """Set the grid spacing of the prepared geometry.

        It sets the mesh size; the run time grows about as its inverse cube.

        Args:
            spacing_mm: Spacing in millimeters. Default: 1.25

        Raises:
            ValueError: If it is not positive.
        """
        if not spacing_mm > 0:
            raise ValueError(f"spacing_mm must be > 0, got {spacing_mm}")
        self.spacing_mm = spacing_mm

    #: Interface quasi-Newton settings of :class:`WarpFluidStructureNS`,
    #: those of ``experiments/BloodFlow-3D-FSI-Simpleware-Warp`` except a
    #: looser absolute tolerance, since float32 blood solves hold the
    #: interface residual above the experiment's 1 nm.
    COUPLING: ClassVar[dict[str, Any]] = {
        "relaxation": 0.1,
        "reuse": 2,
        "tolerance": 1e-3,
        "absolute_tolerance": 1e-8,
        "max_iterations": 20,
    }
    GEOMETRY_SPACING: ClassVar[str] = "spacing_mm"
    SETTINGS: ClassVar[tuple[str, ...]] = (
        *AortaWorkflowSimulateFlow3DNS.SETTINGS,
        "spacing_mm",
        "collar_mm",
    )
    MESH_KEYS: ClassVar[tuple[str, ...]] = (
        *AortaWorkflowSimulateFlow3DNS.MESH_KEYS,
        *AortaWorkflowSimulateFlowFSIBase.WALL_MESH_KEYS,
    )
    #: ``gmres_iterations`` and ``residual`` are those of the step's last
    #: blood solve; ``total_gmres_iterations`` sums every blood solve.
    STEP_KEYS: ClassVar[dict[str, tuple[str, Any]]] = {
        **AortaWorkflowSimulateFlow3DNS.STEP_KEYS,
        "total_gmres_iterations": ("gmres_iterations", np.int64),
        **AortaWorkflowSimulateFlowFSIBase.COUPLING_STEP_KEYS,
    }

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
        """Simulate coupled flow and wall motion in an aorta.

        Args:
            labelmap_image: Labelmap holding the aorta and, optionally, its
                branches; prepared by :meth:`AortaProcessGeometry.prepare` at
                *spacing_mm* with the wall thickness to mesh (see *Wall*
                above).  Give this or *geometry*.
            inflow_m3_s: Mean inflow of each interval of a periodic series,
                for example from :meth:`AortaProcessFlow.lv_inflow`.
            inflow_interval_s: Duration of each inflow interval in seconds.
            geometry: A :meth:`AortaProcessGeometry.prepare` result, used in
                place of preparing *labelmap_image*; its spacing replaces
                *spacing_mm*, and the Young's modulus is scaled to its
                ``wall_thickness_mm``.
            mesh: Lumen and wall meshes with the keys of
                :meth:`AortaProcessGeometry.fsi_mesh`, used in place of
                meshing the geometry: the lumen keys of
                :meth:`AortaWorkflowSimulateFlow3DNS.process` plus
                ``"wall_points_mm"``, ``"wall_tetrahedra"``,
                ``"wall_clamped"`` and ``"wall_tether_faces"``.  Every lumen
                point on a wall triangle (region 0) must be a wall point.

        Returns:
            ``dict`` with the keys of
            :meth:`AortaWorkflowSimulateFlow3DNS.process`, where ``'mesh'``
            holds the lumen and wall meshes (millimetres), the velocity is at
            the P2 nodes of the lumen mesh as given, every field belongs to
            the mesh moved by the frame's displacement, and
            ``'gmres_iterations'`` and ``'residual'`` are those of the last
            blood solve of each step.  Added:

            - ``'series'`` - (T,) ``'total_gmres_iterations'``,
              ``'coupling_iterations'``, ``'converged'``,
              ``'coupling_residual'``, ``'coupling_residual_m'``,
              ``'wall_iterations'``, ``'wall_residual'`` and
              ``'wall_tangent_updates'``, the
              coupling statistics of every step
              (:meth:`WarpFluidStructureNS.step`);
              ``'max_displacement_m'`` and ``'mean_displacement_m'``, the
              largest and mean interface displacement; ``'volume_m3'`` and
              ``'volume_rate_m3_s'``, the lumen volume and its rate of
              change.
            - ``'frames'`` - (F, points, 3) ``'displacement_m'`` of the lumen
              mesh points (the wall's on the wall, its harmonic extension
              inside).
            - ``'summary'`` - the 3D summary plus the total, wall and outlet
              compliances, the wall's metrics over the last beat (peak
              displacement and outward normal displacement in mm, lumen
              volume and mean diameter strain in percent, the lumen's
              compliance fitted to the root pressure, the distensibility
              and the Bramwell-Hill pulse-wave speed) and the coupling
              statistics of the whole run (``max_coupling_residual`` relative
              to the step's interface motion, ``max_coupling_residual_m`` the
              RMS residual in metres, ``max_wall_residual`` the largest
              relative residual of a step's last wall solve).  ``max_net_port_flow_relative``
              counts the lumen volume change as outflow.

        Raises:
            ValueError: If not exactly one of *labelmap_image* and *geometry*
                is given, if *beats* is below two, if *frame_interval_s* is
                longer than a beat, if *dt_s* or the inflow series does not
                fit the heart rate (see ``_check_timing``), if *mesh* lacks a
                key or a port, if the input pressures do not satisfy ``0 < diastolic < systolic``,
                if the inflow has no ejection, if an outlet has no flow
                fraction, or if no outlet resistance and compliance give the
                input pressures, as when the wall alone is too compliant.
            RuntimeError: If a linear solve or a coupled step diverges, or if
                the static wall solve of the compliance does not converge.
        """
        aorta_label_ids = self.aorta_label_ids
        branch_label_ids = self.branch_label_ids
        beats = self.beats
        dt_s = self.dt_s
        calibrate_outlets = self.calibrate_outlets
        element_size_mm = self.element_size_mm
        precision = self.precision
        frame_interval_s = self.frame_interval_s
        spacing_mm = self.spacing_mm
        collar_mm = self.collar_mm
        wall_thickness_mm = self._wall_thickness_mm(spacing_mm)
        return self._simulate(
            labelmap_image,
            aorta_label_ids,
            branch_label_ids,
            inflow_m3_s=inflow_m3_s,
            inflow_interval_s=inflow_interval_s,
            geometry=geometry,
            beats=beats,
            dt_s=dt_s,
            frame_interval_s=frame_interval_s,
            calibrate_outlets=calibrate_outlets,
            prepare_options={
                "spacing_mm": spacing_mm,
                "wall_thickness_mm": wall_thickness_mm,
            },
            domain_options={
                "mesh": mesh,
                "element_size_mm": element_size_mm,
                "collar_mm": collar_mm,
            },
            solver_options={"precision": precision},
        )

    # ─────────────────────────── Model hooks ───────────────────────────────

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

        *options* holds the blood solver ``precision``.
        """
        mesh = domain
        given = self.flow_parameters
        wall, wall_run = self._build_wall(geometry, mesh)
        solver: Optional[WarpFlowNS] = None
        try:
            wall_compliance = self._wall_compliance(
                wall,
                np.asarray(mesh["points_mm"]) * 1e-3,
                mesh["boundary_faces"],
                mesh["boundary_regions"],
                (
                    given.diastolic_pressure_mmhg * ProcessFlowBoundaries.MMHG_PA,
                    given.systolic_pressure_mmhg * ProcessFlowBoundaries.MMHG_PA,
                ),
            )
            flow_parameters = self._calibrate(
                *inflow, dt_s, calibrate_outlets, wall_compliance_m3_pa=wall_compliance
            )
            solver = self._navier_stokes(
                mesh,
                geometry["ports"],
                outlets,
                flow_parameters,
                dt_s,
                options["precision"],
            )
            coupled = WarpFluidStructureNS(
                solver,
                wall,
                mesh["boundary_regions"],
                reference_pressure=flow_parameters.initial_pressure_pa,
                **self.COUPLING,
            )
        except BaseException:
            wall.close()
            if solver is not None:
                solver.close()
            raise
        run: dict[str, Any] = {
            "spacing_mm": self._geometry_spacing_mm(geometry),
            "reference_pressure_mmhg": flow_parameters.initial_pressure_pa
            / ProcessFlowBoundaries.MMHG_PA,
            "coupling": dict(self.COUPLING),
            **wall_run,
            "total_compliance_m3_pa": flow_parameters.total_compliance_m3_pa
            + wall_compliance,
            "wall_compliance_m3_pa": wall_compliance,
        }
        return coupled, flow_parameters, run

    def _frame_extras(self, stepper: Any) -> dict[str, np.ndarray]:
        """Return the frame's displacement of the lumen mesh points."""
        return {"displacement_m": stepper.mesh_displacement.copy()}

    def _step_message(self, step: Mapping[str, Any]) -> str:
        """Return the wall, coupling and last blood solve statistics of a step."""
        return f"{super()._step_message(step)} GMRES={step['gmres_iterations']}"

    # ─────────────────────────── Summary ───────────────────────────────────

    def _summarize(
        self, result: Mapping[str, Any], near_outlet: np.ndarray
    ) -> dict[str, Any]:
        """Return the metrics of the last simulated beat (see :meth:`process`)."""
        summary = super()._summarize(result, near_outlet)
        mesh = result["mesh"]
        summary.update(
            self._wall_summary(
                result,
                mesh["points_mm"],
                mesh["boundary_faces"],
                mesh["boundary_regions"],
                result["frames"]["displacement_m"],
            )
        )
        return summary
