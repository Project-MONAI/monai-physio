"""Workflow for 3D rigid-wall lattice-Boltzmann (LB) blood flow in an aorta.

The workflow prepares an aorta labelmap with :class:`AortaProcessGeometry`
(or takes a prepared geometry) and solves weakly compressible blood flow in
its closed lumen surface with :class:`WarpFlowLB`: a D3Q19 lattice of the
fluid voxels of an axis-aligned grid, a blunt inlet profile carrying the
given inflow through the root, and at every outlet the three-element
Windkessel :meth:`AortaProcessFlow.windkessels` builds for that outlet's
share, advanced every lattice step.  As in
:class:`AortaWorkflowSimulateFlow3DNS` the flow split is computed and the
wall does not move; the results have the same series and summary, so
:class:`AortaVisualizeFlow` plots either.

The lattice is weakly compressible: its blood stores ``V / (rho c^2)`` per
pascal (``V`` the lumen volume, ``c`` the artificial sound speed), which acts
like an elastic wall in front of the outlets, so the outlet calibration
counts it as wall compliance and the outlets keep the rest. The calibration
also steps the outlets every lattice step, with the inflow ramped over the
lattice steps of each time step, as the solver does, so the fit does not
depend on the series interval.

The solver needs a CUDA GPU.

Typical usage::

    import itk
    from monai_physio import SegmentNVSegmentCTMRI
    from monai_physio.aorta import (
        AortaFlowParameters,
        AortaProcessFlow,
        AortaVisualizeFlowLB,
        AortaWorkflowSimulateFlow3DLB,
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
    workflow = AortaWorkflowSimulateFlow3DLB(flow_parameters)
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
from typing import Any, ClassVar, Optional, cast

import itk
import numpy as np

from ..warp_flow_base import WarpFlowBase
from ..warp_flow_lb import WarpFlowLB
from .flow_parameters import AortaFlowParameters
from .workflow_simulate_flow_3d_base import AortaWorkflowSimulateFlow3DBase


class AortaWorkflowSimulateFlow3DLB(AortaWorkflowSimulateFlow3DBase):
    """Simulate rigid-wall 3D lattice-Boltzmann blood flow in an aorta.

    The inputs, outlet calibration, beats, outlets, steppers and I/O
    contract are those of :class:`AortaWorkflowSimulateFlow3DBase`; the
    solver is :class:`WarpFlowLB` on a lattice of the lumen surface, kept in
    the result as ``'lattice'``.  ``dt_s`` is the interval of the series and
    of the inflow samples; each holds many lattice steps, every one of which
    advances the outlets.  The mesh settings of the base class
    (``set_element_size_mm``, ``set_precision``) do not apply.
    :meth:`AortaVisualizeFlowLB.save_flow_usd` writes the result as an
    OpenUSD file.
    """

    _DEFAULT_DT_S = 0.001

    DOMAIN_KEY: ClassVar[str] = "lattice"
    SETTINGS: ClassVar[tuple[str, ...]] = (
        "beats",
        "dt_s",
        "frame_interval_s",
        "spacing_mm",
        "sound_speed_m_s",
        "smagorinsky",
    )
    #: The inlet speed rises from the wall over this fraction of the root's
    #: equivalent radius and is flat inside it.
    INLET_BLUNT_FRACTION = 0.2
    #: Series kept from every step: series key -> (step-result key, dtype).
    STEP_KEYS: ClassVar[dict[str, tuple[str, Any]]] = {
        "mach": ("mach", np.float64),
        "mass_residual": ("residual", np.float64),
    }

    def __init__(
        self,
        flow_parameters: Optional[AortaFlowParameters] = None,
        log_level: int | str = logging.INFO,
    ) -> None:
        """Initialize the workflow; see :class:`AortaWorkflowSimulateFlow3DBase`."""
        super().__init__(flow_parameters=flow_parameters, log_level=log_level)
        self.spacing_mm = 1.0
        self.sound_speed_m_s = 20.0
        self.smagorinsky = 0.1
        self.memory_limit_gb = 12.0

    def set_spacing_mm(self, spacing_mm: float) -> None:
        """Set the lattice spacing.

        Args:
            spacing_mm: Spacing in millimetres. Default: 1.0

        Raises:
            ValueError: If it is not positive.
        """
        if not spacing_mm > 0:
            raise ValueError(f"spacing_mm must be > 0, got {spacing_mm}")
        self.spacing_mm = spacing_mm

    def set_sound_speed_m_s(self, sound_speed_m_s: float) -> None:
        """Set the lattice's least artificial sound speed.

        It sets the lattice time step (:meth:`WarpFlowLB.lattice_substeps`):
        a faster sound keeps the Mach number and the lattice compliance
        small, at more lattice steps and a relaxation time nearer 1/2.

        Args:
            sound_speed_m_s: Sound speed in m/s. Default: 20.0

        Raises:
            ValueError: If it is not positive.
        """
        if not sound_speed_m_s > 0:
            raise ValueError(f"sound_speed_m_s must be > 0, got {sound_speed_m_s}")
        self.sound_speed_m_s = sound_speed_m_s

    def set_smagorinsky(self, smagorinsky: float) -> None:
        """Set the Smagorinsky constant of the eddy viscosity.

        Args:
            smagorinsky: Constant; 0 disables the eddy viscosity. Default: 0.1

        Raises:
            ValueError: If it is negative.
        """
        if not smagorinsky >= 0:
            raise ValueError(f"smagorinsky must be >= 0, got {smagorinsky}")
        self.smagorinsky = smagorinsky

    def set_memory_limit_gb(self, memory_limit_gb: float) -> None:
        """Set the largest GPU memory the lattice may take.

        Args:
            memory_limit_gb: Limit in GiB. Default: 12.0

        Raises:
            ValueError: If it is not positive.
        """
        if not memory_limit_gb > 0:
            raise ValueError(f"memory_limit_gb must be > 0, got {memory_limit_gb}")
        self.memory_limit_gb = memory_limit_gb

    # ─────────────────────────── Main workflow ─────────────────────────────

    def process(
        self,
        labelmap_image: Optional[itk.Image] = None,
        *,
        inflow_m3_s: np.ndarray,
        inflow_interval_s: float,
        geometry: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Simulate 3D flow in an aorta labelmap or a prepared geometry.

        Args:
            labelmap_image: Labelmap holding the aorta and, optionally, its
                branches; prepared by :meth:`AortaProcessGeometry.prepare`
                with its defaults.  Give this or *geometry*.
            inflow_m3_s: Mean inflow of each interval of a periodic series,
                for example from :meth:`AortaProcessFlow.lv_inflow`.
            inflow_interval_s: Duration of each inflow interval in seconds.
            geometry: A :meth:`AortaProcessGeometry.prepare` result, used in
                place of preparing *labelmap_image*.

        Returns:
            ``dict`` with the keys of
            :meth:`AortaWorkflowSimulateFlow3DNS.process`, except:

            - ``'lattice'`` (in place of ``'mesh'``) - the lumen surface the
              lattice fills, (n, 3) ``'surface_points_mm'``, (f, 3)
              ``'surface_faces'`` and (f,) ``'surface_regions'``, and the
              lattice, ``'spacing_m'``, ``'origin_m'`` and (nodes, 3)
              ``'nodes'``, the grid indices of the fluid nodes, whose points
              are ``origin_m + spacing_m * nodes``.
            - ``'series'`` holds ``'mach'`` (the largest speed over the
              lattice sound speed) and ``'mass_residual'``
              (:meth:`WarpFlowLB.step`) in place of the linear solver's.
              The root and outlet flows are means over each step, over
              which the inflow ramps linearly from the sample before.
            - ``'frames'`` hold ``'velocity_m_s'`` and ``'pressure_pa'`` at
              the fluid nodes.
            - ``'run'`` holds the lattice settings and the lattice compliance
              ``lattice_compliance_m3_pa`` counted by the calibration; the
              lattice is built within ``setup_seconds``, so
              ``domain_seconds`` is near zero.
            - ``'summary'`` ends with ``max_mach`` and
              ``max_mass_residual`` over the whole run.

        Raises:
            ValueError: If not exactly one of *labelmap_image* and *geometry*
                is given, if *beats* is below two, if *frame_interval_s* is
                longer than a beat, if *dt_s* or the inflow series does not
                fit the heart rate, if the inflow has no ejection, if an
                outlet has no flow fraction, or if the lattice exceeds the
                memory limit.
            RuntimeError: If the solver diverges.
        """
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
            domain_options={},
            solver_options={},
        )

    # ─────────────────────────── Model hooks ───────────────────────────────

    def _prepare_domain(
        self, geometry: Mapping[str, Any], **options: Any
    ) -> dict[str, Any]:
        """Return the lumen surface; :meth:`_build_stepper` adds the lattice."""
        surface = geometry["surface"]
        return {
            "surface_points_mm": np.asarray(surface.points, dtype=np.float64),
            "surface_faces": np.asarray(surface.regular_faces),
            "surface_regions": np.asarray(surface.cell_data["Region"]),
        }

    def lattice_compliance_m3_pa(
        self, domain: Mapping[str, Any], dt_s: float, density_kg_m3: float
    ) -> float:
        """Return the lattice blood's compliance ``V / (rho c^2)`` in m^3/Pa.

        ``V`` is the volume inside the lumen surface and ``c`` the lattice
        sound speed at *dt_s*.
        """
        spacing_m = self.spacing_mm * 1e-3
        sound_speed = spacing_m * self.lattice_substeps(dt_s) / (np.sqrt(3) * dt_s)
        corners = (domain["surface_points_mm"] * 1e-3)[domain["surface_faces"]]
        volume = abs(
            np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]))
            / 6
        )
        return float(volume / (density_kg_m3 * sound_speed**2))

    def lattice_substeps(self, dt_s: float) -> int:
        """Return the lattice steps per time step *dt_s*.

        See :meth:`WarpFlowLB.lattice_substeps`; the outlets advance every
        lattice step, and the outlet calibration steps them so too.
        """
        return WarpFlowLB.lattice_substeps(
            dt_s, self.spacing_mm * 1e-3, self.sound_speed_m_s
        )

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
        """Return the solver, the flow parameters and the lattice compliance.

        Also adds the lattice to *domain*.
        """
        compliance = self.lattice_compliance_m3_pa(
            domain, dt_s, self.flow_parameters.density_kg_m3
        )
        flow_parameters = self._calibrate(
            *inflow,
            dt_s,
            calibrate_outlets,
            wall_compliance_m3_pa=compliance,
            substeps=self.lattice_substeps(dt_s),
        )
        solver = self._lattice(
            domain, geometry["ports"], outlets, flow_parameters, dt_s
        )
        return solver, flow_parameters, {"lattice_compliance_m3_pa": compliance}

    def _lattice(
        self,
        domain: dict[str, Any],
        ports: Mapping[str, Mapping[str, Any]],
        outlets: Sequence[str],
        flow_parameters: AortaFlowParameters,
        dt_s: float,
        margin_m: float = 0.0,
    ) -> WarpFlowLB:
        """Return the solver of the lumen surface and add the lattice to *domain*."""
        windkessels = self.flow_tools.windkessels(flow_parameters, outlets)
        solver = WarpFlowLB(
            domain["surface_points_mm"] * 1e-3,
            domain["surface_faces"],
            domain["surface_regions"],
            inlet_region=ports["root"]["label_id"],
            outlets={ports[name]["label_id"]: windkessels[name] for name in outlets},
            dt=dt_s,
            spacing=self.spacing_mm * 1e-3,
            density=flow_parameters.density_kg_m3,
            viscosity=flow_parameters.viscosity_pa_s,
            sound_speed=self.sound_speed_m_s,
            smagorinsky=self.smagorinsky,
            blunt_fraction=self.INLET_BLUNT_FRACTION,
            memory_limit_gb=self.memory_limit_gb,
            margin=margin_m,
        )
        domain.update(
            spacing_m=solver.spacing, origin_m=solver.origin, nodes=solver.nodes
        )
        return solver

    def _root_pressure_weights(
        self,
        fluid: WarpFlowBase,
        domain: Any,
        ports: Mapping[str, Mapping[str, Any]],
    ) -> np.ndarray:
        """Return the root's link weights (:meth:`WarpFlowLB.port_weights`)."""
        return cast(WarpFlowLB, fluid).port_weights(ports["root"]["label_id"])

    def _field_points(self, fluid: WarpFlowBase) -> np.ndarray:
        """Return the fluid nodes in m."""
        return np.asarray(cast(WarpFlowLB, fluid).node_points)

    def _run_settings(
        self,
        fluid: WarpFlowBase,
        domain_options: Mapping[str, Any],
        solver_options: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the lattice spacing, sound speed, relaxation and limits."""
        solver = cast(WarpFlowLB, fluid)
        return {
            "spacing_mm": self.spacing_mm,
            "sound_speed_m_s": solver.sound_speed,
            "lattice_steps_per_step": solver.substeps,
            "tau": solver.tau,
            "smagorinsky": solver.smagorinsky,
            "memory_limit_gb": self.memory_limit_gb,
        }

    def _run_sizes(self, fluid: WarpFlowBase) -> dict[str, Any]:
        """Return the fluid node count."""
        return {"lattice_nodes": cast(WarpFlowLB, fluid).n}

    def _solver_summary(
        self, series: Mapping[str, Any], run: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Return the largest Mach number and mass residual of the run."""
        return {
            "max_mach": float(np.max(series["mach"])),
            "max_mass_residual": float(np.max(series["mass_residual"])),
        }

    def _step_message(self, step: Mapping[str, Any]) -> str:
        """Return the Mach number and mass residual of a step for the log."""
        return f"Ma={step['mach']:.3f} mass={step['residual']:.1e}"
