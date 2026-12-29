"""Shared wall of the 3D aorta blood-flow workflows with a moving wall.

:class:`AortaWorkflowSimulateFlowFSIBase` holds what the fluid-structure
interaction (FSI) workflows :class:`AortaWorkflowSimulateFlowFSINS` and
:class:`AortaWorkflowSimulateFlowFSILB` share: the prestressed Neo-Hookean
wall meshed around the lumen, its quasi-static compliance, the coupling
statistics of every step and the wall metrics of the summary. It precedes a
blood-flow workflow in a subclass's bases.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, ClassVar, Optional

import itk
import numpy as np
from scipy.spatial import cKDTree

from ..process_flow_boundaries import ProcessFlowBoundaries
from ..process_volumetric_mesh import ProcessVolumetricMesh
from ..warp_hyperelastic_wall import WarpHyperelasticWall
from .workflow_simulate_flow_3d_base import AortaWorkflowSimulateFlow3DBase


class AortaWorkflowSimulateFlowFSIBase(AortaWorkflowSimulateFlow3DBase):
    """Wall, compliance and summary of the aorta FSI workflows.

    **Wall**

    A compressible Neo-Hookean solid of the given thickness around the
    lumen, quasi-static (massless), prestressed so that the imaged geometry
    is its equilibrium at :attr:`AortaFlowParameters.initial_pressure_pa`,
    the pressure where the simulation starts (with calibrated outlets, the
    calibrated periodic pressure at the start of the beats), so the run
    starts at rest in equilibrium; clamped within ``collar_mm`` of every
    port and held by springs on its outer surface
    (:class:`WarpHyperelasticWall`).

    Netgen fills a wall shell reliably only when it is at least
    :attr:`MIN_WALL_CELLS` grid spacings thick, so a thinner wall is
    prepared that thick and its Young's modulus scaled by the physiological
    over the meshed thickness.  Keeping modulus times thickness is a
    thin-wall approximation: the Lame thick-wall solution makes the default
    1.5 mm, 1 MPa wall meshed 3.75 mm thick at 0.4 MPa about 20-35% more
    compliant for inner radii of 12-7.5 mm.  The reported wall motion,
    strain, distensibility and wave speed describe that surrogate wall.  The
    run records the thickness and modulus meshed.

    **Input pressures and wall compliance**

    As in the rigid workflows the patient's systolic and diastolic pressures
    are inputs, but here the wall stores part of each stroke itself and
    smooths the root pressure before the outlets see it.  ``process``
    therefore first measures the wall's compliance ``dV/dP`` with a
    quasi-static solve under uniform pressure, prestressed at the diastolic
    input and loaded with the systolic one, and then calibrates the outlets
    with that compliance in front of them
    (:meth:`AortaProcessFlow.calibrated` with ``wall_compliance_m3_pa``).
    The total compliance reported is the outlets' plus the wall's.  The
    lumen is somewhat more compliant in the flow than in this static,
    uniform-pressure estimate (compare the summary's
    ``lumen_compliance_m3_pa``), so the simulated pulse and systolic
    pressure come out a little low.  ``calibrate_outlets=False`` uses the
    outlet totals of ``flow_parameters`` as given.
    """

    TITLE: ClassVar[str] = "3D FSI aorta flow"
    #: Fewest grid spacings across the wall shell that netgen fills reliably.
    MIN_WALL_CELLS = 3.0
    #: Relative residual the static wall solve of the compliance must reach.
    WALL_TOLERANCE: ClassVar[float] = 1e-6
    #: Lumen and wall mesh keys of :meth:`AortaProcessGeometry.fsi_mesh`
    #: that the wall needs.
    WALL_MESH_KEYS: ClassVar[tuple[str, ...]] = (
        "wall_points_mm",
        "wall_tetrahedra",
        "wall_clamped",
        "wall_tether_faces",
    )
    #: Coupling statistics kept from every step (see
    #: :meth:`WarpFluidStructureNS.step`).
    COUPLING_STEP_KEYS: ClassVar[dict[str, tuple[str, Any]]] = {
        "converged": ("converged", bool),
        **{
            key: (key, np.int64)
            for key in (
                "coupling_iterations",
                "wall_iterations",
                "wall_tangent_updates",
            )
        },
        **{
            key: (key, np.float64)
            for key in (
                "coupling_residual",
                "coupling_residual_m",
                "wall_residual",
                "max_displacement_m",
                "mean_displacement_m",
                "volume_m3",
                "volume_rate_m3_s",
            )
        },
    }
    LOG_STEPS: ClassVar[int] = 20
    #: Setting that is the grid spacing of the prepared geometry.
    GEOMETRY_SPACING: ClassVar[str] = "geometry_spacing_mm"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the workflow; see :class:`AortaWorkflowSimulateFlowBase`."""
        super().__init__(*args, **kwargs)
        self.collar_mm = 2.0

    def set_collar_mm(self, collar_mm: float) -> None:
        """Clamp wall points this close to a port.

        Args:
            collar_mm: Distance in millimeters. Default: 2.0

        Raises:
            ValueError: If it is negative.
        """
        if collar_mm < 0:
            raise ValueError(f"collar_mm must be >= 0, got {collar_mm}")
        self.collar_mm = collar_mm

    def _wall_thickness_mm(self, spacing_mm: float) -> float:
        """Return the wall thickness to prepare on a grid of *spacing_mm*."""
        return max(
            self.flow_parameters.wall_thickness_mm, self.MIN_WALL_CELLS * spacing_mm
        )

    def _geometry_spacing_mm(self, geometry: Mapping[str, Any]) -> float:
        """Return the grid spacing that *geometry* was prepared at.

        A geometry read from a USD file has no labelmap; the setting, which is
        from the same file, then holds the spacing.
        """
        labelmap = geometry.get("labelmap")
        if labelmap is None:
            return float(getattr(self, self.GEOMETRY_SPACING))
        return float(labelmap.GetSpacing()[0])

    def _simulate(
        self, labelmap_image: Optional[itk.Image], *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        """Run the workflow, and record the spacing of the geometry it used."""
        result = super()._simulate(labelmap_image, *args, **kwargs)
        name = self.GEOMETRY_SPACING
        result["settings"][name] = result["run"][name]
        return result

    def _mesh(
        self, geometry: Mapping[str, Any], element_size_mm: float, **options: Any
    ) -> dict[str, Any]:
        """Mesh the lumen and wall (:meth:`AortaProcessGeometry.fsi_mesh`)."""
        return self._geometry_tools.fsi_mesh(geometry, element_size_mm, **options)

    def _build_wall(
        self, geometry: Mapping[str, Any], mesh: Mapping[str, Any]
    ) -> tuple[WarpHyperelasticWall, dict[str, Any]]:
        """Return the wall of *mesh* and its run entries.

        The Young's modulus is scaled to the meshed thickness (see *Wall*).
        """
        given = self.flow_parameters
        # The wall compliance is measured between the input pressures.
        self.flow_tools.check_input_pressures(given)
        thickness_mm = float(geometry["wall_thickness_mm"])
        young_modulus_pa = (
            given.young_modulus_pa * given.wall_thickness_mm / thickness_mm
        )
        if thickness_mm != given.wall_thickness_mm:
            self.log_info(
                "Meshing the %.3g mm wall %.3g mm thick with Young's modulus "
                "%.3g Pa, keeping modulus x thickness",
                given.wall_thickness_mm,
                thickness_mm,
                young_modulus_pa,
            )
        wall = WarpHyperelasticWall(
            np.asarray(mesh["wall_points_mm"]) * 1e-3,
            mesh["wall_tetrahedra"],
            mesh["wall_clamped"],
            young_modulus=young_modulus_pa,
            poisson_ratio=given.poisson_ratio,
            tether_faces=mesh["wall_tether_faces"],
            tether_stiffness=given.tether_stiffness_pa_m,
        )
        run = {
            "wall_thickness_mm": given.wall_thickness_mm,
            "meshed_wall_thickness_mm": thickness_mm,
            "meshed_young_modulus_pa": young_modulus_pa,
            "wall_nodes": len(wall.dof_points),
            "wall_tetrahedra": len(wall.tetrahedra),
            "wall_clamped_points": int(np.sum(mesh["wall_clamped"])),
            "nonconforming_faces": mesh.get("nonconforming_faces"),
        }
        return wall, run

    def _wall_compliance(
        self,
        wall: WarpHyperelasticWall,
        points_m: np.ndarray,
        faces: np.ndarray,
        regions: np.ndarray,
        pressures_pa: tuple[float, float],
    ) -> float:
        """Return the lumen's dV/dP in m^3/Pa from a quasi-static wall solve.

        The wall is prestressed to the first pressure, so that the imaged
        lumen is its shape there, and solved under the second, uniform over
        the lumen's wall faces; the compliance is the secant between the
        two.  The ports do not move.
        """
        started = time.perf_counter()
        low_pa, high_pa = pressures_pa
        lumen_wall = faces[regions == 0]
        moving = np.unique(lumen_wall)
        distance, to_wall = cKDTree(wall.points).query(points_m[moving])
        if np.max(distance) > 1e-9:
            raise ValueError("Lumen wall points are not wall points")
        index = np.zeros(len(points_m), dtype=np.int64)
        index[moving] = to_wall
        wall_faces = index[lumen_wall]
        wall.prestress(wall.pressure_load(wall_faces, low_pa))
        solve = wall.solve(
            wall.pressure_load(wall_faces, high_pa), tolerance=self.WALL_TOLERANCE
        )
        if solve["residual"] > self.WALL_TOLERANCE:
            raise RuntimeError(
                "The static wall solve for the compliance did not converge: "
                f"relative residual {solve['residual']:.3g} after "
                f"{solve['iterations']} iterations"
            )
        moved = points_m.copy()
        moved[moving] += wall.displacement()[to_wall]
        volumes = [
            ProcessVolumetricMesh.enclosed_volume(points_m, faces),
            ProcessVolumetricMesh.enclosed_volume(moved, faces),
        ]
        change_m3 = volumes[1] - volumes[0]
        compliance = change_m3 / (high_pa - low_pa)
        self.log_info(
            "Wall compliance %.4g m^3/Pa: lumen volume %.2f mL grows %.3f mL "
            "from %.1f to %.1f mmHg, displacement up to %.3f mm; %d Newton "
            "iterations, %.1f s",
            compliance,
            volumes[0] * 1e6,
            change_m3 * 1e6,
            low_pa / ProcessFlowBoundaries.MMHG_PA,
            high_pa / ProcessFlowBoundaries.MMHG_PA,
            float(np.linalg.norm(wall.displacement()[to_wall], axis=1).max()) * 1e3,
            solve["iterations"],
            time.perf_counter() - started,
        )
        return float(compliance)

    def _step_message(self, step: Mapping[str, Any]) -> str:
        """Return the wall motion and coupling statistics of a step."""
        return (
            f"wall={step['max_displacement_m'] * 1e3:.3f} mm "
            f"coupling={step['coupling_iterations']}"
            f"{'' if step['converged'] else ' (not converged)'} "
            f"r={step['coupling_residual']:.1e}"
        )

    def _wall_summary(
        self,
        result: Mapping[str, Any],
        points_mm: np.ndarray,
        faces: np.ndarray,
        regions: np.ndarray,
        displacement_m: np.ndarray,
    ) -> dict[str, Any]:
        """Return the wall and coupling metrics of the summary.

        ``max_net_port_flow_relative`` counts the lumen volume change as
        outflow. The wall metrics are over the last beat: the peak
        displacement and outward normal displacement in mm (of the lumen
        surface *points_mm*, whose wall triangles are *faces* of region 0,
        moved by the frames' *displacement_m*), the lumen volume and mean
        diameter strain in percent, the lumen's compliance fitted to the root
        pressure, the distensibility and the Bramwell-Hill pulse-wave speed.
        The coupling statistics are of the whole run:
        ``max_coupling_residual`` is relative to the step's interface motion,
        ``max_coupling_residual_m`` the RMS residual in metres and
        ``max_wall_residual`` the largest relative residual of a step's last
        wall solve. ``unconverged_coupling_steps`` counts the steps whose
        interface or last wall solve did not converge.
        """
        flow_parameters = result["flow_parameters"]
        series = result["series"]
        last = self._last_beat(series["times_s"], 60.0 / flow_parameters.heart_rate_bpm)
        inflow = np.asarray(series["inlet_flow_m3_s"])
        outflow = sum(np.asarray(v) for v in series["outlet_flow_m3_s"].values())
        net = (
            np.asarray(series["root_flow_m3_s"])
            - outflow
            - np.asarray(series["volume_rate_m3_s"])
        )

        # Outward displacement of the lumen's wall points, on their normals.
        points = np.asarray(points_mm)
        wall_faces = np.asarray(faces)[np.asarray(regions) == 0]
        corners = points[wall_faces]
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals = np.zeros_like(points)
        for k in range(3):
            np.add.at(normals, wall_faces[:, k], area)
        moving = np.unique(wall_faces)
        normals = normals[moving] / np.linalg.norm(normals[moving], axis=1)[:, None]
        displacement = np.asarray(displacement_m)[:, moving]
        outward = np.einsum("fpk,pk->fp", displacement, normals)

        volume = np.asarray(series["volume_m3"])[last]
        root = np.asarray(series["root_pressure_pa"])[last]
        # Lumen compliance: least-squares slope of volume against root pressure.
        lumen_compliance = float(np.polyfit(root, volume, 1)[0])
        distensibility_pa = lumen_compliance / float(volume.mean())
        coupling = np.asarray(series["coupling_iterations"])
        converged = np.asarray(series["converged"], dtype=bool)
        run = result["run"]
        return {
            "max_net_port_flow_relative": float(
                np.abs(net[last]).max() / inflow[last].max()
            ),
            "total_compliance_m3_pa": run["total_compliance_m3_pa"],
            "wall_compliance_m3_pa": run["wall_compliance_m3_pa"],
            "peak_wall_displacement_mm": float(
                np.asarray(series["max_displacement_m"])[last].max() * 1e3
            ),
            "peak_outward_wall_displacement_mm": float(outward.max() * 1e3),
            "lumen_volume_ml": float(volume.min() * 1e6),
            "volume_strain_percent": float(np.ptp(volume) / volume.min() * 100),
            "diameter_strain_percent": float(
                (np.sqrt(volume.max() / volume.min()) - 1) * 100
            ),
            "lumen_compliance_m3_pa": lumen_compliance,
            "distensibility_per_mmhg": distensibility_pa
            * ProcessFlowBoundaries.MMHG_PA,
            "bramwell_hill_wave_speed_m_s": float(
                1.0 / np.sqrt(flow_parameters.density_kg_m3 * distensibility_pa)
            ),
            "mean_coupling_iterations": float(coupling.mean()),
            "max_coupling_iterations": int(coupling.max()),
            "capped_coupling_steps": int(
                np.sum(coupling > run["coupling"]["max_iterations"])
            ),
            "unconverged_coupling_steps": int(np.sum(~converged)),
            "max_coupling_residual": float(
                np.max(np.asarray(series["coupling_residual"]))
            ),
            "max_coupling_residual_m": float(
                np.max(np.asarray(series["coupling_residual_m"]))
            ),
            "max_wall_residual": float(np.max(np.asarray(series["wall_residual"]))),
        }
