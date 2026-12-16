"""Two-way coupling of lattice-Boltzmann (LB) flow and a hyperelastic wall.

:class:`WarpFluidStructureLB` couples :class:`WarpFlowLB` to a
:class:`WarpHyperelasticWall` whose inner surface vertices are the lumen
surface's wall vertices. Each time step moves the lattice's wall once, to
the wall's position at the start of the step, and then iterates
Dirichlet-Neumann as :class:`WarpFluidStructureNS` does: the blood takes the
wall velocity, the wall takes the blood pressure, and the interface
quasi-Newton method IQN-ILS updates the interface displacement.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import torch
import warp as wp
from scipy.spatial import cKDTree

from .monai_physio_base import MONAIPhysioBase
from .process_volumetric_mesh import ProcessVolumetricMesh
from .warp_flow_lb import WarpFlowLB
from .warp_fluid_structure_ns import WarpFluidStructureNS
from .warp_hyperelastic_wall import WarpHyperelasticWall


class WarpFluidStructureLB(MONAIPhysioBase):
    """Partitioned two-way coupling of :class:`WarpFlowLB` and a wall.

    The wall is prestressed so that the given geometry is its equilibrium at
    ``reference_pressure`` (uniform on the interface). Each :meth:`step`:

    1. moves the lattice's wall to the wall's current position (ports stay
       fixed, so wall vertices on a port's rim must be clamped) and
       predicts the interface displacement by linear extrapolation;
    2. repeats until the interface displacement converges: blood step with
       the wall velocity that reaches the guess, wall solve under the blood
       pressure, quasi-Newton update of the guess. Every repeat restarts the
       blood from its state at the start of the step.

    The wall load is the blood pressure on each wall triangle of the lattice
    surface, the inverse-distance mean over the fluid nodes among the
    ``neighbors`` lattice nodes nearest its centroid; the viscous traction,
    small against the pressure in large arteries, is left out. The
    quasi-Newton update, its column reuse and filter, the convergence test
    and the handling of a step that reaches ``max_iterations`` are those of
    :class:`WarpFluidStructureNS`.

    **Relaxation.** The lattice is weakly compressible: a wall motion that
    the blood cannot escape within a step changes its pressure by the
    lattice bulk modulus ``rho c_s^2`` times the relative volume change,
    while the wall needs only ``1 / D`` for it (``D``, the lumen's
    distensibility ``dV / (V dP)``). The coupling iteration thus amplifies
    such modes by up to ``g = rho c_s^2 D = (c_s / c_wall)^2``, the squared
    ratio of the lattice sound speed to the wall's pulse-wave speed, and
    ``relaxation = 1 / (1 + g)`` damps them in one iteration. The wall
    velocity that the blood sees ramps over each step
    (:meth:`WarpFlowLB.set_wall_velocity`), so that a change of the guess
    does not ring the lattice.

    **Wall position.** The lattice wall lags the wall by one step: the
    blood sees the step's motion only through the wall velocity. Nodes that
    the moved wall uncovers or covers gain or lose a whole node of blood,
    so the lattice wall follows neither the prediction, as the mesh of
    :class:`WarpFluidStructureNS` does, nor every guess. The extrapolated
    prediction triples a displacement that alternates every step, and in a
    development run on the Tutorial 23 aorta such a mode grew after valve
    closure; moving with every guess makes the blood's response jump with
    the guess, and the quasi-Newton iteration stalls.
    """

    def __init__(
        self,
        fluid: WarpFlowLB,
        wall: WarpHyperelasticWall,
        *,
        reference_pressure: float,
        relaxation: float = 0.1,
        reuse: int = 2,
        filter_tolerance: float = 1e-2,
        tolerance: float = 1e-3,
        absolute_tolerance: float = 1e-9,
        max_iterations: int = 20,
        neighbors: int = 8,
    ) -> None:
        """Match the interface and prestress the wall.

        Args:
            fluid: Flow solver with a margin (see :class:`WarpFlowLB`) whose
                surface wall vertices are wall points.
            wall: Wall solver.
            reference_pressure: Uniform interface pressure (Pa) at which the
                given geometry is in equilibrium.
            relaxation: Relaxation of the residual part that the
                quasi-Newton columns do not explain (all of it without
                columns); about ``1 / (1 + rho c_s^2 D)`` (see above).
            reuse: Number of previous steps whose quasi-Newton columns are
                kept.
            filter_tolerance: Relative QR filter threshold of the columns.
            tolerance: Stop when the RMS interface residual is at most this
                fraction of the RMS interface motion over the step...
            absolute_tolerance: ...plus this many metres.
            max_iterations: Coupling iteration limit per step, after which
                the best iterate is solved once more and kept.
            neighbors: Lattice nodes sampled for each wall triangle's
                pressure. Too few may all be solid next to the wall.

        Raises:
            ValueError: If *neighbors* is not between 1 and the lattice's
                node count, if a surface wall vertex is not a wall point, or
                if one on a port's rim is not clamped.
        """
        super().__init__(class_name=self.__class__.__name__)
        self.fluid, self.wall = fluid, wall
        self.relaxation, self.tolerance = float(relaxation), float(tolerance)
        self.reuse, self.filter_tolerance = int(reuse), float(filter_tolerance)
        self.absolute_tolerance = float(absolute_tolerance)
        self.max_iterations, self.neighbors = int(max_iterations), int(neighbors)
        if not 1 <= self.neighbors <= fluid.n:
            raise ValueError(
                f"neighbors must be between 1 and {fluid.n}, got {neighbors}"
            )
        self.columns: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self.step_count = 0
        self.device = wp.device_to_torch(wp.get_device())

        faces = fluid.surface_faces
        self.wall_faces = faces[fluid.face_slot.numpy() < 0]
        vertices = np.unique(self.wall_faces)
        distance, to_wall = cKDTree(wall.points).query(fluid.surface_points[vertices])
        if np.max(distance) > 1e-9:
            raise ValueError("Surface wall vertices are not wall points")
        to_wall_point = np.full(len(fluid.surface_points), -1)
        to_wall_point[vertices] = to_wall
        # Wall triangles as wall points, and their six P2 wall nodes.
        self.wall_triangles = to_wall_point[self.wall_faces]
        self.triangle_nodes = ProcessVolumetricMesh.triangle_nodes(
            self.wall_triangles, wall.edges, len(wall.points)
        )
        # The lattice holds the port rims still, so the wall must too.
        rims = to_wall_point[np.intersect1d(vertices, fluid.port_vertices)]
        if not np.all(wall.clamped[rims]):
            raise ValueError("Wall points on a port's rim must be clamped")
        # The interface: surface wall vertices off the port rims.
        self.vertices = np.setdiff1d(vertices, fluid.port_vertices)
        self.interface = to_wall_point[self.vertices]
        wall.prestress(wall.pressure_load(self.wall_triangles, reference_pressure))
        self.tree = cKDTree(fluid.node_points)
        self.surface = fluid.surface_points.copy()
        self.previous = np.zeros((len(self.interface), 3))
        self.volume = ProcessVolumetricMesh.enclosed_volume(self.surface, faces)

    def surface_points(self, displacement: np.ndarray) -> np.ndarray:
        """Return the lumen surface vertices moved by an interface displacement."""
        points = self.fluid.surface_points.copy()
        points[self.vertices] += displacement
        return points

    def wall_load(self) -> np.ndarray:
        """Return the blood pressure's nodal force in N on the wall.

        The pressure of every wall triangle of the current lattice surface
        pushes along its normal; on a flat P2 triangle the vertex functions
        integrate to zero and each edge function to a third of the area.
        """
        corners = self.surface[self.wall_faces]
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        # A list of ranks keeps the neighbor axis when there is only one.
        distance, nodes = self.tree.query(
            corners.mean(axis=1), k=list(range(1, self.neighbors + 1))
        )
        pressure = self.fluid.pressure()[nodes]
        weights = np.where(np.isfinite(pressure), 1.0 / (distance + 1e-12), 0.0)
        if np.any(weights.sum(axis=1) == 0):
            raise RuntimeError("A wall triangle has no fluid node nearby")
        mean = (weights * np.nan_to_num(pressure)).sum(axis=1) / weights.sum(axis=1)
        load = np.zeros((len(self.wall.dof_points), 3))
        for k in range(3, 6):
            np.add.at(load, self.triangle_nodes[:, k], mean[:, None] * area / 6)
        return load

    def step(self, inlet_flow: float) -> dict[str, Any]:
        """Advance the coupled system one fluid time step.

        Returns:
            The last blood step result (:meth:`WarpFlowLB.step`) plus coupling
            iterations (blood and wall solves; ``max_iterations + 1`` for a
            capped step, whose re-solve can still meet the criterion),
            whether the step converged (the interface criterion met and the
            last wall solve within its tolerance), the relative and the RMS
            (m) residual of the kept iterate, the summed wall Newton
            iterations, the last wall solve's relative residual, the wall
            tangent refactorizations, the interface displacement
            extremes in m, the lumen volume in m^3 that the wall encloses
            at the end of the step and its rate of change
            in m^3/s, and the wall-clock seconds of the blood
            (``lattice_seconds``: moving the wall, restoring and stepping the
            lattice) and of the wall (``wall_seconds``: its load and solves).

        Raises:
            RuntimeError: If the step diverges.
            ValueError: If the wall moves farther than the lattice margin.
        """
        fluid, wall, dt = self.fluid, self.wall, self.fluid.dt
        tic = time.perf_counter()
        current = wall.displacement()[self.interface]
        guess = 2 * current - self.previous
        self.surface = self.surface_points(current)
        fluid.move(self.surface)
        start = fluid.state()
        velocity = np.zeros_like(self.surface)
        lattice_seconds, wall_seconds = time.perf_counter() - tic, 0.0
        self.step_count += 1
        self.columns = [c for c in self.columns if c[2] >= self.step_count - self.reuse]
        last: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        newton = updates = 0
        best = (np.inf, guess)
        for iteration in range(1, self.max_iterations + 2):
            if iteration > self.max_iterations:
                self.columns, guess = [], best[1]
            tic = time.perf_counter()
            if iteration > 1:
                fluid.restore(start)
            velocity[self.vertices] = (guess - current) / dt
            fluid.set_wall_velocity(velocity[fluid.surface_faces].mean(axis=1))
            result = fluid.step(inlet_flow)
            lattice_seconds += time.perf_counter() - tic
            tic = time.perf_counter()
            solid = wall.solve(self.wall_load())
            wall_seconds += time.perf_counter() - tic
            newton += solid["iterations"]
            updates += solid["tangent_updates"]
            response = wall.displacement()[self.interface]
            residual = response - guess
            size = np.sqrt(np.mean(residual**2))
            change = np.sqrt(np.mean((guess - current) ** 2))
            relative = float(size / max(change, 1e-300))
            # The interface must agree and the wall must be in equilibrium.
            converged = bool(solid["converged"]) and bool(
                size <= self.tolerance * change + self.absolute_tolerance
            )
            if (
                converged
                or iteration > self.max_iterations
                or not np.all(np.isfinite(residual))
            ):
                break
            if size < best[0]:
                best = (size, guess)
            pair = (
                torch.from_numpy(residual.ravel()).to(self.device),
                torch.from_numpy(response.ravel()).to(self.device),
            )
            if last is not None:
                self.columns.insert(
                    0, (pair[0] - last[0], pair[1] - last[1], self.step_count)
                )
            last = pair
            update = WarpFluidStructureNS.quasi_newton_update(
                pair[0], self.columns, self.relaxation, self.filter_tolerance
            )
            guess = guess + update.cpu().numpy().reshape(guess.shape)
        if not np.all(np.isfinite(residual)):
            raise RuntimeError("Coupled step diverged")
        magnitude = np.linalg.norm(response, axis=1)
        # The next move would refuse it; the last step must too.
        if magnitude.max() > fluid.margin:
            raise ValueError(
                f"The wall moved {magnitude.max() * 1e3:.3g} mm, farther than "
                f"the {fluid.margin * 1e3:.3g} mm margin"
            )
        self.previous = current
        volume = ProcessVolumetricMesh.enclosed_volume(
            self.surface_points(response), fluid.surface_faces
        )
        volume_rate = (volume - self.volume) / dt
        self.volume = volume
        return {
            **result,
            "coupling_iterations": iteration,
            "converged": bool(converged),
            "coupling_residual": relative,
            "coupling_residual_m": float(size),
            "wall_iterations": newton,
            "wall_residual": float(solid["residual"]),
            "wall_tangent_updates": updates,
            "max_displacement_m": float(magnitude.max()),
            "mean_displacement_m": float(magnitude.mean()),
            "volume_m3": volume,
            "volume_rate_m3_s": volume_rate,
            "lattice_seconds": lattice_seconds,
            "wall_seconds": wall_seconds,
        }

    def close(self) -> None:
        """Release the blood solver's graph and the wall's factorization."""
        self.fluid.close()
        self.wall.close()
