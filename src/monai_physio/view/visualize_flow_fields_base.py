"""Views and offscreen movies of saved flow fields, drawn by a Newton viewer.

:class:`VisualizeFlowFieldsBase` loads a results folder written by a flow
run: ``time.npz`` (``frame_times_s``, ``frame_inlet_flow_m3_s``),
``velocity_m_s.npy`` (frames x velocity points x 3) and ``pressure_pa.npy``
(frames x vertices). A moving wall adds ``displacement_m.npy`` (frames x
vertices x 3), which moves the grid and is offered as a third field. The
fields are shown on the lumen surface and a slice, over optional fixed source
anatomy, with optional velocity arrows, streamlines and particles. It is a
:class:`VisualizeBase`: a :class:`ViewerNewton` plays it, alone or with other
visualizers, and :meth:`VisualizeFlowFieldsBase.screenshot` and
:meth:`VisualizeFlowFieldsBase.record_movie` render it offscreen with a scalar
bar and caption. Subclasses build the grid from the solver's own result
layout, such as :class:`VisualizeFlowFieldsNS` for the Navier-Stokes (NS)
P2/P1 fields.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional, cast

import numpy as np
import pyvista as pv
import warp as wp
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image

from ..process_flow_boundaries import ProcessFlowBoundaries
from .overlay import FrameOverlay
from .process_flow_tracers import ProcessFlowTracers
from .visualize_base import Camera, DrawTarget, VisualizeBase

if TYPE_CHECKING:
    from .viewer_newton import ViewerNewton


def _vec3(points: NDArray[Any]) -> wp.array:
    return wp.array(  # type: ignore[no-any-return]
        np.ascontiguousarray(points, dtype=np.float32), dtype=wp.vec3
    )


def _triangles(mesh: pv.PolyData) -> wp.array:
    """Return the triangle indices of a mesh, triangulating it if needed."""
    if not mesh.is_all_triangles:
        mesh = mesh.triangulate()
    faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    return wp.array(  # type: ignore[no-any-return]
        faces.ravel().astype(np.int32), dtype=wp.int32
    )


class VisualizeFlowFieldsBase(VisualizeBase):
    """Render saved velocity and pressure frames with time and slice controls.

    Automatic speed ranges stop at the 99.5th percentile of the shown values,
    so a few fast nodes at small outlets do not hide the interior flow.
    Subclasses implement :meth:`_load_grid` and :meth:`_to_grid_points` for
    their solver's result layout.
    """

    SPEED_PERCENTILE = 99.5

    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {
        "velocity": ("Speed (m/s)", "turbo"),
        "pressure": ("Pressure (mmHg)", "plasma"),
    }
    COLOR_MODES: ClassVar[dict[str, str]] = {
        "frame": "Current frame (surface + slice)",
        "slice": "Current slice (surface colors clipped)",
        "global": "Fixed range",
    }
    #: Anatomy color, lumen opacity, and arrow and streamline color.
    ANATOMY_COLOR = (0.796, 0.839, 0.886)
    LUMEN_OPACITY = 0.5
    LINE_COLOR = (1.0, 1.0, 1.0)
    #: Cells along the longest axis of the grid the tracers sample onto.
    TRACER_CELLS = 64

    def __init__(
        self,
        results: Path,
        anatomy: Optional[Path] = None,
        *,
        caption: str = "",
    ) -> None:
        """Load the saved frames and build the scene.

        Args:
            results: Folder written by the flow run.
            anatomy: Optional surface file shown as translucent context.
            caption: Text shown in the lower left corner of screenshots.
        """
        clock = np.load(results / "time.npz")
        super().__init__(clock["frame_times_s"])
        self.flux: NDArray[np.float64] = clock["frame_inlet_flow_m3_s"]
        self.grid: Any = self._load_grid(results)
        self.nodes = np.array(self.grid.points)
        self.velocity = np.load(results / "velocity_m_s.npy", mmap_mode="r")
        self.pressure = np.load(results / "pressure_pa.npy", mmap_mode="r")
        moving = results / "displacement_m.npy"
        self.displacement = np.load(moving, mmap_mode="r") if moving.is_file() else None
        if self.displacement is not None:
            self.fields["displacement"] = ("Wall displacement (mm)", "viridis")
        frames = np.arange(self.frame_count)
        self.limits = {name: self.field_limits(name, frames) for name in self.fields}
        self.index = int(np.argmax(self.flux))
        self.field = "pressure"
        self.caption = caption
        self.color_mode = "frame"
        self.vector_scale = 0.05
        self.opacity = 0.15
        self.slice_axis = "z"
        self.slice_position = 0.5
        self.vectors_visible = False
        self.streamlines_visible = False
        self.streamline_count = 200
        self.streamline_steps = 100
        self.particles_visible = False
        self.particle_count = 2000
        self.particle_step_s = 0.002
        self.anatomy: Optional[pv.PolyData] = None
        self._anatomy_arrays: Optional[tuple[wp.array, wp.array]] = None
        if anatomy is not None:
            self.anatomy = cast(pv.PolyData, pv.read(anatomy)).triangulate()
            self._anatomy_arrays = (
                _vec3(self.anatomy.points),
                _triangles(self.anatomy),
            )
        self.grid["velocity_m_s"] = np.zeros((len(self.nodes), 3))
        self.grid["display"] = np.zeros(len(self.nodes))
        self.surface: Any = None
        self.slice: Any = None
        self.display_limits = (0.0, 1.0)
        self._state: Optional[tuple[Any, ...]] = None
        self._shown: dict[str, tuple[str, dict[str, Any]]] = {}
        self._tracers: Optional[ProcessFlowTracers] = None
        self._tracer_origin = np.zeros(3)
        self._tracer_dimensions = (0, 0, 0)
        self._tracer_index: Optional[int] = None
        self._tracer_velocity: NDArray[np.float32] = np.zeros((0, 0, 0, 3), np.float32)
        self._lumen_points: NDArray[np.float32] = np.zeros((0, 3), np.float32)
        self._lumen_seeds: Optional[wp.array] = None
        self._particles: Optional[wp.array] = None
        self._advections = 0
        self.reset_camera()

    def _load_grid(self, results: Path) -> pv.UnstructuredGrid:
        """Return the grid of the results folder, with points in metres.

        Its points are where ``velocity_m_s.npy`` holds the velocity.
        ``__init__`` calls it first, before any other hook, so it may also
        keep what :meth:`_to_grid_points` needs.
        """
        raise NotImplementedError

    def _to_grid_points(self, vertex_values: np.ndarray) -> np.ndarray:
        """Return per-vertex values at every grid point.

        Here the grid points are the vertices, so the values are returned as
        given.
        """
        return vertex_values

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """Fixed color limits of a field over the given frames.

        Speed and wall displacement start at 0; pressure spans its range.
        """
        if field == "pressure":
            pressure = np.asarray(self.pressure[frames]) / ProcessFlowBoundaries.MMHG_PA
            return float(pressure.min()), float(pressure.max())
        if field == "velocity":
            speed = np.linalg.norm(self.velocity[frames], axis=2)
            return 0.0, float(np.percentile(speed, self.SPEED_PERCENTILE))
        assert self.displacement is not None
        magnitude = np.linalg.norm(self.displacement[frames], axis=2)
        return 0.0, 1e3 * float(magnitude.max())

    def update(self) -> None:
        """Build the lumen surface and the slice of the current state.

        :meth:`draw` calls it; nothing is rebuilt while the state is unchanged.
        """
        state = (
            self.index,
            self.field,
            self.color_mode,
            self.slice_axis,
            self.slice_position,
            self.limits[self.field],
        )
        if state == self._state:
            return
        velocity = np.array(self.velocity[self.index])
        corner = np.asarray(self.pressure[self.index]) / ProcessFlowBoundaries.MMHG_PA
        if self.displacement is not None:
            moved = np.asarray(self.displacement[self.index])
            self.grid.points = self.nodes + self._to_grid_points(moved)
            if self.field == "displacement":
                corner = 1e3 * np.linalg.norm(moved, axis=1)
        self.grid["velocity_m_s"] = velocity
        self.grid["display"] = (
            np.linalg.norm(velocity, axis=1)
            if self.field == "velocity"
            else self._to_grid_points(corner)
        )
        self.surface = self.grid.extract_surface(
            nonlinear_subdivision=2, algorithm="dataset_surface"
        )
        if self.field == "velocity":
            # Interpolate vectors before taking the norm on subdivided cells.
            self.surface["display"] = np.linalg.norm(
                self.surface["velocity_m_s"], axis=1
            )
        axis = "xyz".index(self.slice_axis)
        bounds = np.asarray(self.grid.bounds).reshape(3, 2)
        origin = bounds.mean(axis=1)
        origin[axis] = bounds[axis, 0] + self.slice_position * np.ptp(bounds[axis])
        cut = self.grid.slice(normal=self.slice_axis, origin=origin)
        self.slice = cut.sample(self.grid, tolerance=1e-10)
        if self.slice.n_points and self.field == "velocity":
            self.slice["display"] = np.linalg.norm(self.slice["velocity_m_s"], axis=1)
        self._update_color_range()
        self._state = state

    def _update_color_range(self) -> None:
        """Share one color range between the lumen surface and the slice."""
        if self.color_mode == "global":
            low, high = self.limits[self.field]
        else:
            values = [np.asarray(self.slice["display"])] if self.slice.n_points else []
            if self.color_mode == "frame" or not values:
                values.append(np.asarray(self.surface["display"]))
            shown = np.concatenate(values)
            low = float(shown.min())
            high = float(
                np.percentile(shown, self.SPEED_PERCENTILE)
                if self.field == "velocity"
                else shown.max()
            )
            if low == high:
                low, high = low - 1e-6, high + 1e-6
        self.display_limits = (float(low), float(high))

    def set_color_mode(self, mode: str) -> None:
        """Select current-frame, slice-focused or fixed all-frame color limits."""
        if mode not in self.COLOR_MODES:
            raise ValueError(f"Unknown color mode: {mode}")
        self.color_mode = mode

    def set_slice(self, axis: str, position: float) -> None:
        """Move the slice to a fraction of the lumen bounds along an axis."""
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Unknown slice axis: {axis}")
        self.slice_axis = axis
        self.slice_position = float(np.clip(position, 0.01, 0.99))

    def set_vectors(self, visible: bool) -> None:
        """Show or hide velocity arrows on the slice."""
        self.vectors_visible = bool(visible)

    def set_opacity(self, opacity: float) -> None:
        """Change the opacity of the anatomy overlay."""
        self.opacity = float(np.clip(opacity, 0, 1))

    def set_streamlines(
        self, visible: bool, count: int = 200, steps: int = 100
    ) -> None:
        """Show or hide streamlines of the current frame's velocity.

        Args:
            visible: Show the streamlines.
            count: Streamlines, seeded at random points of the lumen.
            steps: Segments per streamline, each half a tracer grid cell long.
        """
        if count < 1 or steps < 1:
            raise ValueError("count and steps must be positive")
        self.streamlines_visible = bool(visible)
        self.streamline_count = int(count)
        self.streamline_steps = int(steps)

    def set_particles(
        self, visible: bool, count: int = 2000, step_s: float = 0.002
    ) -> None:
        """Show or hide particles carried by the velocity, colored by speed.

        The particles keep their positions between draws and move ``step_s``
        through the current frame's velocity at every draw; one that leaves
        the lumen re-enters at a random point of it.

        Args:
            visible: Show the particles.
            count: Particles; changing it re-seeds them.
            step_s: Time [s] each draw advances them.
        """
        if count < 1 or step_s <= 0:
            raise ValueError("count and step_s must be positive")
        if count != self.particle_count:
            self._particles = None
        self.particles_visible = bool(visible)
        self.particle_count = int(count)
        self.particle_step_s = float(step_s)

    def reset_camera(self, azimuth: float = 30.0, elevation: float = 25.0) -> None:
        """Frame the anatomy (or the lumen) from the anterior side.

        The view then turns ``azimuth`` degrees about the vertical, which
        opens the arch, and tilts ``elevation`` degrees above the horizontal.
        """
        bounds = np.asarray(
            (self.anatomy if self.anatomy is not None else self.grid).bounds
        ).reshape(3, 2)
        self.cameras["front"] = Camera.framing(
            bounds[:, 0], bounds[:, 1], azimuth, elevation
        )

    def _show(
        self, target: DrawTarget, kind: str, name: str, visible: bool, **objects: Any
    ) -> None:
        """Draw an object, or hide it if it was drawn before and is not visible."""
        if visible:
            self._shown[name] = (kind, objects)
        elif name in self._shown:
            kind, objects = self._shown[name]
        else:
            return
        getattr(target, f"log_{kind}")(name, **objects, hidden=not visible)

    def draw(self, target: DrawTarget) -> None:
        """Send the lumen, slice and any arrows, streamlines or particles."""
        self.update()
        low, high = self.display_limits
        colormap = self.fields[self.field][1]

        def scalars(mesh: Any) -> wp.array:
            # Not clipped to [0, 1] here: a cutting plane interpolates the
            # values first, and the viewer clips them when it colors.
            shown = (np.asarray(mesh["display"]) - low) / max(high - low, 1e-12)
            return wp.array(  # type: ignore[no-any-return]
                shown.astype(np.float32)
            )

        if self._anatomy_arrays is not None:
            points, indices = self._anatomy_arrays
            self._show(
                target,
                "mesh",
                "flow/anatomy",
                True,
                points=points,
                indices=indices,
                color=self.ANATOMY_COLOR,
                opacity=self.opacity,
            )
        self._show(
            target, "mesh", "flow/lumen", True,
            points=_vec3(self.surface.points), indices=_triangles(self.surface),
            scalars=scalars(self.surface), colormap=colormap,
            opacity=self.LUMEN_OPACITY, dynamic=True,
        )  # fmt: skip
        if self.slice.n_points:
            cut = (
                self.slice if self.slice.is_all_triangles else self.slice.triangulate()
            )
            self._show(
                target, "mesh", "flow/slice", True,
                points=_vec3(cut.points), indices=_triangles(cut),
                scalars=scalars(cut), colormap=colormap, dynamic=True,
                backface_culling=False,
            )  # fmt: skip
            stride = max(1, self.slice.n_points // 180)
            starts = np.asarray(self.slice.points)[::stride]
            ends = (
                starts
                + self.vector_scale * np.asarray(self.slice["velocity_m_s"])[::stride]
            )
            self._show(
                target, "lines", "flow/vectors", self.vectors_visible,
                starts=_vec3(starts), ends=_vec3(ends), colors=self.LINE_COLOR,
            )  # fmt: skip
        else:
            self._show(target, "mesh", "flow/slice", False)
            self._show(target, "lines", "flow/vectors", False)
        self._draw_tracers(target)

    def _tracer_field(self) -> ProcessFlowTracers:
        """Resample the current frame's velocity onto the tracer grid."""
        if self._tracers is None:
            pad = 0.0
            if self.displacement is not None:
                pad = 1e-3 * self.limits["displacement"][1]
            lower, upper = self.nodes.min(axis=0) - pad, self.nodes.max(axis=0) + pad
            spacing = float(np.max(upper - lower)) / self.TRACER_CELLS
            lower, upper = lower - spacing, upper + spacing
            self._tracer_origin = lower
            nx, ny, nz = (int(n) for n in np.ceil((upper - lower) / spacing) + 1)
            self._tracer_dimensions = (nx, ny, nz)
            self._tracers = ProcessFlowTracers(lower, spacing)
        tracers = self._tracers
        if self._tracer_index != self.index:
            nx, ny, nz = self._tracer_dimensions
            image = pv.ImageData(
                dimensions=self._tracer_dimensions,
                spacing=(tracers.spacing,) * 3,
                origin=tuple(self._tracer_origin),
            )
            sampled = image.sample(self.grid, tolerance=1e-10)
            velocity = np.asarray(sampled["velocity_m_s"], dtype=np.float32)
            mask = np.asarray(sampled["vtkValidPointMask"], dtype=np.float32)
            self._tracer_velocity = velocity.reshape(nz, ny, nx, 3).transpose(
                2, 1, 0, 3
            )
            mask = mask.reshape(nz, ny, nx).transpose(2, 1, 0)
            tracers.load_field(self._tracer_velocity, mask)
            self._lumen_points = (
                self._tracer_origin + tracers.spacing * np.argwhere(mask > 0.5)
            ).astype(np.float32)
            self._lumen_seeds = tracers.seeds(self._lumen_points)
            self._tracer_index = self.index
        return tracers

    def _draw_tracers(self, target: DrawTarget) -> None:
        """Send the streamlines and particles, resampling the field if needed."""
        if not (self.streamlines_visible or self.particles_visible):
            self._show(target, "lines", "flow/streamlines", False)
            self._show(target, "points", "flow/particles", False)
            return
        tracers = self._tracer_field()
        rng = np.random.default_rng(0)
        if self.streamlines_visible:
            picks = rng.choice(len(self._lumen_points), self.streamline_count)
            starts, ends = tracers.streamlines(
                tracers.seeds(self._lumen_points[picks]),
                self.streamline_steps,
                tracers.spacing / 2.0,
            )
            self._show(
                target, "lines", "flow/streamlines", True,
                starts=starts, ends=ends, colors=self.LINE_COLOR,
            )  # fmt: skip
        else:
            self._show(target, "lines", "flow/streamlines", False)
        if not self.particles_visible:
            self._show(target, "points", "flow/particles", False)
            return
        if self._particles is None:
            picks = rng.choice(len(self._lumen_points), self.particle_count)
            self._particles = tracers.seeds(self._lumen_points[picks])
        assert self._lumen_seeds is not None
        tracers.advect(
            self._particles, self._lumen_seeds, self.particle_step_s, self._advections
        )
        self._advections += 1
        cells = np.rint(
            (self._particles.numpy() - self._tracer_origin) / tracers.spacing
        ).astype(int)
        cells = np.clip(cells, 0, np.array(self._tracer_velocity.shape[:3]) - 1)
        speed = np.linalg.norm(self._tracer_velocity[tuple(cells.T)], axis=1)
        low, high = self.limits["velocity"]
        colors = colormaps[self.FIELDS["velocity"][1]](
            np.clip((speed - low) / max(high - low, 1e-12), 0.0, 1.0)
        )[:, :3]
        self._show(
            target, "points", "flow/particles", True,
            points=self._particles, radii=0.2 * tracers.spacing, colors=_vec3(colors),
        )  # fmt: skip

    def scalar_bar(self) -> tuple[str, str, tuple[float, float]]:
        """The shown field's label, colormap and display limits."""
        return (*self.fields[self.field], self.display_limits)

    def _render(self, viewer: ViewerNewton) -> NDArray[np.uint8]:
        """Return the current frame of a viewer with the scalar bar and captions."""
        viewer.frame()
        label, colormap = self.fields[self.field]
        return FrameOverlay(viewer.pixels()).compose(
            header=(
                f"t = {self.times[self.index]:.3f} s\n"
                f"{label}; {self.COLOR_MODES[self.color_mode]}\n"
                f"Q = {self.flux[self.index] * 1e6:.1f} mL/s"
            ),
            caption=self.caption,
            title=label,
            colormap=colormap,
            limits=self.display_limits,
            label_format="%.1f" if self.field == "pressure" else "%.2f",
        )

    def screenshot(self, path: Path) -> NDArray[np.uint8]:
        """Save the rendered view with its scalar bar and return its pixels."""
        with self._offscreen() as viewer:
            pixels = self._render(viewer)
        Image.fromarray(pixels).save(path)
        return pixels

    def snapshot(self) -> dict[str, Any]:
        """Describe the visible state."""
        self.update()
        return {
            "index": self.index,
            "time_s": float(self.times[self.index]),
            "field": self.field,
            "label": self.fields[self.field][0],
            "color_mode": self.color_mode,
            "display_limits": self.display_limits,
            "slice_axis": self.slice_axis,
            "slice_position": self.slice_position,
            "slice_points": self.slice.n_points,
            "vectors_visible": self.vectors_visible,
            "streamlines_visible": self.streamlines_visible,
            "particles_visible": self.particles_visible,
            "camera": {name: asdict(c) for name, c in self.cameras.items()},
        }

    def record_movie(
        self, path: Path, start_s: float = 0.0, frames_per_second: float = 10.0
    ) -> dict[str, Any]:
        """Write the saved frames from ``start_s`` on as an MP4 of this view.

        The color limits of the shown field are fixed over those frames.
        """
        import imageio.v2 as imageio

        frames = np.flatnonzero(self.times >= start_s - 1e-9)
        self.limits[self.field] = self.field_limits(self.field, frames)
        self.color_mode = "global"
        path.parent.mkdir(parents=True, exist_ok=True)
        writer: Any = imageio.get_writer(
            path, fps=frames_per_second, codec="libx264", macro_block_size=4
        )
        with writer, self._offscreen() as viewer:
            for index in frames:
                self.set_time(int(index))
                writer.append_data(self._render(viewer))
        return {
            "movie": str(path),
            "field": self.field,
            "frames": len(frames),
            "times_s": [float(self.times[frames[0]]), float(self.times[frames[-1]])],
            "color_limits": self.limits[self.field],
        }
