"""Views and movies of saved 1D Navier-Stokes (NS) aortic flow fields.

A results folder written by
:meth:`monai_physio.aorta.AortaVisualizeFlowNS.save_results_1d` holds
``fields.npz``, ``centerline.vtp`` and ``lumen_surface.vtp``. The fields are
section means along the centerline, not a 3D flow: the centerline is drawn as
wide lines colored by the velocity (or pressure) of its sections, inside the
translucent lumen surface; screenshots and movies add a plot of the inflow
with a marker at the shown time.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import pyvista as pv
import warp as wp
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image

from ..process_flow_boundaries import ProcessFlowBoundaries
from .overlay import FrameOverlay
from .visualize_base import Camera, DrawTarget, VisualizeBase

if TYPE_CHECKING:
    from .viewer_newton import ViewerNewton


class VisualizeFlowFields1DNS(VisualizeBase):
    """Render saved 1D velocity and pressure over the lumen with the inflow.

    The scene and camera follow :class:`VisualizeFlowFieldsNS`: the same
    translucent anatomy, color maps and a view turned 30 degrees about the
    vertical and tilted 25 degrees, so the 1D and 3D movies of one patient
    match.
    """

    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {
        "velocity": ("Section-mean velocity (m/s)", "turbo"),
        "pressure": ("Pressure (mmHg)", "plasma"),
    }
    ANATOMY_COLOR = (0.796, 0.839, 0.886)
    #: Offscreen width [pixels] of the wide centerline.
    LINE_WIDTH_PX = 11.0
    #: The saved surface and centerline are in millimetres; the viewer's world
    #: is in metres.
    _METRES_PER_MM = 1e-3

    def __init__(self, results: Path, *, caption: str = "") -> None:
        """Load the saved fields and build the scene.

        Args:
            results: Folder written by ``save_results_1d``.
            caption: Text shown in the lower left corner of screenshots.
        """
        fields = np.load(results / "fields.npz")
        super().__init__(fields["times_s"])
        self.flux: NDArray[np.float64] = fields["inlet_flow_m3_s"]
        self.values = {
            "velocity": fields["velocity_m_s"],
            "pressure": fields["pressure_pa"] / ProcessFlowBoundaries.MMHG_PA,
        }
        self.limits = {
            name: self.field_limits(name, np.arange(self.frame_count))
            for name in self.fields
        }
        self.index = int(np.argmax(self.flux))
        self.caption = caption
        self.opacity = 0.15
        centerline = cast(pv.PolyData, pv.read(results / "centerline.vtp"))
        surface = cast(
            pv.PolyData, pv.read(results / "lumen_surface.vtp")
        ).triangulate()
        self.surface = surface
        self._lumen = (
            wp.array(
                np.asarray(surface.points, dtype=np.float32) * self._METRES_PER_MM,
                dtype=wp.vec3,
            ),
            wp.array(
                np.asarray(surface.faces).reshape(-1, 4)[:, 1:].ravel(), dtype=wp.int32
            ),
        )
        lines = np.asarray(centerline.lines)
        first, second, start = [], [], 0
        while start < len(lines):
            ids = lines[start + 1 : start + 1 + lines[start]]
            first.append(ids[:-1])
            second.append(ids[1:])
            start += len(ids) + 1
        self._segments = (np.concatenate(first), np.concatenate(second))
        points = np.asarray(centerline.points, dtype=np.float32) * self._METRES_PER_MM
        self._lines = (
            wp.array(points[self._segments[0]], dtype=wp.vec3),
            wp.array(points[self._segments[1]], dtype=wp.vec3),
        )
        self.reset_camera()

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """Fixed color limits of a field over the given time samples."""
        values = self.values[field][frames]
        return float(values.min()), float(values.max())

    def set_opacity(self, opacity: float) -> None:
        """Change the opacity of the lumen surface."""
        self.opacity = float(np.clip(opacity, 0, 1))

    def reset_camera(self, azimuth: float = 30.0, elevation: float = 25.0) -> None:
        """Frame the lumen from the anterior side, turned and tilted as in 3D.

        The view turns ``azimuth`` degrees about the vertical and tilts
        ``elevation`` degrees above the horizontal.
        """
        bounds = self._METRES_PER_MM * np.asarray(self.surface.bounds).reshape(3, 2)
        self.cameras["front"] = Camera.framing(
            bounds[:, 0], bounds[:, 1], azimuth, elevation
        )

    def draw(self, target: DrawTarget) -> None:
        """Send the lumen surface and the centerline colored by the field."""
        points, indices = self._lumen
        target.log_mesh(
            "flow1d/lumen",
            points,
            indices,
            color=self.ANATOMY_COLOR,
            opacity=self.opacity,
        )
        low, high = self.limits[self.field]
        section = self.values[self.field][self.index]
        segment = (section[self._segments[0]] + section[self._segments[1]]) / 2.0
        colors = colormaps[self.fields[self.field][1]](
            np.clip((segment - low) / max(high - low, 1e-12), 0.0, 1.0)
        )[:, :3]
        target.log_lines(
            "flow1d/centerline",
            *self._lines,
            wp.array(colors.astype(np.float32), dtype=wp.vec3),
        )

    def scalar_bar(self) -> tuple[str, str, tuple[float, float]]:
        """The shown field's label, colormap and limits."""
        return (*self.fields[self.field], self.limits[self.field])

    def _render(self, viewer: ViewerNewton) -> NDArray[np.uint8]:
        """Return the current frame of a viewer with the scalar bar and inflow."""
        viewer.frame()
        label, colormap = self.fields[self.field]
        return FrameOverlay(viewer.pixels()).compose(
            header=(
                f"t = {self.times[self.index]:.3f} s\n{label}\n"
                f"Q = {self.flux[self.index] * 1e6:.1f} mL/s"
            ),
            caption=self.caption,
            title=label,
            colormap=colormap,
            limits=self.limits[self.field],
            label_format="%.1f" if self.field == "pressure" else "%.2f",
            inflow=(self.times, self.flux, self.index),
        )

    def screenshot(self, path: Path) -> NDArray[np.uint8]:
        """Save the rendered view with its scalar bar and return its pixels."""
        with self._offscreen() as viewer:
            pixels = self._render(viewer)
        Image.fromarray(pixels).save(path)
        return pixels

    def record_movie(
        self,
        path: Path,
        start_s: float = 0.0,
        frame_interval_s: float = 0.03,
        frames_per_second: float = 10.0,
    ) -> dict[str, Any]:
        """Write the samples from ``start_s`` on, one per interval, as an MP4.

        The color limits of the shown field are fixed over those samples.

        Args:
            path: MP4 file to write.
            start_s: First time shown.
            frame_interval_s: Simulated time between movie frames, rounded to
                whole samples; the 3D movies use their saved-frame interval.
            frames_per_second: Playback rate.
        """
        import imageio.v2 as imageio

        step = max(1, round(frame_interval_s / float(self.times[1] - self.times[0])))
        frames = np.flatnonzero(self.times >= start_s - 1e-9)[::step]
        self.limits[self.field] = self.field_limits(self.field, frames)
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
