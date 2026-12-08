"""Views and movies of saved 1D Navier-Stokes (NS) aortic flow fields.

A results folder written by
:meth:`monai_physio.aorta.AortaVisualizeFlowNS.save_results_1d` holds
``fields.npz``, ``centerline.vtp`` and ``lumen_surface.vtp``. The fields are
section means along the centerline, not a 3D flow: the centerline is drawn as
a tube colored by the velocity (or pressure) of its sections, inside the
translucent lumen surface, beside a plot of the inflow with a marker at the
shown time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from .monai_physio_base import MONAIPhysioBase
from .process_flow_boundaries import ProcessFlowBoundaries


class VisualizeFlowFields1DNS(MONAIPhysioBase):
    """Render saved 1D velocity and pressure over the lumen with the inflow.

    The scene and camera follow :class:`VisualizeFlowFieldsNS`: the same
    background, translucent anatomy, color maps and a view turned 30 degrees
    about the vertical and tilted 25 degrees, so the 1D and 3D movies of one
    patient match.
    """

    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {
        "velocity": ("Section-mean velocity (m/s)", "turbo"),
        "pressure": ("Pressure (mmHg)", "plasma"),
    }

    def __init__(
        self, results: Path, *, caption: str = "", off_screen: bool = True
    ) -> None:
        """Load the saved fields and build the scene.

        Args:
            results: Folder written by ``save_results_1d``.
            caption: Text shown in the lower left corner.
            off_screen: Render without a desktop window.
        """
        super().__init__(class_name=self.__class__.__name__)
        fields = np.load(results / "fields.npz")
        self.times: NDArray[np.float64] = fields["times_s"]
        self.flux: NDArray[np.float64] = fields["inlet_flow_m3_s"]
        self.values = {
            "velocity": fields["velocity_m_s"],
            "pressure": fields["pressure_pa"] / ProcessFlowBoundaries.MMHG_PA,
        }
        self.limits = {
            name: (float(v.min()), float(v.max())) for name, v in self.values.items()
        }
        self.index = int(np.argmax(self.flux))
        self.field = "velocity"
        self.opacity = 0.15
        self.centerline = cast(pv.PolyData, pv.read(results / "centerline.vtp"))
        self.surface = cast(pv.PolyData, pv.read(results / "lumen_surface.vtp"))
        self.plotter: Any = cast(
            Any, pv.Plotter(off_screen=off_screen, window_size=[1100, 800])
        )
        self.plotter.set_background("#101c2b")
        self.anatomy_actor = self.plotter.add_mesh(
            self.surface,
            color="#cbd6e2",
            opacity=self.opacity,
            smooth_shading=True,
        )
        self.centerline["display"] = self.values[self.field][self.index]
        self.line_actor = self.plotter.add_mesh(
            self.centerline,
            scalars="display",
            cmap=self.FIELDS[self.field][1],
            line_width=11,
            render_lines_as_tubes=True,
            lighting=False,
            show_scalar_bar=False,
        )
        self.scalar_bar = self.plotter.add_scalar_bar(
            self.FIELDS[self.field][0],
            mapper=self.line_actor.mapper,
            color="white",
            vertical=True,
            position_x=0.84,
            position_y=0.22,
            width=0.1,
            height=0.5,
            title_font_size=13,
            label_font_size=12,
            n_labels=5,
            fmt="%.3g",
        )
        chart = pv.Chart2D(size=(0.32, 0.22), loc=(0.02, 0.58))
        chart.line(self.times, self.flux * 1e6, color="#6fd3d6", width=2.0)
        self.marker = chart.scatter(
            [self.times[self.index]],
            [self.flux[self.index] * 1e6],
            color="#ffce72",
            size=10,
        )
        chart.x_label = "Time (s)"
        chart.y_label = "Inflow (mL/s)"
        for axis in (chart.x_axis, chart.y_axis):
            axis.GetTitleProperties().SetColor(1.0, 1.0, 1.0)
            axis.GetLabelProperties().SetColor(1.0, 1.0, 1.0)
        self.plotter.add_chart(chart)
        self.plotter.add_axes()
        self.plotter.add_text(
            caption,
            position="lower_left",
            font_size=10,
            color="#d2dfec",
            name="caption",
        )
        self.reset_camera()
        self.update()

    def update(self) -> None:
        """Show the current time with the fixed color limits of the field."""
        self.centerline["display"] = self.values[self.field][self.index]
        self.line_actor.mapper.scalar_range = self.limits[self.field]
        self.line_actor.mapper.lookup_table.cmap = self.FIELDS[self.field][1]
        self.scalar_bar.SetTitle(self.FIELDS[self.field][0])
        self.marker.update([self.times[self.index]], [self.flux[self.index] * 1e6])
        self.plotter.add_text(
            f"t = {self.times[self.index]:.3f} s\n"
            f"{self.FIELDS[self.field][0]}\n"
            f"Q = {self.flux[self.index] * 1e6:.1f} mL/s",
            position="upper_left",
            font_size=11,
            color="white",
            name="current-time",
        )
        self.plotter.render()

    def set_time(self, index: int) -> None:
        """Show a saved time sample."""
        self.index = int(np.clip(index, 0, len(self.times) - 1))
        self.update()

    def set_field(self, field: str) -> None:
        """Show the section-mean velocity or the pressure."""
        if field not in self.FIELDS:
            raise ValueError(f"Unknown field: {field}")
        self.field = field
        self.update()

    def set_opacity(self, opacity: float) -> None:
        """Change the opacity of the lumen surface."""
        self.opacity = float(np.clip(opacity, 0, 1))
        self.anatomy_actor.prop.opacity = self.opacity
        self.plotter.render()

    def reset_camera(self) -> None:
        """Frame the lumen from the front, turned and tilted as in 3D.

        The camera looks from the patient's anterior side with the superior
        direction up, then turns 30 degrees about the vertical and tilts 25.
        """
        center = np.asarray(self.surface.center)
        self.plotter.camera_position = [
            tuple(center - [0.0, 1.0, 0.0]),
            tuple(center),
            (0.0, 0.0, 1.0),
        ]
        self.plotter.reset_camera()
        self.plotter.camera.Zoom(0.85)
        self.plotter.camera.Azimuth(30)
        self.plotter.camera.Elevation(25)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def screenshot(self, path: Path) -> NDArray[np.uint8]:
        """Save the rendered view and return its pixels."""
        self.plotter.render()
        return cast(NDArray[np.uint8], np.asarray(self.plotter.screenshot(str(path))))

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
        values = self.values[self.field][frames]
        self.limits[self.field] = (float(values.min()), float(values.max()))
        path.parent.mkdir(parents=True, exist_ok=True)
        writer: Any = imageio.get_writer(
            path, fps=frames_per_second, codec="libx264", macro_block_size=4
        )
        with writer:
            for index in frames:
                self.set_time(int(index))
                writer.append_data(np.asarray(self.plotter.screenshot()))
        return {
            "movie": str(path),
            "field": self.field,
            "frames": len(frames),
            "times_s": [float(self.times[frames[0]]), float(self.times[frames[-1]])],
            "color_limits": self.limits[self.field],
        }
