"""Browse the 1D trunk fields over the fixed source anatomy.

The coloured line shows section-mean values from run.py, not a 3D field.
By default this opens a PyVista window with a time slider. Run with
``--screenshot PATH`` to save one frame, or ``--movie PATH.mp4`` to record the
last beat, instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent
MMHG = 133.322
LAST_BEAT_START_S = 2.01  # Third LV ejection onset, source sample 67.


class TrunkViewer:
    """Render saved trunk velocity or pressure over translucent anatomy."""

    LABELS: ClassVar[dict[str, str]] = {
        "velocity": "Section-mean velocity (m/s)",
        "pressure": "Pressure (mmHg)",
    }

    def __init__(
        self, preparation: Path, results: Path, off_screen: bool = True
    ) -> None:
        """Load the saved fields and build the scene."""
        fields = np.load(results / "fields.npz")
        self.times: NDArray[np.float64] = fields["times_s"]
        self.flux: NDArray[np.float64] = fields["inlet_q_m3_s"]
        self.values = {
            "velocity": fields["velocity_m_s"],
            "pressure": fields["pressure_pa"] / MMHG,
        }
        self.limits = {
            k: (float(v.min()), float(v.max())) for k, v in self.values.items()
        }
        curve = np.load(preparation / "geometry.npz")["centerline_m"]
        self.line = pv.lines_from_points(curve)
        self.source = cast(pv.PolyData, pv.read(preparation / "source.vtp"))
        self.index = int(np.argmax(self.flux))
        self.field = "velocity"
        self.plotter: Any = cast(
            Any, pv.Plotter(off_screen=off_screen, window_size=[1100, 800])
        )
        self.plotter.set_background("#101c2b")
        self.anatomy_actor = self.plotter.add_mesh(
            self.source, color="#cbd6e2", opacity=0.18, smooth_shading=True
        )
        self.line["display"] = self.values[self.field][self.index]
        self.line_actor = self.plotter.add_mesh(
            self.line,
            scalars="display",
            cmap="turbo",
            line_width=11,
            render_lines_as_tubes=True,
            lighting=False,
            show_scalar_bar=False,
        )
        self.scalar_bar = self.plotter.add_scalar_bar(
            self.LABELS[self.field],
            mapper=self.line_actor.mapper,
            color="white",
            vertical=True,
            position_x=0.83,
            position_y=0.2,
            width=0.11,
            height=0.55,
            fmt="%.3g",
        )
        self.plotter.add_text(
            "Rigid sample-69 anatomy; the line shows 1D section means\n"
            "RCR outlet; rigid wall; no branch flow",
            position="lower_left",
            font_size=10,
            color="#d2dfec",
        )
        self.plotter.add_axes()
        self.reset_camera()
        self.update()

    def update(self) -> None:
        """Show the current field and time with fixed all-time color limits."""
        self.line["display"] = self.values[self.field][self.index]
        self.line_actor.mapper.scalar_range = self.limits[self.field]
        self.scalar_bar.SetTitle(self.LABELS[self.field])
        self.plotter.add_text(
            f"t = {self.times[self.index]:.3f} s\n"
            f"Q = {self.flux[self.index] * 1e6:.1f} mL/s",
            position="upper_left",
            font_size=12,
            color="white",
            name="time",
        )
        self.plotter.render()

    def set_time(self, index: int) -> None:
        """Show a saved time sample."""
        self.index = int(np.clip(index, 0, len(self.times) - 1))
        self.update()

    def set_field(self, field: str) -> None:
        """Show velocity or pressure."""
        if field not in self.LABELS:
            raise ValueError(f"Unknown field: {field}")
        self.field = field
        self.update()

    def set_opacity(self, opacity: float) -> None:
        """Change the anatomy opacity."""
        self.anatomy_actor.prop.opacity = float(np.clip(opacity, 0, 1))
        self.plotter.render()

    def reset_camera(self) -> None:
        """Frame the whole source anatomy from the front."""
        self.plotter.view_xy()
        self.plotter.reset_camera(bounds=self.source.bounds)
        self.plotter.camera.Zoom(0.78)
        self.plotter.render()

    def screenshot(self, path: Path) -> NDArray[np.uint8]:
        """Save the rendered view and return its pixels."""
        self.plotter.render()
        return cast(NDArray[np.uint8], np.asarray(self.plotter.screenshot(str(path))))


def record_movie(
    viewer: TrunkViewer, path: Path, frames_per_second: float = 30.0
) -> dict[str, Any]:
    """Write the last beat as an MP4 with color limits fixed over that beat."""
    import imageio.v2 as imageio

    indices = np.flatnonzero(viewer.times >= LAST_BEAT_START_S)[::2]
    beat = viewer.values[viewer.field][indices]
    viewer.limits[viewer.field] = (float(beat.min()), float(beat.max()))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer: Any = imageio.get_writer(
        path, fps=frames_per_second, codec="libx264", macro_block_size=4
    )
    with writer:
        for index in indices:
            viewer.set_time(int(index))
            writer.append_data(np.asarray(viewer.plotter.screenshot()))
    return {
        "movie": str(path),
        "field": viewer.field,
        "frames": len(indices),
        "duration_s": len(indices) / frames_per_second,
        "color_limits": viewer.limits[viewer.field],
    }


def main() -> None:
    """Open the viewer, save one frame or record the last beat."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preparation", type=Path, default=ROOT / "output" / "prepared"
    )
    parser.add_argument("--results", type=Path, default=ROOT / "output" / "flow")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--movie", type=Path, help="Record the last beat as MP4")
    parser.add_argument(
        "--field", choices=sorted(TrunkViewer.LABELS), default="velocity"
    )
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    viewer = TrunkViewer(
        args.preparation, args.results, off_screen=bool(args.movie or args.screenshot)
    )
    viewer.set_field(args.field)
    if args.index is not None:
        viewer.set_time(args.index)
    try:
        if args.movie:
            print(json.dumps(record_movie(viewer, args.movie.resolve()), indent=2))
        elif args.screenshot:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            viewer.screenshot(args.screenshot)
            print(json.dumps({"time_s": float(viewer.times[viewer.index])}))
        else:
            viewer.plotter.add_slider_widget(
                lambda value: viewer.set_time(round(value)),
                [0, len(viewer.times) - 1],
                value=viewer.index,
                title="Time sample",
            )
            viewer.plotter.show()
    finally:
        viewer.plotter.close()


if __name__ == "__main__":
    main()
