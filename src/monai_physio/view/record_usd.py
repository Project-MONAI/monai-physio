"""Screenshots and movies of a USD file, rendered offscreen.

:class:`RecordUSD` shows a file as ``monai-physio-view`` does, starting with the
first view that the file asks for, and adds what a picture needs to stand on its
own: a scalar bar, the time, a caption and, for a flow simulation, the inflow.
It needs the ``view`` extra and a GPU; movies also need ``imageio-ffmpeg``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Self, Union

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pxr import Usd

from ..monai_physio_base import MONAIPhysioBase
from ..process_flow_boundaries import ProcessFlowBoundaries
from ..usd_schema import attribute_name, read_attributes
from .overlay import FrameOverlay
from .process_usd_source import ProcessUSDSource
from .visualize_base import Camera
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_usd import VisualizeUSD

if TYPE_CHECKING:
    from .viewer_newton import ViewerNewton


class RecordUSD(MONAIPhysioBase):
    """Render a USD file to images and MP4 movies.

    :attr:`viewer` is the viewer that draws the file; change its cutting plane,
    cameras and layers as in a window. A picture has one scalar bar: that of the cut
    face, else of the first flow or motion shown, else of the surfaces.

    Example:
        >>> with RecordUSD("aorta_flow.usd", caption="Rigid wall") as record:
        ...     record.show_field("pressure_pa")
        ...     record.screenshot("peak_pressure.png")
        ...     record.show_flow("streamlines")
        ...     record.record_movie("speed.mp4")
    """

    #: Field -> title of the scalar bar, factor from the unit of the file to the
    #: shown one, and format of the labels. Other fields are shown as they are.
    TITLES: ClassVar[dict[str, tuple[str, float, str]]] = {
        "pressure_pa": ("Pressure (mmHg)", 1.0 / ProcessFlowBoundaries.MMHG_PA, "%.1f"),
        "mean_velocity_m_s": ("Section-mean velocity (m/s)", 1.0, "%.2f"),
        "displacement_m": ("Wall displacement (mm)", 1e3, "%.2f"),
    }
    #: Fields that a picture shows over the range of its moment. The pressure drop
    #: along a vessel is small beside the change of the pressure over a beat.
    PER_MOMENT: ClassVar[tuple[str, ...]] = ("pressure_pa",)
    #: Frames drawn before a picture of particles, which start at their seeds.
    _PARTICLE_FRAMES = 200

    def __init__(
        self,
        usd_file: Union[str, Path],
        *,
        caption: str = "",
        size: tuple[int, int] = (1280, 720),
    ) -> None:
        """Open the file as it asks to be shown first.

        Args:
            usd_file: File to show.
            caption: Text at the lower left of every picture.
            size: Width and height of the pictures [pixels].
        """
        # Newton is an optional dependency.
        from .viewer_newton import ViewerNewton

        super().__init__(class_name=self.__class__.__name__)
        self.caption = caption
        self._source = ProcessUSDSource(usd_file)
        self.viewer: ViewerNewton = ViewerNewton(
            self._source.layers(), headless=True, width=size[0], height=size[1]
        )
        self.viewer.show_first_view(self._source.first_view)
        # Pictures are of the time that is set, not of the time that passes.
        self.viewer.set_playing(False)
        self._particles_spread = False
        #: Simulated time of time 0 of the file [s].
        self.start_s = 0.0
        self._inflow: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None
        self._read_simulation(Usd.Stage.Open(str(usd_file)))

    def _read_simulation(self, stage: Usd.Stage) -> None:
        """Read the inflow and the start time of the simulation, if it has one."""
        name = attribute_name("PhysioConditionAPI", "flow_m3_s")
        for prim in stage.Traverse():
            simulation = read_attributes(prim, "PhysioSimulationAPI")
            self.start_s = simulation.get("start_time_s", self.start_s)
            flow = prim.GetAttribute(name)
            if not flow or not flow.GetNumTimeSamples():
                continue
            codes = flow.GetTimeSamples()
            self._inflow = (
                np.array(codes) / stage.GetTimeCodesPerSecond(),
                np.array([flow.Get(code) for code in codes]),
            )
            return

    def __enter__(self) -> Self:
        """Return the recorder itself."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the viewer."""
        self.close()

    def close(self) -> None:
        """Close the viewer and the file."""
        self.viewer.close()
        self._source.close()

    @property
    def _surfaces(self) -> Optional[VisualizeUSD]:
        """The surfaces of the file."""
        layers = [x for x in self.viewer.layers if isinstance(x, VisualizeUSD)]
        return layers[0] if layers else None

    @property
    def _flows(self) -> list[VisualizeFlowUSD]:
        """The flow fields of the file."""
        return [x for x in self.viewer.layers if isinstance(x, VisualizeFlowUSD)]

    def show_field(self, field: str) -> None:
        """Color the surfaces by a field of the file, without the flow.

        A picture of a field in :attr:`PER_MOMENT` spans the values of its
        moment, and of another field the values of every frame.

        Raises:
            ValueError: If no surface has the field.
        """
        surfaces = self._surfaces
        if surfaces is None or field not in surfaces.fields:
            raise ValueError(f"No surface has the field {field}")
        for flow in self._flows:
            flow.set_mode("none")
            flow.set_cut_face("")
        surfaces.set_opacity(None)
        surfaces.set_field(field)
        if field in self.PER_MOMENT:
            surfaces.set_range("current frame")

    def show_flow(self, mode: str = "streamlines", wall_opacity: float = 0.3) -> None:
        """Show the flow, colored by speed, inside translucent surfaces.

        Args:
            mode: ``"streamlines"``, ``"arrows"`` or ``"particles"``.
            wall_opacity: Largest opacity of the surfaces, which get their USD
                color.

        Raises:
            ValueError: If the file has no flow field.
        """
        if not any(flow.quantity == "velocity" for flow in self._flows):
            raise ValueError("The file has no flow field")
        for flow in self._flows:
            flow.set_mode(mode if flow.quantity == "velocity" else "none")
            flow.set_cut_face("")
        if self._surfaces is not None:
            self._surfaces.set_field(VisualizeUSD.USD_COLOR)
            self._surfaces.see_through(wall_opacity)
        self._particles_spread = False

    def show_cut(
        self,
        field: str = "velocity_m_s",
        origin_mm: Optional[Sequence[float]] = None,
        normal: Sequence[float] = (0.0, 0.0, 1.0),
        arrows: int = 200,
        wall_opacity: float = 0.3,
    ) -> None:
        """Show a cross-section of the flow, colored by a field, with arrows on it.

        The surfaces stay whole and translucent. Those that have the field are
        colored by it over the same range; the others get their USD color.

        Args:
            field: Field at the vertices of the flow mesh.
            origin_mm: A point on the plane [LPS mm]; the plane of the file, which
                the viewer places through the center otherwise, when omitted.
            normal: Normal of the plane at *origin_mm*, in LPS axes.
            arrows: Number of velocity arrows; 0 draws none.
            wall_opacity: Largest opacity of the surfaces.

        Raises:
            ValueError: If the file has no flow mesh, or none with such a field.
        """
        # Only tetrahedra have a cross-section.
        meshes = [flow for flow in self._flows if flow.cut_fields]
        if not meshes:
            raise ValueError("The file has no flow field")
        if not any(field in flow.cut_fields for flow in meshes):
            offered = sorted({name for flow in meshes for name in flow.cut_fields})
            raise ValueError(f"cut_face must be one of {offered}")
        for flow in self._flows:
            if field not in flow.cut_fields:
                flow.set_cut_face("")
                flow.set_mode("none")
                continue
            flow.set_cut_face(field)
            flow.set_seeding("cutting plane")
            flow.set_mode("arrows" if arrows else "none")
            if arrows:
                flow.set_arrows(arrows, flow.arrow_scale_s)
        plane = self.viewer.cutting_plane
        plane.enabled = False
        if origin_mm is not None:
            plane.set_plane(1e-3 * np.asarray(origin_mm), np.asarray(normal))
        surfaces = self._surfaces
        if surfaces is not None:
            colored = field in surfaces.fields
            surfaces.set_field(field if colored else VisualizeUSD.USD_COLOR)
            if colored and field in self.PER_MOMENT:
                surfaces.set_range("current frame")
            surfaces.see_through(wall_opacity)

    def set_camera(self, azimuth: float = 0.0, elevation: float = 0.0) -> None:
        """Frame the first layer from the front, turned and tilted [degrees]."""
        layer: Any = self.viewer.layers[0]
        lower, upper = layer.bounds()
        camera = Camera.framing(lower, upper, azimuth, elevation)
        layer.cameras["record"] = camera
        self.viewer.pick_camera("record")

    def _render(self) -> NDArray[np.uint8]:
        """Draw the current time and return it with its overlay."""
        viewer = self.viewer
        flows = [flow for flow in self._flows if flow.shows_speed]
        if any(flow.mode == "particles" for flow in flows):
            if not self._particles_spread:
                viewer.run(frames=self._PARTICLE_FRAMES)
            self._particles_spread = True
        viewer.frame()
        header = f"t = {self.start_s + viewer.time_s:.3f} s"
        inflow = None
        if self._inflow is not None:
            times, values = self._inflow
            shown = int(np.searchsorted(times, viewer.time_s + 1e-9, "right")) - 1
            shown = max(shown, 0)
            header += f"\nQ = {values[shown] * 1e6:.1f} mL/s"
            inflow = (self.start_s + times, values, shown)
        bar: dict[str, Any] = {}
        surfaces = self._surfaces
        colored = [] if surfaces is None else surfaces.colored_surfaces()
        cut = next((flow for flow in self._flows if flow.cut_face), None)
        if cut is not None and not cut.cuts_velocity:
            title, factor, label_format = self.TITLES.get(
                cut.cut_face, (cut.cut_face, 1.0, "%.3g")
            )
            low, high = cut.cut_limits()
            bar = {
                "title": title,
                "colormap": cut.cut_colormap(),
                "limits": (factor * low, factor * high),
                "label_format": label_format,
            }
        elif flows:
            label, colormap, limits = (cut or flows[0]).legend()
            bar = {
                "title": label.capitalize(),
                "colormap": colormap,
                "limits": limits,
                "label_format": "%.2f",
            }
        elif surfaces is not None and colored:
            look = surfaces.look(colored[0])
            title, factor, label_format = self.TITLES.get(
                look.field, (surfaces.fields[look.field][0], 1.0, "%.3g")
            )
            low, high = surfaces.display_limits(colored[0])
            bar = {
                "title": title,
                "colormap": surfaces.colormap_name(colored[0]),
                "limits": (factor * low, factor * high),
                "label_format": label_format,
            }
        return FrameOverlay(viewer.pixels()).compose(
            header=header, caption=self.caption, inflow=inflow, **bar
        )

    def screenshot(
        self, path: Union[str, Path], time_s: Optional[float] = None
    ) -> NDArray[np.uint8]:
        """Save a picture and return its pixels.

        Args:
            path: Image file to write.
            time_s: Time on the clock of the file; the shown one when omitted.
        """
        if time_s is not None:
            self.viewer.set_time(time_s)
        pixels = self._render()
        Image.fromarray(pixels).save(path)
        return pixels

    def record_movie(
        self, path: Union[str, Path], frames_per_second: float = 10.0
    ) -> dict[str, Any]:
        """Write every frame of the file as an MP4, then return to the shown time.

        A color means the same in the whole movie: a range that spans the shown
        frame in pictures spans every frame here.

        Returns:
            The path, the number of frames, and the first and last time [s] of
            the simulation.
        """
        import imageio.v2 as imageio

        shown_s = self.viewer.time_s
        surfaces = self._surfaces
        looks = [] if surfaces is None else [mesh.look for mesh in surfaces.meshes]
        per_moment = [look for look in looks if look.range_mode == "current frame"]
        times = self.viewer.frame_times()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        try:
            for look in per_moment:
                look.range_mode = "all frames"
            writer: Any = imageio.get_writer(
                path, fps=frames_per_second, codec="libx264", macro_block_size=4
            )
            with writer:
                for time_s in times:
                    self.viewer.set_time(float(time_s))
                    writer.append_data(self._render())
        finally:
            for look in per_moment:
                look.range_mode = "current frame"
            self.viewer.set_time(shown_s)
        return {
            "movie": str(path),
            "frames": len(times),
            "times_s": [
                float(self.start_s + times[0]),
                float(self.start_s + times[-1]),
            ],
        }
