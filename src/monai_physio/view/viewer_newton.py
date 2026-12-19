"""Newton viewer: draw visualizer layers with ViewerGL or ViewerRTX.

:class:`ViewerNewton` needs the ``view`` extra (``pip install
monai-physio[view]``); ViewerRTX also needs ``view-rtx``. ViewerGL starts in
about a second and is the default. ViewerRTX path-traces with ambient
occlusion and shadows but is slower per frame and has a first-run shader
compile; it is a separate window, so the renderer is chosen at construction.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray

from .interactor import TrackballInteractor, view_ray
from .panels import (
    about_panel,
    cutting_panel,
    flow_panel,
    scalar_bar,
    scene_panel,
    time_panel,
    view_panel,
)
from .process_cutting_plane import CuttingTarget, ProcessCuttingPlane
from .viewer_base import ViewerBase
from .visualize_base import VisualizeBase
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_usd import VisualizeUSD

if find_spec("newton") is None:
    raise ImportError(
        "ViewerNewton needs Newton. Install it with: pip install monai-physio[view]"
    )

#: Title of the window and of its panel.
APP_NAME = "MONAI-Physio Viewer"

#: ViewerRTX lights added by this module: a hidden carrier mesh instance whose
#: transform aims its child distant light, and a dome light. Intensities, angle
#: and starting direction are those of ViewerRTX's default environment.
_CARRIER_MESH, _CARRIER = "monai_physio_light_carrier_mesh", "monai_physio_light"
_DOME_LIGHT, _DISTANT_LIGHT = "monai_physio_dome_light", "distant_light"
_DOME_INTENSITY, _DISTANT_INTENSITY, _DISTANT_ANGLE = 150.0, 900.0, 0.53
_DEFAULT_LIGHT_DIRECTION = (-0.35355339, -0.70710678, -0.61237244)
_CARRIER_POINTS = np.array([[0, 0, 0], [1e-4, 0, 0], [0, 1e-4, 0]], dtype=np.float32)
#: Color of a ViewerRTX mesh that is given none.
_RTX_DEFAULT_COLOR = (0.7, 0.7, 0.7)
#: Color of ViewerRTX arrows whose own colors are shown as spheres.
_RTX_ARROW_COLOR = (0.9, 0.9, 0.9)
#: Opacity of the USD surfaces while a flow is shown inside them.
_FLOW_WALL_OPACITY = 0.2

#: Colormap texture size: height 16 because Newton ignores single-row textures.
_COLORMAP_ROWS, _COLORMAP_COLUMNS = 16, 256


@wp.kernel
def _scalar_uv_kernel(
    scalars: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    uvs: wp.array(dtype=wp.vec2),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    # Texel centers, so the ends of the colormap are not blended with the wrapped
    # opposite end.
    texel = wp.clamp(scalars[index], 0.0, 1.0) * float(_COLORMAP_COLUMNS - 1)
    uvs[index] = wp.vec2((texel + 0.5) / float(_COLORMAP_COLUMNS), 0.5)


class _NewtonTarget:
    """The drawing calls of a visualizer, forwarded to a Newton viewer."""

    def __init__(self, viewer: Any, *, rtx: bool = False) -> None:
        self.viewer = viewer
        self._rtx = rtx
        self._textures: dict[str, NDArray[np.uint8]] = {}
        self._uvs: dict[str, Any] = {}
        #: Per mesh name: the colormap, scalars and texture object last sent to RTX.
        self._rtx_sent: dict[str, tuple[str, NDArray[np.float32], Any]] = {}
        #: Per mesh name: the fixed color, opacity and texture object last sent
        #: to RTX, and whether that was in the frame the mesh was first drawn.
        self._rtx_flat: dict[str, tuple[Any, Any, NDArray[np.uint8], bool]] = {}
        #: Names drawn as colored spheres instead of colored segments with RTX.
        self._beads: set[str] = set()

    def _texture(self, colormap: str) -> NDArray[np.uint8]:
        """Return one array object per colormap; Newton reuses a texture by identity."""
        if colormap not in self._textures:
            from matplotlib import colormaps

            row = colormaps[colormap](np.linspace(0.0, 1.0, _COLORMAP_COLUMNS))[:, :3]
            self._textures[colormap] = np.repeat(
                (row[None] * 255).astype(np.uint8), _COLORMAP_ROWS, axis=0
            )
        return self._textures[colormap]

    def _rtx_uvs(self, name: str, points: Any) -> Any:
        """Texture coordinates for a mesh drawn in a fixed color with ViewerRTX.

        ViewerRTX can color a mesh by scalars later only if the mesh had
        texture coordinates when it was first drawn.
        """
        uvs = self._uvs.get(name)
        if uvs is None or uvs.shape[0] != points.shape[0]:
            uvs = self._uvs[name] = wp.zeros(
                points.shape[0], dtype=wp.vec2, device=points.device
            )
        return uvs

    def _rtx_color_texture(
        self,
        name: str,
        color: Optional[tuple[float, float, float]],
        opacity: Optional[float],
    ) -> NDArray[np.uint8]:
        """Texture of one color for a mesh drawn in a fixed color with ViewerRTX.

        ViewerRTX applies a new color or opacity to a known mesh only when
        the texture object changes, so the color is sent as a texture that is
        replaced whenever the color or the opacity changes. It is also
        replaced once after the mesh was first drawn: ViewerRTX draws a
        translucent mesh black with the material of its first frame.
        """
        sent = self._rtx_flat.get(name)
        if sent is None or sent[:2] != (color, opacity) or sent[3]:
            rgb = np.asarray(_RTX_DEFAULT_COLOR if color is None else color)
            texture = np.empty((_COLORMAP_ROWS, _COLORMAP_ROWS, 3), dtype=np.uint8)
            texture[:] = (rgb * 255).astype(np.uint8)
            sent = self._rtx_flat[name] = (color, opacity, texture, sent is None)
        return sent[2]

    def _rtx_texture(self, name: str, colormap: str, scalars: Any) -> Any:
        """Return the texture object that makes ViewerRTX apply a mesh's new colors.

        ViewerRTX updates the texture coordinates of a known mesh only when
        the texture object changes, so a mesh whose scalars or colormap
        changed gets a new copy of the colormap texture.
        """
        values = scalars.numpy()
        sent = self._rtx_sent.get(name)
        if (
            sent is None
            or sent[0] != colormap
            or sent[1].shape != values.shape
            or not np.array_equal(sent[1], values)
        ):
            sent = (colormap, values, self._texture(colormap).copy())
            self._rtx_sent[name] = sent
        return sent[2]

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        scalars: Optional[Any] = None,
        colormap: Optional[str] = None,
        color: Optional[tuple[float, float, float]] = None,
        opacity: Optional[float] = None,
        dynamic: bool = False,
        hidden: bool = False,
        backface_culling: bool = True,
    ) -> None:
        """Draw a mesh, colored by ``scalars`` through ``colormap`` if given."""
        if scalars is None:
            self.viewer.log_mesh(
                name,
                points,
                indices,
                uvs=self._rtx_uvs(name, points) if self._rtx else None,
                texture=(
                    self._rtx_color_texture(name, color, opacity) if self._rtx else None
                ),
                color=color,
                opacity=opacity,
                dynamic=dynamic,
                hidden=hidden,
                backface_culling=backface_culling,
            )
            return
        if colormap is None:
            raise ValueError("scalars need a colormap")
        uvs = self._uvs.get(name)
        if uvs is None or uvs.shape[0] != scalars.shape[0]:
            uvs = self._uvs[name] = wp.empty(
                scalars.shape[0], dtype=wp.vec2, device=scalars.device
            )
        wp.launch(_scalar_uv_kernel, dim=scalars.shape[0], inputs=[scalars, uvs])
        self.viewer.log_mesh(
            name,
            points,
            indices,
            uvs=uvs,
            texture=(
                self._rtx_texture(name, colormap, scalars)
                if self._rtx
                else self._texture(colormap)
            ),
            opacity=opacity,
            dynamic=dynamic,
            hidden=hidden,
            backface_culling=backface_culling,
        )
        self._enable_texture(name)

    def _enable_texture(self, name: str) -> None:
        """Turn on the texture of an OpenGL mesh.

        ViewerGL's ``log_mesh`` loads the texture but leaves it disabled, so
        the material's texture flag is set here. ViewerRTX needs nothing.
        """
        objects = getattr(self.viewer, "objects", None)
        mesh = objects.get(self.viewer._qualify(name)) if objects else None
        if mesh is not None and getattr(mesh, "texture_id", None) is not None:
            roughness, metallic, specular, _ = mesh.material
            mesh.material = (roughness, metallic, specular, 1.0)
            mesh.color = (1.0, 1.0, 1.0)

    def log_points(
        self,
        name: str,
        points: Any,
        radii: Any = None,
        colors: Any = None,
        hidden: bool = False,
    ) -> None:
        """Draw a point cloud; ViewerGL takes colors as an array only."""
        if isinstance(colors, tuple):
            colors = wp.full(
                points.shape[0], wp.vec3(*colors), dtype=wp.vec3, device=points.device
            )
        self.viewer.log_points(name, points, radii, colors, hidden=hidden)

    def log_lines(
        self,
        name: str,
        starts: Any,
        ends: Any,
        colors: Any,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        """Draw line segments.

        ViewerRTX rebuilds one prim per segment whenever a color changes
        (seconds per thousand segments), but draws a hundred thousand colored
        points in tens of milliseconds. So with it, segments that have a color
        each are drawn as a sphere of radius ``width`` at each segment start.
        """
        if self._beaded(name, starts, width, colors, hidden):
            return
        self.viewer.log_lines(name, starts, ends, colors, width=width, hidden=hidden)

    def _beaded(
        self, name: str, points: Any, radius: float, colors: Any, hidden: bool
    ) -> bool:
        """With ViewerRTX, draw (or hide) the colored spheres that stand in
        for per-segment colors; return whether there are such spheres."""
        if not self._rtx:
            return False
        if isinstance(colors, wp.array) and not hidden:
            self._beads.add(name)
        if name not in self._beads:
            return False
        self.viewer.log_points(
            name,
            points,
            radius,
            colors if isinstance(colors, wp.array) else None,
            hidden=hidden,
        )
        return True

    def log_arrows(
        self,
        name: str,
        starts: Any,
        ends: Any,
        colors: Any,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        """Draw arrows.

        With ViewerRTX, arrows that have a color each are drawn in one color
        with a sphere of their own color at each start; see :meth:`log_lines`.
        """
        if self._beaded(f"{name}/colors", starts, 2.0 * width, colors, hidden):
            colors = _RTX_ARROW_COLOR
        self.viewer.log_arrows(name, starts, ends, colors, width=width, hidden=hidden)


class ViewerNewton(ViewerBase):
    """Draw visualizer layers in a Newton window, or offscreen."""

    RENDERERS = ("gl", "rtx")

    def __init__(
        self,
        layers: Sequence[VisualizeBase],
        *,
        renderer: str = "gl",
        headless: bool = False,
        width: int = 1280,
        height: int = 720,
        loop: bool = True,
        line_width: Optional[float] = None,
    ) -> None:
        """Open the viewer.

        Args:
            layers: Visualizers to draw.
            renderer: ``"gl"`` (OpenGL, default) or ``"rtx"`` (ray traced).
            headless: Render offscreen, for screenshots.
            width: Window width [pixels].
            height: Window height [pixels].
            loop: Wrap around at the end of the clock while playing.
            line_width: Width [pixels] of every drawn line with ``"gl"``;
                Newton's default when omitted.
        """
        super().__init__(layers, loop=loop)
        if renderer not in self.RENDERERS:
            raise ValueError(f"renderer must be one of {self.RENDERERS}")
        import newton.viewer as newton_viewer

        self.viewer: Any
        if renderer == "rtx":
            if find_spec("ovrtx") is None or find_spec("ovstage") is None:
                raise ImportError(
                    "The RTX renderer needs ovrtx. Install it with: "
                    "pip install monai-physio[view-rtx], or use the OpenGL "
                    "renderer (monai-physio-view --opengl)"
                )
            # No Newton lights: this class adds its own, which it can aim.
            self.viewer = newton_viewer.ViewerRTX(
                width=width, height=height, headless=headless, environment="none"
            )
        else:
            # The sidebar gui, as ViewerRTX has, so both show the same panel.
            self.viewer = newton_viewer.ViewerGL(
                width=width, height=height, headless=headless, legacy_gui=True
            )
        self.renderer = renderer
        # Nothing here is a Newton simulation, so its wind panel would do nothing.
        self.viewer.wind = None
        if line_width is not None and renderer == "gl":
            self.viewer.renderer.line_width = float(line_width)
        self.camera_name: Optional[str] = None
        self._headless = headless
        #: The interactor, ``None`` before it is installed, ``False`` if unsupported.
        self._interactor: Any = None
        self._paneled = False
        #: The layer (its index among the USD layers) and the surface (``None``:
        #: all of them) that the scene panel edits.
        self.selection: tuple[int, Optional[str]] = (0, None)
        self._light_direction = np.array(_DEFAULT_LIGHT_DIRECTION)
        self._light_carrier: Optional[tuple[Any, Any]] = None
        self._light_authored = False
        self._light_warned = False
        self._space_down = False
        self._target = _NewtonTarget(self.viewer, rtx=renderer == "rtx")
        self.cutting_plane = ProcessCuttingPlane()
        self._cut_target = CuttingTarget(self._target, self.cutting_plane)
        self._last_frame_s = time.perf_counter()
        if not headless:
            self.viewer.register_ui_callback(self._overlays, "free")
        if self.cameras:
            self.pick_camera(next(iter(self.cameras)))
        self._reveal_flow()

    def _reveal_flow(self) -> None:
        """Make the USD surfaces translucent while a flow is shown inside them.

        Called when a flow is turned on or off, so an opacity chosen
        afterwards in the scene panel is kept.
        """
        flows = [layer for layer in self.layers if isinstance(layer, VisualizeFlowUSD)]
        if not flows:
            return
        flowing = any(flow.mode != "none" for flow in flows)
        for layer in self.layers:
            if isinstance(layer, VisualizeUSD):
                layer.set_opacity(_FLOW_WALL_OPACITY if flowing else None)

    def pick_camera(self, name: str) -> None:
        """Look through a named viewpoint of the layers."""
        camera = self.cameras.get(name)
        if camera is None:
            raise ValueError(f"Unknown camera: {name}")
        self.camera_name = name
        self.viewer.set_camera(wp.vec3(*camera.position), camera.pitch, camera.yaw)
        if camera.target is not None:
            self.viewer.camera.set_pivot(camera.target)
        else:
            self.viewer.camera.sync_pivot_to_view()

    def frame(self) -> None:
        """Advance the clock by the real time since the last call and draw."""
        if not self._headless:
            if self._interactor is None:
                self._install_interactor()
            if not self._paneled:
                self._install_panel()
            self._poll_spacebar()
        now = time.perf_counter()
        self.step(now - self._last_frame_s)
        self._last_frame_s = now
        self.viewer.begin_frame(self.time_s)
        plane = self.cutting_plane
        for layer in self.layers:
            if isinstance(layer, VisualizeFlowUSD):
                if plane.enabled:
                    layer.set_seed_plane(plane.origin, plane.normal)
                else:
                    layer.set_seed_plane(None)
        self.draw(self._cut_target)
        self._cut_target.draw_plane()
        if self.renderer == "rtx":
            self._log_rtx_light()
        self.viewer.end_frame()

    def run(self, frames: Optional[int] = None) -> None:
        """Draw until the window closes, or for a number of frames."""
        count = 0
        while self.viewer.is_running() and (frames is None or count < frames):
            self.frame()
            count += 1

    def _install_interactor(self) -> None:
        """Steer with the mouse like VTK's trackball camera, once the gui exists.

        ViewerGL creates its gui with the window; ViewerRTX creates it when it
        opens the window at the first frame, so this runs from :meth:`frame`.
        """
        if getattr(self.viewer, "gui", None) is None:
            return
        problem = TrackballInteractor.unsupported(self.viewer)
        if problem is None:
            self._interactor = TrackballInteractor(self.viewer)
        else:
            # Newton's internals moved: keep its own navigation and say so once.
            self._interactor = False
            self.log_warning(
                "VTK-style mouse controls are unavailable with this Newton "
                "version (%s); using Newton's navigation: middle drag orbits, "
                "Shift+middle pans, the wheel zooms.",
                problem,
            )

    def _install_panel(self) -> None:
        """Show this viewer's panel instead of Newton's sidebar, once the gui exists.

        Newton's sidebar has a fixed title and fixed sections for a physics
        simulation (pause rendering, example and rendering options, its own
        navigation keys), and no public way to change them, so the method
        that draws it is replaced. If a Newton version draws its sidebar
        differently, the panels are added to Newton's sidebar instead.
        """
        gui = getattr(self.viewer, "gui", None)
        if gui is None:
            return
        self._paneled = True
        import pyglet

        for window in pyglet.app.windows:
            window.set_caption(APP_NAME)
        if callable(getattr(gui, "_render_left_panel", None)):
            gui._render_left_panel = self._panel
        else:
            self.viewer.register_ui_callback(self._panels, "panel")
            self.log_warning(
                "This Newton version draws its sidebar differently; the %s "
                "panels are shown inside Newton's sidebar.",
                APP_NAME,
            )

    def _panel(self) -> None:
        """Draw the window that holds the panels, at the left edge at first."""
        from imgui_bundle import imgui

        unit = imgui.get_font_size()
        height = imgui.get_io().display_size.y
        first = imgui.Cond_.first_use_ever.value
        imgui.set_next_window_pos(imgui.ImVec2(10.0, 10.0), first)
        imgui.set_next_window_size(imgui.ImVec2(28.0 * unit, height - 20.0), first)
        if imgui.begin(APP_NAME)[0]:
            self._panels(imgui)
        imgui.end()

    def _poll_spacebar(self) -> None:
        """Place the light when the spacebar goes down (Newton's public key query)."""
        down = bool(self.viewer.is_key_down("space"))
        if down and not self._space_down:
            self.place_light()
        self._space_down = down

    def place_light(self) -> None:
        """Move the light to the camera and hold it there until the next call.

        The light then shines along the camera's current view direction, from
        the camera's position (it is a distant light, so only the direction
        matters), and no longer follows the camera as it moves.
        """
        front = np.array(self.viewer.camera.get_front(), dtype=np.float64)
        self._light_direction = front / np.linalg.norm(front)
        if self.renderer == "gl":
            # ViewerGL has no public light control; its sun direction points
            # from the scene toward the light.
            if hasattr(self.viewer.renderer, "_sun_direction"):
                sun = (-self._light_direction).astype(np.float32)
                self.viewer.renderer._sun_direction = sun
            elif not self._light_warned:
                self._light_warned = True
                self.log_warning(
                    "Placing the light is unavailable with this Newton version "
                    "and the OpenGL renderer; use the RTX renderer."
                )

    def _log_rtx_light(self) -> None:
        """Aim ViewerRTX's light through Newton's public instance transforms.

        The viewer is created without Newton's lights. A hidden carrier mesh
        instance is logged every frame; in the first frame, while ViewerRTX
        still builds its USD stage, a distant light is authored as the
        carrier's child (and a dome light beside it), so the carrier's
        transform aims the light.
        """
        device = wp.get_device()
        if self._light_carrier is None:
            self._light_carrier = (
                wp.array(_CARRIER_POINTS, dtype=wp.vec3, device=device),
                wp.array([0, 1, 2], dtype=wp.int32, device=device),
            )
        points, indices = self._light_carrier
        self.viewer.log_mesh(_CARRIER_MESH, points, indices, hidden=True)
        # A distant light shines along its local -Z axis.
        rotation = wp.quat_between_vectors(
            wp.vec3(0.0, 0.0, -1.0), wp.vec3(*self._light_direction)
        )
        transform = wp.array(
            [wp.transform(wp.vec3(0.0, 0.0, 0.0), rotation)],
            dtype=wp.transform,
            device=device,
        )
        self.viewer.log_instances(_CARRIER, _CARRIER_MESH, transform, None, None, None)
        if not self._light_authored:
            self._author_rtx_lights()
            self._light_authored = True

    def _author_rtx_lights(self) -> None:
        """Add the dome and distant lights to ViewerRTX's stage, in its first frame."""
        from pxr import UsdLux

        stage = self.viewer.stage
        carriers = [
            prim.GetPath()
            for prim in stage.Traverse()
            if prim.GetParent().GetName() == _CARRIER
        ]
        if not carriers:
            raise RuntimeError("ViewerRTX did not create the light carrier prim")
        carrier = carriers[0]
        dome = UsdLux.DomeLight.Define(
            stage, carrier.GetParentPath().GetParentPath().AppendChild(_DOME_LIGHT)
        )
        dome.GetIntensityAttr().Set(_DOME_INTENSITY)
        distant = UsdLux.DistantLight.Define(stage, carrier.AppendChild(_DISTANT_LIGHT))
        distant.GetIntensityAttr().Set(_DISTANT_INTENSITY)
        distant.GetAngleAttr().Set(_DISTANT_ANGLE)

    def pixels(self) -> NDArray[np.uint8]:
        """Return the last drawn frame as an image array."""
        return np.asarray(self.viewer.get_frame().numpy(), dtype=np.uint8)

    def screenshot(self, path: Path) -> None:
        """Save the current view to an image file."""
        from PIL import Image

        Image.fromarray(self.pixels()).save(path)

    def close(self) -> None:
        """Close the window."""
        self.viewer.close()

    def _panels(self, imgui: Any) -> None:
        """The scene, flow (one per flow layer), time, cutting plane, view and
        about panels."""
        layers = [layer for layer in self.layers if isinstance(layer, VisualizeUSD)]
        if layers:
            self.selection = scene_panel(imgui, layers, self.selection)
        flows = [layer for layer in self.layers if isinstance(layer, VisualizeFlowUSD)]
        changed = False
        for number, flow in enumerate(flows, start=1):
            suffix = f" {number}" if len(flows) > 1 else ""
            changed |= flow_panel(imgui, flow, f"Flow{suffix}")
        if changed:
            self._reveal_flow()
        time_panel(imgui, self)
        cutting_panel(imgui, self.cutting_plane)
        camera = view_panel(imgui, list(self.cameras))
        if camera is not None:
            self.pick_camera(camera)
        about_panel(imgui)

    def _overlays(self, imgui: Any) -> None:
        """Probe on Ctrl+click, and draw the scalar bars.

        One bar is that of the selected surface if it is colored by a value,
        else of the first surface that is; one is the speed of the first flow
        layer that shows its flow.
        """
        self._probe_on_click(imgui)
        bars: list[tuple[str, str, tuple[float, float]]] = []
        layers = [layer for layer in self.layers if isinstance(layer, VisualizeUSD)]
        colored: list[tuple[VisualizeUSD, Optional[str]]] = [
            (usd, name) for usd in layers for name in usd.colored_surfaces()
        ]
        if colored:
            chosen = (layers[self.selection[0]], self.selection[1])
            usd, name = chosen if chosen in colored else colored[0]
            bars.append(
                (
                    usd.fields[usd.look(name).field][0],
                    usd.colormap_name(name),
                    usd.display_limits(name),
                )
            )
        for layer in self.layers:
            if isinstance(layer, VisualizeFlowUSD) and layer.mode != "none":
                label = layer.fields["speed"][0]
                bars.append((label, layer.colormap, layer.speed_limits()))
                break
        for column, (label, colormap, limits) in enumerate(bars):
            scalar_bar(imgui, label, colormap, limits, self._viewport(imgui), column)

    def _probe_on_click(self, imgui: Any) -> None:
        """Probe the surface under the mouse when it is clicked with Ctrl held.

        The ray stops at the cutting plane, so a removed part cannot be hit.
        """
        io = imgui.get_io()
        if not (io.key_ctrl and imgui.is_mouse_clicked(0)):
            return
        left, top, width, height = viewport = self._viewport(imgui)
        x, y = float(io.mouse_pos.x), float(io.mouse_pos.y)
        if not (left <= x <= left + width and top <= y <= top + height):
            return
        # ImGui owns the mouse over a panel.
        if io.want_capture_mouse:
            return
        origin, direction = view_ray(self.viewer.camera, viewport, x, y)
        span = self.cutting_plane.kept_span(origin, direction)
        if span is None:
            return
        for layer in self.layers:
            if isinstance(layer, VisualizeUSD) and layer.pick(origin, direction, *span):
                return

    def _viewport(self, imgui: Any) -> tuple[float, float, float, float]:
        """Left, top, width and height [pixels] of the 3D view in the window.

        The view is the largest rectangle of the camera's aspect ratio
        centered in the window, which is the whole window unless a fixed-size
        RTX image is letterboxed in a resized window.
        """
        size = imgui.get_io().display_size
        camera = self.viewer.camera
        aspect = float(camera.width) / max(float(camera.height), 1.0)
        width = min(float(size.x), float(size.y) * aspect)
        height = width / aspect
        return ((size.x - width) / 2.0, (size.y - height) / 2.0, width, height)


@contextmanager
def offscreen(
    layer: VisualizeBase, size: tuple[int, int], line_width: float
) -> Iterator[ViewerNewton]:
    """Open an offscreen viewer of one layer, which keeps its frame.

    Args:
        layer: Visualizer to draw alone.
        size: Frame width and height [pixels].
        line_width: Width [pixels] of drawn lines.
    """
    index = layer.index
    viewer = ViewerNewton(
        [layer], headless=True, width=size[0], height=size[1], line_width=line_width
    )
    layer.set_time(index)
    try:
        yield viewer
    finally:
        viewer.close()
