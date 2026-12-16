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

from .interactor import TrackballInteractor
from .process_cutting_plane import CuttingTarget, ProcessCuttingPlane
from .viewer_base import ViewerBase
from .visualize_base import VisualizeBase

if find_spec("newton") is None:
    raise ImportError(
        "ViewerNewton needs Newton. Install it with: pip install monai-physio[view]"
    )

#: The distant light of ViewerRTX's default environment.
_RTX_LIGHT_PATH = "/root/_RTXDistantLight"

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

    def __init__(self, viewer: Any) -> None:
        self.viewer = viewer
        self._textures: dict[str, NDArray[np.uint8]] = {}
        self._uvs: dict[str, Any] = {}

    def _texture(self, colormap: str) -> NDArray[np.uint8]:
        """Return one array object per colormap; Newton reuses a texture by identity."""
        if colormap not in self._textures:
            from matplotlib import colormaps

            row = colormaps[colormap](np.linspace(0.0, 1.0, _COLORMAP_COLUMNS))[:, :3]
            self._textures[colormap] = np.repeat(
                (row[None] * 255).astype(np.uint8), _COLORMAP_ROWS, axis=0
            )
        return self._textures[colormap]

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
            texture=self._texture(colormap),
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
        """Draw line segments."""
        self.viewer.log_lines(name, starts, ends, colors, width=width, hidden=hidden)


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
                    "pip install monai-physio[view-rtx]"
                )
            self.viewer = newton_viewer.ViewerRTX(
                width=width, height=height, headless=headless
            )
        else:
            self.viewer = newton_viewer.ViewerGL(
                width=width, height=height, headless=headless
            )
        self.renderer = renderer
        if line_width is not None and renderer == "gl":
            self.viewer.renderer.line_width = float(line_width)
        self.camera_name: Optional[str] = None
        self._headless = headless
        self._interactor: Optional[TrackballInteractor] = None
        self._target = _NewtonTarget(self.viewer)
        self.cutting_plane = ProcessCuttingPlane()
        self._cut_target = CuttingTarget(self._target, self.cutting_plane)
        self._last_frame_s = time.perf_counter()
        self._light_matrix: Optional[NDArray[np.float64]] = None
        if renderer == "rtx":
            self._write_light_with_camera()
        if not headless:
            self.viewer.register_ui_callback(self._controls, "side")
        if self.cameras:
            self.pick_camera(next(iter(self.cameras)))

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
        if self._interactor is None and not self._headless:
            self._install_interactor()
        now = time.perf_counter()
        self.step(now - self._last_frame_s)
        self._last_frame_s = now
        self.viewer.begin_frame(self.time_s)
        self.draw(self._cut_target)
        self._cut_target.draw_plane()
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
        if getattr(self.viewer, "gui", None) is not None:
            self._interactor = TrackballInteractor(self.viewer)
            window = getattr(self.viewer, "_window", None)
            if window is None:
                window = self.viewer.renderer.window
            window.push_handlers(on_key_press=self._on_key_press)

    def _on_key_press(self, symbol: int, modifiers: int) -> None:
        """Place the light at the camera when the spacebar is pressed."""
        from pyglet.window import key

        if symbol == key.SPACE and not self.viewer.gui.should_ignore_keyboard_input():
            self.place_light()

    def place_light(self) -> None:
        """Move the light to the camera and hold it there until the next call.

        The light then shines along the camera's current view direction, from
        the camera's position (it is a distant light, so only the direction
        matters), and no longer follows the camera as it moves.
        """
        camera = self.viewer.camera
        if self.renderer == "gl":
            front = np.array(camera.get_front(), dtype=np.float32)
            # The sun direction points from the scene toward the light.
            self.viewer.renderer._sun_direction = -front / np.linalg.norm(front)
        else:
            self._light_matrix = self.viewer._compute_camera_matrix()

    def _write_light_with_camera(self) -> None:
        """Write a requested light placement to ViewerRTX's stage.

        ViewerRTX writes to its stage only at the end of a frame, after any
        render in flight, where it updates the camera; the light follows the
        same path so the write is never concurrent with a render.
        """
        update_camera = self.viewer._update_ovrtx_camera

        def update() -> None:
            if self._light_matrix is not None and self.viewer._rtx is not None:
                self.viewer._write_runtime_attribute(
                    [_RTX_LIGHT_PATH],
                    "omni:xform",
                    self._light_matrix[np.newaxis, ...],
                    is_matrix=True,
                )
                self._light_matrix = None
            update_camera()

        self.viewer._update_ovrtx_camera = update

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

    def _controls(self, _ui: Any) -> None:
        """Time slider, play and loop checkboxes, and camera list."""
        from imgui_bundle import imgui

        changed, time_s = imgui.slider_float(
            "time (s)", self.time_s, self.start_s, self.end_s
        )
        if changed:
            self.set_time(time_s)
        _, self.playing = imgui.checkbox("play", self.playing)
        _, self.loop = imgui.checkbox("loop", self.loop)
        for name in self.cameras:
            if imgui.button(name):
                self.pick_camera(name)
        self._cutting_controls(imgui)

    def _cutting_controls(self, imgui: Any) -> None:
        """Enable the cutting plane and move, turn and flip it."""
        plane = self.cutting_plane
        imgui.separator()
        _, plane.enabled = imgui.checkbox("cutting plane", plane.enabled)
        if not plane.enabled:
            return
        for axis in ("x", "y", "z"):
            if imgui.button(f"{axis.upper()}##cut"):
                plane.set_axis(axis)
            imgui.same_line()
        imgui.new_line()
        reach = plane.radius
        _, plane.offset = imgui.slider_float("offset (m)", plane.offset, -reach, reach)
        _, plane.azimuth = imgui.slider_float("azimuth", plane.azimuth, -180.0, 180.0)
        _, plane.elevation = imgui.slider_float(
            "elevation", plane.elevation, -90.0, 90.0
        )
        _, plane.flipped = imgui.checkbox("flip", plane.flipped)
        _, plane.show_plane = imgui.checkbox("show plane", plane.show_plane)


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
