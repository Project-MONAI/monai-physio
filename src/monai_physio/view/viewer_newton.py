"""Newton viewer: draw visualizer layers with ViewerGL or ViewerRTX.

:class:`ViewerNewton` needs the ``view`` extra (``pip install
monai-physio[view]``); ViewerRTX also needs ``view-rtx``. ViewerGL starts in
about a second and is the default. ViewerRTX path-traces with ambient
occlusion and shadows but is slower per frame and has a first-run shader
compile; it is a separate window, so the renderer is chosen at construction.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any, ClassVar, Optional, Union

import numpy as np
import warp as wp
from numpy.typing import NDArray

from .image_slice_gl import ImageSliceGL
from .interactor import TrackballInteractor, view_ray
from .panels import Listed, ViewerPanels
from .process_control import ProcessControl
from .process_cutting_plane import CuttingTarget, ProcessCuttingPlane
from .process_usd_source import ProcessUSDSource
from .viewer_base import ViewerBase
from .visualize_arrays import VisualizeArrays
from .visualize_base import LayerTarget, TissueLook, VisualizeBase
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_image import VisualizeImage
from .visualize_image_usd import VisualizeImageUSD
from .visualize_usd import VisualizeUSD

if find_spec("newton") is None:
    raise ImportError(
        "ViewerNewton needs Newton. Install it with: pip install monai-physio[view]"
    )


@wp.kernel
def _scalar_uv_kernel(
    scalars: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    columns: wp.int32,
    uvs: wp.array(dtype=wp.vec2),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    # Texel centers, so the ends of the colormap are not blended with the wrapped
    # opposite end.
    texel = wp.clamp(scalars[index], 0.0, 1.0) * float(columns - 1)
    uvs[index] = wp.vec2((texel + 0.5) / float(columns), 0.5)


class _NewtonTarget:
    """The drawing calls of a visualizer, forwarded to a Newton viewer."""

    #: Colormap texture size: height 16 because Newton ignores single-row textures.
    _COLORMAP_ROWS, _COLORMAP_COLUMNS = 16, 256
    #: ViewerRTX keeps the most recently drawn colorings of a mesh as objects of
    #: their own: at most this many, and fewer for a mesh so large that they would
    #: hold more than this many points together (but at least two).
    _RTX_KEPT_FRAMES, _RTX_KEPT_POINTS = 64, 8_000_000
    #: Roughness of ViewerRTX meshes that are no tissue: matte, because the light
    #: is at the camera and a highlight adds white to the colors that face it.
    _RTX_ROUGHNESS = 1.0
    #: Color of a ViewerRTX mesh that is given none.
    _RTX_DEFAULT_COLOR = (0.7, 0.7, 0.7)
    #: Texture levels of an emissive ViewerRTX mesh whose texture is scaled by
    #: ``_RTX_EMISSION``, and the gray [0-255] that its tone mapping makes of each
    #: (measured with ovrtx 0.7; the lights and the other objects do not change it).
    _RTX_EMISSION = 4.0
    _RTX_LEVELS = (
        *(0, 2, 4, 8, 12, 16, 24, 32, 40, 48),
        *(56, 64, 80, 96, 112, 128, 160, 192, 224, 255),
    )
    _RTX_GRAYS = (
        *(0.0, 2.3, 5.7, 12.0, 20.3, 27.0, 46.0, 68.4, 91.0, 112.3),
        *(133.1, 149.6, 180.3, 202.9, 217.0, 227.7, 239.0, 246.0, 250.0, 252.0),
    )
    #: Color of ViewerRTX arrows whose own colors are shown as spheres.
    _RTX_ARROW_COLOR = (0.9, 0.9, 0.9)

    def __init__(self, viewer: Any, *, rtx: bool = False) -> None:
        self.viewer = viewer
        self._rtx = rtx
        self._textures: dict[str, NDArray[np.uint8]] = {}
        self._uvs: dict[str, Any] = {}
        #: Whether ViewerRTX has drawn its first frame, in which it builds its stage.
        self.built = False
        #: Per mesh name: the colorings ViewerRTX keeps, least recently drawn
        #: first. Content key -> [object name, texture, sent in the first frame].
        self._rtx_kept: dict[str, OrderedDict[int, list[Any]]] = {}
        #: Per mesh name: object names of colorings given up when the mesh
        #: grew, to use again before a new name.
        self._rtx_spare: dict[str, list[str]] = {}
        #: Per mesh name: the kept coloring that is shown, as the arguments
        #: that hide it again (object name, points, indices, texture).
        self._rtx_shown: dict[str, tuple[str, Any, Any, Any]] = {}
        #: Per mesh name: the fixed color, opacity, look and texture object last
        #: sent to RTX, and whether that was in the frame the mesh was first drawn.
        self._rtx_flat: dict[str, tuple[Any, Any, Any, NDArray[np.uint8], bool]] = {}
        #: Per mesh name: the looks it was drawn with; ``None`` is matte. Kept when
        #: the mesh is given up, as Newton keeps the materials.
        self._rtx_looks: dict[str, list[Optional[TissueLook]]] = {}
        #: Names drawn as colored spheres instead of colored segments with RTX.
        self._beads: set[str] = set()

    def _texture(self, colormap: str) -> NDArray[np.uint8]:
        """Return one array object per colormap; Newton reuses a texture by identity."""
        if colormap not in self._textures:
            from matplotlib import colormaps

            row = colormaps[colormap](np.linspace(0.0, 1.0, self._COLORMAP_COLUMNS))[
                :, :3
            ]
            self._textures[colormap] = np.repeat(
                (row[None] * 255).astype(np.uint8), self._COLORMAP_ROWS, axis=0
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
        tissue: Optional[TissueLook],
    ) -> NDArray[np.uint8]:
        """Texture of one color for a mesh drawn in a fixed color with ViewerRTX.

        ViewerRTX applies a new color or opacity to a known mesh only when
        the texture object changes, so the color is sent as a texture that is
        replaced whenever the color or the opacity changes. It is also
        replaced once after the mesh was first drawn: ViewerRTX draws a
        translucent mesh black with the material of its first frame.

        ViewerRTX never sends a material again that it has sent before, and has
        one for each mesh, opacity and content of a texture. So that each
        ``tissue`` of a mesh gets a material of its own, its texture has its own
        width.
        """
        sent = self._rtx_flat.get(name)
        if sent is None or sent[:3] != (color, opacity, tissue) or sent[4]:
            looks = self._rtx_looks.setdefault(name, [None])
            if tissue not in looks:
                looks.append(tissue)
            width = self._COLORMAP_ROWS + looks.index(tissue)
            rgb = np.asarray(self._RTX_DEFAULT_COLOR if color is None else color)
            texture = np.empty((self._COLORMAP_ROWS, width, 3), dtype=np.uint8)
            texture[:] = (rgb * 255).astype(np.uint8)
            first = sent is None
            sent = self._rtx_flat[name] = (color, opacity, tissue, texture, first)
        return sent[3]

    def _rtx_log_colored(
        self,
        name: str,
        points: Any,
        indices: Any,
        uvs: Any,
        texture: NDArray[np.uint8],
        coloring: Any,
        opacity: Optional[float],
        backface_culling: bool,
        emissive: bool = False,
    ) -> None:
        """Draw a textured mesh with ViewerRTX, from kept colorings.

        ViewerRTX applies new texture coordinates to a known mesh only with
        a new texture object, and then rebuilds its scene, which takes a few
        tenths of a second. So each coloring (points, triangles, opacity and
        ``coloring``, which tells texture and texture coordinates apart from
        others) is sent once, as an object of its own, and kept;
        drawing it again only shows that object and hides the one shown
        before. Playing a cycle is slow the first time through and fast
        after. The least recently drawn coloring is replaced when the limit
        of ``_RTX_KEPT_FRAMES`` or ``_RTX_KEPT_POINTS`` is reached.
        """
        key = hash(
            (
                coloring,
                opacity,
                backface_culling,
                points.numpy().tobytes(),
                indices.numpy().tobytes(),
            )
        )
        kept = self._rtx_kept.setdefault(name, OrderedDict())
        entry = kept.get(key)
        limit = max(
            2, min(self._RTX_KEPT_FRAMES, self._RTX_KEPT_POINTS // points.shape[0])
        )
        send = entry is None
        if entry is None:
            spare = self._rtx_spare.setdefault(name, [])
            while len(kept) >= limit:
                spare.append(kept.popitem(last=False)[1][0])
                if len(kept) >= limit:
                    # A mesh that grew keeps fewer colorings: all but the one
                    # used again below give up their points.
                    self._give_up(spare[-1])
            if spare:
                entry = [spare.pop(), None, False]
            else:
                entry = [f"colors{len(kept)}{name}", None, not self.built]
            # A new texture object makes ViewerRTX apply the coloring.
            entry[1] = texture.copy()
            kept[key] = entry
        elif entry[2] and self.built:
            # ViewerRTX draws a translucent mesh black with the material of
            # its first frame, so that material is sent once more.
            entry[1], entry[2] = entry[1].copy(), False
            send = True
        kept.move_to_end(key)
        shown = self._rtx_shown.get(name)
        if shown is not None:
            if shown[0] == entry[0] and not send:
                return
            if shown[0] != entry[0]:
                self._rtx_hide_colored(name, uvs)
        self.viewer.log_mesh(
            entry[0],
            points,
            indices,
            uvs=uvs,
            texture=entry[1],
            roughness=self._RTX_ROUGHNESS,
            opacity=opacity,
            # A replaced coloring may have other triangles.
            dynamic=send,
            backface_culling=backface_culling,
        )
        if emissive:
            self._rtx_emit(entry[0])
        self._rtx_shown[name] = (entry[0], points, indices, entry[1])

    def _rtx_material(self, name: str) -> Any:
        """The material that ViewerRTX made for a mesh; no other mesh has it."""
        from pxr import UsdShade

        prim = self.viewer._meshes[self.viewer._qualify(name)].GetPrim()
        return UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()

    def _rtx_scatter(
        self, name: str, tissue: TissueLook, color: tuple[float, float, float]
    ) -> None:
        """Draw a ViewerRTX mesh as a tissue, with the OmniSurface that RTX provides."""
        from pxr import Gf, Sdf, UsdShade

        material = self._rtx_material(name)
        if material.GetSurfaceOutput("mdl"):
            return

        def linear(srgb: tuple[float, float, float]) -> Gf.Vec3f:
            values = np.asarray(srgb, dtype=np.float64)
            low = values / 12.92
            high = ((values + 0.055) / 1.055) ** 2.4
            return Gf.Vec3f(*np.where(values <= 0.04045, low, high).tolist())

        shader = UsdShade.Shader.Define(
            self.viewer.stage, material.GetPath().AppendChild("Tissue")
        )
        shader.SetSourceAsset("OmniSurface.mdl", "mdl")
        shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
        kinds = Sdf.ValueTypeNames
        for key, kind, value in (
            ("enable_diffuse_transmission", kinds.Bool, True),
            ("diffuse_reflection_weight", kinds.Float, 1.0),
            ("diffuse_reflection_color", kinds.Color3f, linear(color)),
            ("subsurface_weight", kinds.Float, tissue.scattering),
            (
                "subsurface_transmission_color",
                kinds.Color3f,
                linear(tissue.scattering_color),
            ),
            # Despite its name this one is a distance, in units of the scale.
            (
                "subsurface_scattering_color",
                kinds.Color3f,
                Gf.Vec3f(*tissue.depth_ratios),
            ),
            ("subsurface_scale", kinds.Float, tissue.depth_m),
            ("specular_reflection_weight", kinds.Float, tissue.specular),
            ("specular_reflection_roughness", kinds.Float, tissue.roughness),
        ):
            shader.CreateInput(key, kind).Set(value)
        material.CreateSurfaceOutput("mdl").ConnectToSource(
            shader.ConnectableAPI(), "out"
        )

    def _rtx_emit(self, name: str) -> None:
        """Let a textured ViewerRTX mesh emit its texture and reflect no light."""
        from pxr import Gf, Sdf, UsdShade

        surface = self._rtx_material(name).ComputeSurfaceSource()[0]
        if surface.GetInput("emissiveColor"):
            return
        color = Sdf.ValueTypeNames.Color3f
        diffuse = surface.GetInput("diffuseColor")
        source, output, _ = diffuse.GetConnectedSource()
        diffuse.DisconnectSource()
        diffuse.Set(Gf.Vec3f(0.0))
        surface.CreateInput("emissiveColor", color).ConnectToSource(source, output)
        surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        surface.CreateInput("specularColor", color).Set(Gf.Vec3f(0.0))
        texture = UsdShade.Shader(source.GetPrim())
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*[self._RTX_EMISSION] * 3, 1.0)
        )
        for wrap in ("wrapS", "wrapT"):
            texture.GetInput(wrap).Set("clamp")
        texture.GetInput("sourceColorSpace").Set("sRGB")

    def _give_up(self, name: str) -> None:
        """Replace a drawn object by one hidden triangle, so it holds no mesh."""
        self.viewer.log_mesh(
            name,
            wp.zeros(3, dtype=wp.vec3),
            wp.array([0, 1, 2], dtype=wp.int32),
            hidden=True,
        )

    def release_colorings(self) -> None:
        """Give up the texture coordinates and every coloring that ViewerRTX keeps.

        Both are replaced only when their mesh is drawn, so those of a mesh
        that is drawn no more would stay. A mesh that is still drawn gets new
        texture coordinates, and sends its colorings again under the same
        object names.
        """
        self._uvs.clear()
        for name in self._rtx_kept:
            self._release_rtx_colorings(name)

    def _release_rtx_colorings(self, name: str) -> None:
        """Give up every coloring that ViewerRTX keeps of a mesh."""
        kept = self._rtx_kept.get(name, OrderedDict())
        for coloring, _, _ in kept.values():
            self._give_up(coloring)
            self._rtx_spare.setdefault(name, []).append(coloring)
        kept.clear()
        self._rtx_shown.pop(name, None)

    def remove_mesh(self, name: str) -> None:
        """Hide a mesh for good and free what is kept to draw it."""
        self._release_rtx_colorings(name)
        self._uvs.pop(name, None)
        # Sent anew if the name is drawn again, with new texture coordinates.
        self._rtx_flat.pop(name, None)
        self._give_up(name)

    def _rtx_hide_colored(self, name: str, uvs: Any) -> None:
        """Hide the kept coloring of a mesh that is shown."""
        shown, points, indices, texture = self._rtx_shown.pop(name)
        self.viewer.log_mesh(
            shown, points, indices, uvs=uvs, texture=texture, hidden=True
        )

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        scalars: Optional[Any] = None,
        colormap: Optional[str] = None,
        color: Optional[tuple[float, float, float]] = None,
        tissue: Optional[TissueLook] = None,
        opacity: Optional[float] = None,
        dynamic: bool = False,
        hidden: bool = False,
        backface_culling: bool = True,
    ) -> None:
        """Draw a mesh, colored by ``scalars`` through ``colormap`` if given."""
        if scalars is not None and colormap is None:
            raise ValueError("scalars need a colormap")
        if points.shape[0] == 0 or indices.shape[0] == 0:
            # Newton cannot draw a mesh without triangles, as a time sample
            # of a USD mesh may be: one hidden triangle stands in for it.
            points = wp.zeros(3, dtype=wp.vec3, device=points.device)
            indices = wp.array([0, 1, 2], dtype=wp.int32, device=points.device)
            scalars, hidden = None, True
        if tissue is not None and opacity is None:
            # Newton would keep the opacity that the mesh had before.
            opacity = 1.0
        if not self._rtx or opacity != 1.0:
            tissue = None
        # With ViewerRTX, colorings are objects of their own beside the mesh.
        kept = self._rtx and scalars is not None and not hidden and len(points) > 0
        if scalars is None or (self._rtx and not kept):
            if name in self._rtx_shown:
                self._rtx_hide_colored(name, self._rtx_uvs(name, points))
            self._log_flat(
                name,
                points,
                indices,
                color,
                opacity,
                dynamic,
                hidden,
                backface_culling,
                tissue,
            )
            return
        assert colormap is not None
        uvs = self._uvs.get(name)
        if uvs is None or uvs.shape[0] != scalars.shape[0]:
            uvs = self._uvs[name] = wp.empty(
                scalars.shape[0], dtype=wp.vec2, device=scalars.device
            )
        wp.launch(
            _scalar_uv_kernel,
            dim=scalars.shape[0],
            inputs=[scalars, self._COLORMAP_COLUMNS, uvs],
        )
        if kept:
            if name not in self._rtx_shown:
                self._log_flat(
                    name, points, indices, color, opacity, dynamic, True, tissue=tissue
                )
            self._rtx_log_colored(
                name,
                points,
                indices,
                uvs,
                self._texture(colormap),
                (colormap, scalars.numpy().tobytes()),
                opacity,
                backface_culling,
            )
            return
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

    def _log_flat(
        self,
        name: str,
        points: Any,
        indices: Any,
        color: Optional[tuple[float, float, float]],
        opacity: Optional[float],
        dynamic: bool,
        hidden: bool,
        backface_culling: bool = True,
        tissue: Optional[TissueLook] = None,
    ) -> None:
        """Draw a mesh in one color, and with ViewerRTX as an opaque ``tissue``."""
        self.viewer.log_mesh(
            name,
            points,
            indices,
            uvs=self._rtx_uvs(name, points) if self._rtx else None,
            texture=(
                self._rtx_color_texture(name, color, opacity, tissue)
                if self._rtx
                else None
            ),
            color=color,
            roughness=self._RTX_ROUGHNESS if self._rtx else None,
            opacity=opacity,
            dynamic=dynamic,
            hidden=hidden,
            backface_culling=backface_culling,
        )
        if tissue is not None:
            self._rtx_scatter(name, tissue, color or self._RTX_DEFAULT_COLOR)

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
            colors = self._RTX_ARROW_COLOR
        self.viewer.log_arrows(name, starts, ends, colors, width=width, hidden=hidden)

    def log_image(
        self,
        name: str,
        corners: NDArray[np.float32],
        pixels: Any,
        hidden: bool = False,
    ) -> None:
        """Draw the grays of an image without lighting.

        ViewerGL shows them exactly. ViewerRTX tone-maps all it draws, so it gets
        the levels that become those grays, to within a few of 255, and shows
        black where there is no image. A changed image takes it a few tenths of
        a second, so it keeps those it has shown.
        """
        if not self._rtx:
            objects, key = self.viewer.objects, self.viewer._qualify(name)
            if key not in objects:
                objects[key] = ImageSliceGL(self.viewer.renderer)
            objects[key].update(corners, pixels)
            objects[key].hidden = hidden
            return
        uvs = self._uvs.get(name)
        if uvs is None:
            # The first row of a texture is at its top, where v is 1.
            uvs = self._uvs[name] = wp.array(
                [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]], dtype=wp.vec2
            )
        if hidden:
            if name in self._rtx_shown:
                self._rtx_hide_colored(name, uvs)
            return
        levels = np.interp(np.arange(256), self._RTX_GRAYS, self._RTX_LEVELS)
        image = pixels.numpy()
        gray = np.where(image[..., 1] > 0, image[..., 0], 0)
        texture = np.repeat(np.rint(levels).astype(np.uint8)[gray][..., None], 3, 2)
        self._rtx_log_colored(
            name,
            wp.array(corners, dtype=wp.vec3),
            wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32),
            uvs,
            texture,
            texture.tobytes(),
            None,
            False,
            emissive=True,
        )


class ViewerNewton(ViewerBase):
    """Draw visualizer layers in a Newton window, or offscreen."""

    RENDERERS = ("gl", "rtx")
    #: Settings of ViewerRTX: light scatters under tissue, which RTX leaves out
    #: otherwise. The offset [m] of shadow rays is 1 mm by default, with which light
    #: from behind shines through a thin wall as if it were not there.
    _RTX_SETTINGS: ClassVar[dict[str, tuple[str, Any]]] = {
        "omni:rtx:rt:sss:enabled": ("bool", True),
        "omni:rtx:lights:shadowRayOffset": ("float", 1e-6),
    }
    #: ViewerRTX lights added by this class: a hidden carrier mesh instance whose
    #: transform aims its child distant light, and a dome light. Intensities and
    #: angle are those of ViewerRTX's default environment.
    _CARRIER_MESH, _CARRIER = "monai_physio_light_carrier_mesh", "monai_physio_light"
    _DOME_LIGHT, _DISTANT_LIGHT = "monai_physio_dome_light", "distant_light"
    _DOME_INTENSITY, _DISTANT_INTENSITY, _DISTANT_ANGLE = 150.0, 900.0, 0.53
    _CARRIER_POINTS = np.array(
        [[0, 0, 0], [1e-4, 0, 0], [0, 1e-4, 0]], dtype=np.float32
    )
    #: Opacity of the USD surfaces while a flow is shown inside them.
    _FLOW_WALL_OPACITY = 0.3

    def __init__(
        self,
        layers: Sequence[VisualizeBase],
        *,
        renderer: str = "gl",
        headless: bool = False,
        width: int = 1280,
        height: int = 720,
        loop: bool = True,
    ) -> None:
        """Open the viewer.

        Args:
            layers: Visualizers to draw.
            renderer: ``"gl"`` (OpenGL, default) or ``"rtx"`` (ray traced).
            headless: Render offscreen, for screenshots.
            width: Window width [pixels].
            height: Window height [pixels].
            loop: Wrap around at the end of the clock while playing.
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
                    "renderer (monai-physio-view without --rtx)"
                )
            # No Newton lights: this class adds its own, which it can aim.
            self.viewer = newton_viewer.ViewerRTX(
                width=width,
                height=height,
                headless=headless,
                environment="none",
                render_settings=self._RTX_SETTINGS,
            )
        else:
            # The sidebar gui, as ViewerRTX has, so both show the same panel.
            self.viewer = newton_viewer.ViewerGL(
                width=width, height=height, headless=headless, legacy_gui=True
            )
        self.renderer = renderer
        # Nothing here is a Newton simulation, so its wind panel would do nothing.
        self.viewer.wind = None
        self.camera_name: Optional[str] = None
        self._headless = headless
        #: The interactor, ``None`` before it is installed, ``False`` if unsupported.
        self._interactor: Any = None
        self._paneled = False
        #: The row of the scene panel that is selected: the layer (its index
        #: among the USD and flow layers) and the surface (``None``: the
        #: whole file, or a flow field).
        self.selection: tuple[int, Optional[str]] = (0, None)
        #: The USD file whose layers are shown, reloaded when it is rewritten;
        #: set by :meth:`open_usd`.
        self.source: Optional[ProcessUSDSource] = None
        #: Commands of another program, obeyed at each frame; set by the caller.
        self.control: Optional[ProcessControl] = None
        self._closed = False
        #: Replaced layers, which hide what they drew at the next frame.
        self._retired: list[
            Union[VisualizeUSD, VisualizeFlowUSD, VisualizeImageUSD]
        ] = []
        #: Replaced files, closed once the layers that have them open are gone.
        self._replaced: list[ProcessUSDSource] = []
        #: Why the USD file could not be reloaded at the last try.
        self._reload_error = ""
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
        if renderer == "rtx":
            # ViewerRTX's own light direction leaves the front of a scene dark.
            self.place_light()
        if self._flowing():
            self._reveal_flow()

    def _reveal_flow(self) -> None:
        """Make the USD surfaces translucent while a flow is shown inside them.

        Called when a flow is turned on or off, or appears or goes with a
        file, so an opacity chosen afterwards in the scene panel is kept.
        """
        flowing = self._flowing()
        for layer in self.layers:
            if isinstance(layer, VisualizeUSD):
                if flowing:
                    layer.see_through(self._FLOW_WALL_OPACITY)
                else:
                    layer.set_opacity(None)

    def _flowing(self) -> bool:
        """Whether a flow field of the shown file shows its flow or a cut face."""
        return any(
            layer.shown for layer in self.layers if isinstance(layer, VisualizeFlowUSD)
        )

    def open_usd(self, source: ProcessUSDSource) -> None:
        """Show a USD file in place of the USD file that is shown.

        The surfaces and flow fields of the new file are drawn as those of
        the same names were; the clock, the camera and the cutting plane are
        kept, except that the first file is shown as it asks to be. The file is
        shown again whenever it is rewritten. Nothing changes if the file cannot
        be read.

        Args:
            source: The file; this viewer closes it.
        """
        self._show_usd(source.layers(loop=self.loop))
        if self.source is None:
            self.show_first_view(source.first_view)
        elif self.source is not source:
            self._replaced.append(self.source)
        self.source = source

    def show_first_view(self, view: Mapping[str, Any]) -> None:
        """Set the clock, camera and cutting plane as a USD file asks.

        Args:
            view: Values by the names of ``PhysioViewAPI``, such as
                :attr:`ProcessUSDSource.first_view`; what is absent is kept.
        """
        camera = view.get("camera", "").rsplit("/", 1)[-1]
        if camera in self.cameras:
            self.pick_camera(camera)
        if view.get("rate", 0.0) > 0:
            self.set_rate(view["rate"])
        self.set_loop(self.loop and view.get("loop", True))
        if "start_time_s" in view:
            self.set_time(view["start_time_s"])
        if "play" in view:
            self.set_playing(view["play"])
        plane = self.cutting_plane
        if "cut_origin_mm" in view and "cut_normal" in view:
            plane.set_plane(
                1e-3 * np.array(view["cut_origin_mm"]), np.array(view["cut_normal"])
            )
        plane.opacity = view.get("cut_opacity", plane.opacity)
        plane.enabled = view.get("cut_enabled", plane.enabled)

    def _show_usd(self, layers: list[VisualizeBase]) -> None:
        """Replace the layers of the shown USD file by those of one just opened."""
        old = [
            layer
            for layer in self.layers
            if isinstance(layer, (VisualizeUSD, VisualizeFlowUSD, VisualizeImageUSD))
        ]
        images = {
            layer.name: layer for layer in old if isinstance(layer, VisualizeImageUSD)
        }
        surfaces = [layer for layer in old if isinstance(layer, VisualizeUSD)]
        flows = {
            layer.name: layer for layer in old if isinstance(layer, VisualizeFlowUSD)
        }
        flowed = any(flow.shown for flow in flows.values())
        for layer in layers:
            if isinstance(layer, VisualizeFlowUSD) and layer.name in flows:
                layer.adopt(flows[layer.name])
            elif isinstance(layer, VisualizeImageUSD) and layer.name in images:
                layer.adopt(images[layer.name])
        flowing = any(
            layer.shown for layer in layers if isinstance(layer, VisualizeFlowUSD)
        )
        for layer in layers:
            if isinstance(layer, VisualizeUSD) and surfaces:
                if flowing:
                    # For the surfaces that were not shown before.
                    layer.see_through(self._FLOW_WALL_OPACITY)
                layer.adopt(surfaces[0])
        for before in old:
            if isinstance(before, VisualizeUSD):
                before.retire()
            elif isinstance(before, VisualizeImageUSD):
                before.set_visible(False)
            else:
                before.set_mode("none")
                before.set_cut_face("")
        self._retired += old
        kept = [layer for layer in self.layers if layer not in old]
        self.set_layers([*layers, *kept])
        self.selection = (0, None)
        # Only when a flow appeared or went, so that the opacities taken over
        # from the surfaces shown before are kept.
        if flowed != flowing:
            self._reveal_flow()
        if self.camera_name not in self.cameras:
            self.pick_camera(next(iter(self.cameras)))

    def _reload(self) -> None:
        """Show the USD file again if it was rewritten."""
        if self.source is None or not self.source.changed():
            return
        try:
            self._show_usd(self.source.layers(loop=self.loop))
            self._reload_error = ""
        except (OSError, ValueError, RuntimeError) as error:
            # The file is tried again at every look; say why once.
            if str(error) != self._reload_error:
                self._reload_error = str(error)
                self.log_warning("Cannot reload %s: %s", self.source.path, error)

    def command(
        self,
        message: Mapping[str, Any],
        arrays: Optional[Mapping[str, NDArray[Any]]] = None,
    ) -> None:
        """Obey one command of another program.

        The commands and their values are listed in
        :mod:`monai_physio.view.process_control`. A command that is unknown
        or cannot be obeyed is skipped with a warning, so one mistake of the
        other program does not end the viewer.

        Args:
            message: The values of the command, with its ``"command"`` name.
            arrays: The arrays of the command, by name.
        """
        try:
            self._obey(message, arrays or {})
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
            self.log_warning(
                "Skipped command %s: %s: %s",
                message.get("command"),
                type(error).__name__,
                error,
            )

    def _obey(
        self, message: Mapping[str, Any], arrays: Mapping[str, NDArray[Any]]
    ) -> None:
        name = message["command"]
        usd = [layer for layer in self.layers if isinstance(layer, VisualizeUSD)]
        if name == "time":
            self.set_time(float(message["seconds"]))
        elif name in ("play", "pause"):
            self.set_playing(name == "play")
        elif name == "rate":
            self.set_rate(float(message["factor"]))
        elif name == "camera":
            self.pick_camera(message["name"])
        elif name == "color_by":
            if not usd:
                raise ValueError("no USD file is shown")
            surface = message.get("surface")
            usd[0].set_field(message["field"], surface)
            usd[0].set_colormap(message.get("colormap"), surface)
            if message.get("range") is not None:
                low, high = message["range"]
                usd[0].set_range("manual", float(low), float(high), surface=surface)
        elif name == "flow":
            flows = [
                layer for layer in self.layers if isinstance(layer, VisualizeFlowUSD)
            ]
            if not flows:
                raise ValueError("the shown file has no flow field")
            offering = [flow for flow in flows if message["mode"] in flow.modes]
            if not offering:
                raise ValueError(f"no field is shown as {message['mode']}")
            flowing = self._flowing()
            for flow in offering:
                flow.set_mode(message["mode"])
            # Not from one way of showing the flow to another, which would
            # undo the opacities chosen since.
            if flowing != self._flowing():
                self._reveal_flow()
        elif name == "cut":
            if message["axis"] is not None:
                self.cutting_plane.set_axis(message["axis"])
                self.cutting_plane.offset = float(message.get("offset", 0.0))
            self.cutting_plane.enabled = message["axis"] is not None
        elif name == "open":
            self.open_usd(ProcessUSDSource(message["path"]))
        elif name == "close":
            self._closed = True
        elif name in ("surface", "points", "times", "remove"):
            self._obey_arrays(name, message, arrays)
        else:
            raise ValueError("unknown command")

    def _obey_arrays(
        self, name: str, message: Mapping[str, Any], arrays: Mapping[str, NDArray[Any]]
    ) -> None:
        """Change the layer of surfaces and point clouds held in memory."""
        layer = next(
            (layer for layer in self.layers if isinstance(layer, VisualizeArrays)),
            None,
        )
        if layer is None:
            layer = VisualizeArrays(loop=self.loop)
            self.layers.append(layer)
        look = {key: message[key] for key in ("color", "opacity") if key in message}
        look.update(
            scalars=arrays.get("scalars"),
            label=message.get("label"),
            colormap=message.get("colormap", "viridis"),
            limits=message.get("range"),
        )
        if name == "surface":
            layer.set_surface(
                message["name"], arrays["points"], arrays["triangles"], **look
            )
        elif name == "points":
            look.pop("opacity", None)
            layer.set_points(
                message["name"],
                arrays["points"],
                float(message["radius"]),
                colors=arrays.get("colors"),
                **look,
            )
        elif name == "times":
            layer.set_times(message["seconds"])
        else:
            layer.remove(message["name"])
        self.set_layers(self.layers)
        if self.camera_name is None and self.cameras:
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

    def _surface_look(
        self, path: Path, field: str
    ) -> Optional[tuple[str, tuple[float, float]]]:
        """Colormap and range of the first surface of a file that shows a field."""
        for layer in self.layers:
            if isinstance(layer, VisualizeUSD) and layer.path == path:
                for name in layer.colored_surfaces():
                    if layer.look(name).field == field:
                        return layer.colormap_name(name), layer.display_limits(name)
        return None

    def frame(self) -> None:
        """Advance the clock by the real time since the last call and draw."""
        if not self._headless:
            if self._interactor is None:
                self._install_interactor()
            if not self._paneled:
                self._install_panel()
            self._poll_spacebar()
        if self.control is not None:
            for message, arrays in self.control.poll():
                self.command(message, arrays)
        self._reload()
        now = time.perf_counter()
        self.step(now - self._last_frame_s)
        self._last_frame_s = now
        self.viewer.begin_frame(self.time_s)
        if self._retired:
            # No name keeps a retired layer, so its stage is closed before
            # the copies of its file are removed below.
            while self._retired:
                retired = self._retired.pop()
                retired.draw(LayerTarget(self._cut_target, retired))
                del retired
            self.cutting_plane.forget()
            self._target.release_colorings()
            for replaced in self._replaced:
                replaced.close()
            self._replaced.clear()
        # The plane places the seeds and the cut face of a flow field even when it
        # cuts nothing.
        plane = self.cutting_plane
        flows = [x for x in self.layers if isinstance(x, VisualizeFlowUSD)]
        seeding = any(
            flow.cut_face or (flow.mode != "none" and flow.seeding == flow.SEEDINGS[0])
            for flow in flows
        )
        if (plane.enabled or seeding) and not plane.sized:
            # The plane goes through the center of all meshes: send them
            # uncut once, so that all are seen before anything uses the plane.
            enabled, plane.enabled = plane.enabled, False
            for layer in self.layers:
                if layer not in flows:
                    layer.draw(LayerTarget(self._cut_target, layer))
            plane.enabled = enabled
            if not plane.sized:
                # A file of fields only has no meshes.
                for flow in flows:
                    box = np.array(flow.bounds(), dtype=np.float32)
                    plane.observe(flow.drawing_name, wp.array(box, dtype=wp.vec3))
        for flow in flows:
            flow.set_seed_plane(plane.origin, plane.normal)
            flow.cut_look = self._surface_look(flow.path, flow.cut_face)
        self.draw(self._cut_target)
        covered = any(flow.cut_drawn for flow in flows)
        self._cut_target.draw_plane(seeding, covered)
        if self.renderer == "rtx":
            self._log_rtx_light()
        self.viewer.end_frame()
        self._target.built = True

    def run(self, frames: Optional[int] = None) -> None:
        """Draw until the window closes, or for a number of frames."""
        count = 0
        while (
            self.viewer.is_running()
            and not self._closed
            and (frames is None or count < frames)
        ):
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
            window.set_caption(ViewerPanels.APP_NAME)
        from imgui_bundle import imgui

        ViewerPanels(imgui).apply_style()
        if callable(getattr(gui, "_render_left_panel", None)):
            gui._render_left_panel = self._panel
        else:
            self.viewer.register_ui_callback(self._panels, "panel")
            self.log_warning(
                "This Newton version draws its sidebar differently; the %s "
                "panels are shown inside Newton's sidebar.",
                ViewerPanels.APP_NAME,
            )

    def _panel(self) -> None:
        """Draw the window that holds the panels, at the left edge at first."""
        from imgui_bundle import imgui

        unit = imgui.get_font_size()
        height = imgui.get_io().display_size.y
        first = imgui.Cond_.first_use_ever.value
        imgui.set_next_window_pos(imgui.ImVec2(10.0, 10.0), first)
        imgui.set_next_window_size(imgui.ImVec2(28.0 * unit, height - 20.0), first)
        if imgui.begin(ViewerPanels.APP_NAME)[0]:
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

        ViewerRTX starts with the light placed at its first camera.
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
                wp.array(self._CARRIER_POINTS, dtype=wp.vec3, device=device),
                wp.array([0, 1, 2], dtype=wp.int32, device=device),
            )
        points, indices = self._light_carrier
        self.viewer.log_mesh(self._CARRIER_MESH, points, indices, hidden=True)
        # A distant light shines along its local -Z axis.
        rotation = wp.quat_between_vectors(
            wp.vec3(0.0, 0.0, -1.0), wp.vec3(*self._light_direction)
        )
        transform = wp.array(
            [wp.transform(wp.vec3(0.0, 0.0, 0.0), rotation)],
            dtype=wp.transform,
            device=device,
        )
        self.viewer.log_instances(
            self._CARRIER, self._CARRIER_MESH, transform, None, None, None
        )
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
            if prim.GetParent().GetName() == self._CARRIER
        ]
        if not carriers:
            raise RuntimeError("ViewerRTX did not create the light carrier prim")
        carrier = carriers[0]
        dome = UsdLux.DomeLight.Define(
            stage, carrier.GetParentPath().GetParentPath().AppendChild(self._DOME_LIGHT)
        )
        dome.GetIntensityAttr().Set(self._DOME_INTENSITY)
        distant = UsdLux.DistantLight.Define(
            stage, carrier.AppendChild(self._DISTANT_LIGHT)
        )
        distant.GetIntensityAttr().Set(self._DISTANT_INTENSITY)
        distant.GetAngleAttr().Set(self._DISTANT_ANGLE)

    def pixels(self) -> NDArray[np.uint8]:
        """Return the last drawn frame as an image array."""
        return np.asarray(self.viewer.get_frame().numpy(), dtype=np.uint8)

    def screenshot(self, path: Path) -> None:
        """Save the current view to an image file."""
        from PIL import Image

        Image.fromarray(self.pixels()).save(path)

    def close(self) -> None:
        """Close the window and discard the layers."""
        self.viewer.close()
        self.layers.clear()
        self._retired.clear()
        for replaced in self._replaced:
            replaced.close()
        self._replaced.clear()
        if self.source is not None:
            self.source.close()
            self.source = None

    def _listed(self) -> list[Listed]:
        """The layers that the scene panel lists."""
        return [
            layer
            for layer in self.layers
            if isinstance(
                layer,
                (VisualizeUSD, VisualizeFlowUSD, VisualizeArrays, VisualizeImage),
            )
        ]

    def _panels(self, imgui: Any) -> None:
        """The scene, time, cutting plane, view and about panels."""
        panels = ViewerPanels(imgui)
        listed = self._listed()
        if listed:
            if self.selection[0] >= len(listed):
                self.selection = (0, None)
            flowing = self._flowing()
            self.selection = panels.scene(listed, self.selection)
            if flowing != self._flowing():
                self._reveal_flow()
        panels.time(self)
        panels.cutting_plane(self.cutting_plane)
        camera = panels.view(list(self.cameras))
        if camera is not None:
            self.pick_camera(camera)
        panels.about()

    def _overlays(self, imgui: Any) -> None:
        """Probe on Ctrl+click, and draw the scalar bars.

        One bar is that of the selected surface or in-memory item if it is
        colored by a value, else of the first that is; one is the speed, and one
        the displacement, of the first flow layer that shows it, and one the field
        of a cut face that no other bar shows.
        """
        self._probe_on_click(imgui)
        bars: list[tuple[str, str, tuple[float, float]]] = []
        colored: list[tuple[Union[VisualizeUSD, VisualizeArrays], Optional[str]]] = []
        for layer in self.layers:
            if isinstance(layer, VisualizeUSD):
                colored += [(layer, name) for name in layer.colored_surfaces()]
            elif isinstance(layer, VisualizeArrays):
                colored += [(layer, name) for name in layer.colored()]
        if colored:
            listed, row = self._listed(), self.selection[0]
            # The row is past the end just after layers were taken away.
            chosen = (listed[row] if row < len(listed) else None, self.selection[1])
            shown, name = ([pair for pair in colored if pair == chosen] or colored)[0]
            if isinstance(shown, VisualizeUSD):
                label = shown.fields[shown.look(name).field][0]
                bar = (label, shown.colormap_name(name), shown.display_limits(name))
            else:
                assert name is not None
                bar = (
                    shown.label(name),
                    shown.colormap_name(name),
                    shown.display_limits(name),
                )
            bars.append(bar)
        legends: dict[str, tuple[str, str, tuple[float, float]]] = {}
        for layer in self.layers:
            if isinstance(layer, VisualizeFlowUSD) and layer.shows_speed:
                legends.setdefault(layer.quantity, layer.legend())
        bars += legends.values()
        for layer in self.layers:
            if (
                isinstance(layer, VisualizeFlowUSD)
                and layer.cut_face
                and not layer.cuts_velocity
                and layer.cut_look is None
            ):
                bars.append((layer.cut_face, layer.cut_colormap(), layer.cut_limits()))
                break
        for layer in self.layers:
            legend = layer.scalar_bar()
            if legend is not None:
                bars.append(legend)
        for column, (label, colormap, limits) in enumerate(bars):
            ViewerPanels(imgui).scalar_bar(
                label, colormap, limits, self._viewport(imgui), column
            )

    def _probe_on_click(self, imgui: Any) -> None:
        """Probe the surface or point under the mouse when it is clicked with
        Ctrl held, and select it in the scene panel.

        The nearest hit of all layers is probed. For surfaces the ray stops
        at the cutting plane, so a removed part cannot be hit; point clouds
        are not cut.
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
        nothing = (float(np.inf), float(np.inf))
        start, end = self.cutting_plane.kept_span(origin, direction) or nothing
        best = float(np.inf)
        probed: Optional[Union[VisualizeUSD, VisualizeArrays]] = None
        earlier: Any = None
        for layer in self.layers:
            before = getattr(layer, "probe", None)
            if isinstance(layer, VisualizeUSD):
                distance = layer.pick(
                    origin,
                    direction,
                    start,
                    min(end, best),
                    # ViewerRTX draws back faces whatever it is asked.
                    both_sides=self.cutting_plane.enabled or self.renderer == "rtx",
                )
            elif isinstance(layer, VisualizeArrays):
                distance = layer.pick(origin, direction, 0.0, best, kept=(start, end))
            else:
                continue
            if distance is None:
                continue
            if probed is not None:
                # A nearer hit: the layer hit before keeps its earlier probe.
                probed.probe = earlier
            best, probed, earlier = distance, layer, before
        if probed is not None:
            assert probed.probe is not None
            # The curve is among the controls of the probed surface.
            self.selection = (self._listed().index(probed), probed.probe[0])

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
