"""Show the velocity field of a tetrahedral USD mesh as streamlines, arrows or particles.

:class:`VisualizeFlowUSD` reads one ``UsdGeom.TetMesh`` that carries a
per-vertex vector primvar whose name starts with ``velocity``, as
:meth:`monai_physio.aorta.AortaVisualizeFlow.save_flow_usd` writes it, and
never writes to the stage. Each frame's velocity is sampled on the GPU onto a
regular grid (:class:`~monai_physio.view.process_flow_tracers.ProcessFlowTracers`)
and traced there:

- *streamlines*: curves tangent to the velocity of the shown frame;
- *arrows*: the velocity at the seed points, with length proportional to speed;
- *particles*: points carried by the velocity of the shown frame, a step each
  drawn frame, optionally with a fading trail of their last positions
  (pathlets).

The particles and trails move through the frame that is shown, also while the
time is paused; they are not pathlines of the time-varying flow. Everything is
colored by speed over one fixed range. Seeds are spread over the lumen, or
over its cross-section with a plane given to
:meth:`VisualizeFlowUSD.set_seed_plane`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar, Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray
from pxr import Usd, UsdGeom

from ..usd_schema import FIELD_PREFIX, read_attributes
from .process_cut_face import ProcessCutFace
from .process_flow_tracers import ProcessFlowTracers
from .visualize_base import DrawTarget, VisualizeBase


class VisualizeFlowUSD(VisualizeBase):
    """Trace the velocity of a tetrahedral USD mesh on the GPU."""

    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {"speed": ("speed (m/s)", "turbo")}
    #: What is drawn; see the module description.
    MODES = ("none", "streamlines", "arrows", "particles")
    #: Where seeds are placed; the plane one needs :meth:`set_seed_plane`.
    SEEDINGS = ("cutting plane", "whole lumen")
    #: Grid points along the longest side of the mesh.
    GRID_CELLS = 192
    #: The upper end of the speed range is this percentile of the vertex
    #: speeds of all frames.
    SPEED_PERCENTILE = 99.0

    @classmethod
    def _velocity_primvar(cls, prim: Usd.Prim) -> Optional[UsdGeom.Primvar]:
        """The per-vertex vector primvar of a prim whose name starts with ``velocity``."""
        for primvar in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
            name = primvar.GetPrimvarName().removeprefix(FIELD_PREFIX)
            if (
                name.startswith("velocity")
                and primvar.GetInterpolation() == UsdGeom.Tokens.vertex
            ):
                samples = primvar.GetAttr().GetTimeSamples()
                value = primvar.Get(samples[0] if samples else Usd.TimeCode.Default())
                array = np.asarray([] if value is None else value)
                if array.ndim == 2 and array.shape[1] == 3:
                    return primvar
        return None

    @classmethod
    def flow_prims(cls, path: Path) -> list[str]:
        """Paths of the tetrahedral meshes of a USD file that carry a velocity."""
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError(f"Cannot open USD stage: {path}")
        return [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if prim.IsA(UsdGeom.TetMesh) and cls._velocity_primvar(prim) is not None
        ]

    def __init__(
        self, path: Path, prim_path: Optional[str] = None, *, loop: bool = True
    ) -> None:
        """Open the stage and prepare the grid that the velocity is traced on.

        The velocity primvar is taken as metres per second, in the axes of the
        stage.

        Args:
            path: A ``.usd``, ``.usda`` or ``.usdc`` file.
            prim_path: The tetrahedral mesh to show; the first of
                :meth:`flow_prims` when omitted.
            loop: Wrap around after the last frame while playing.
        """
        from matplotlib import colormaps

        prims = self.flow_prims(path)
        if not prims:
            raise ValueError(f"No tetrahedral mesh with a velocity in {path}")
        if prim_path is not None and prim_path not in prims:
            raise ValueError(f"{prim_path} is not one of: {', '.join(prims)}")
        self.stage = Usd.Stage.Open(str(path))
        self.path = Path(path)
        self.prim = self.stage.GetPrimAtPath(prim_path or prims[0])
        self.name = str(self.prim.GetPath())
        primvar = self._velocity_primvar(self.prim)
        assert primvar is not None
        self._velocity = primvar
        self._velocity_name = primvar.GetPrimvarName().removeprefix(FIELD_PREFIX)
        self._points = UsdGeom.PointBased(self.prim).GetPointsAttr()
        self._corners = UsdGeom.TetMesh(self.prim).GetTetVertexIndicesAttr()
        #: Fields that can color the cut face.
        self.cut_fields = self._vertex_fields()
        # The frames of the fields, of the points and of the tetrahedra, which may
        # differ.
        fields = [self._field(name) for name in self.cut_fields]
        samples = sorted(
            {
                time
                for sampled in (primvar, self._points, self._corners, *fields)
                for time in sampled.GetTimeSamples()
            }
        )
        self.timecodes: list[float] = samples or [self.stage.GetStartTimeCode()]
        rate = self.stage.GetTimeCodesPerSecond() or 24.0
        super().__init__(np.asarray(self.timecodes, dtype=np.float64) / rate, loop=loop)
        self._y_up = UsdGeom.GetStageUpAxis(self.stage) == UsdGeom.Tokens.y
        self._scale = UsdGeom.GetStageMetersPerUnit(self.stage) or 1.0

        lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
        speeds = []
        for index in range(self.frame_count):
            points, velocity = self._frame(index)
            if not len(points):
                continue
            lower = np.minimum(lower, points.min(axis=0))
            upper = np.maximum(upper, points.max(axis=0))
            speeds.append(np.linalg.norm(velocity, axis=1))
        if not speeds:
            raise ValueError(f"{self.name} in {path} has no points")
        #: Diagonal [m] of the box around the mesh over all frames.
        self.size = float(np.linalg.norm(upper - lower))
        self._speed_limit = max(
            float(np.percentile(np.concatenate(speeds), self.SPEED_PERCENTILE)), 1e-9
        )
        spacing = float(np.max(upper - lower)) / self.GRID_CELLS
        self._origin = lower - spacing
        counts = np.ceil((upper - lower) / spacing).astype(int) + 3
        self._dimensions = (int(counts[0]), int(counts[1]), int(counts[2]))
        self.tracers = ProcessFlowTracers(self._origin.tolist(), spacing)
        self._tetrahedra = self._read_tetrahedra(Usd.TimeCode.EarliestTime())

        self.mode = "particles"
        self.seeding = "whole lumen"
        self.colormap = self.FIELDS["speed"][1]
        #: Upper end [m/s] of the speed range set by hand; ``None`` uses the
        #: percentile of all frames.
        self.manual_speed_limit: Optional[float] = None
        self.streamline_count = 300
        self.streamline_length_m = 0.25 * self.size
        self.arrow_count = 1500
        #: Arrow length [m] per unit of speed [m/s]: the upper end of the
        #: speed range is drawn 3% of the size of the mesh long.
        self.arrow_scale_s = 0.03 * self.size / self._speed_limit
        self.particle_count = 5000
        #: Time [s] a particle moves per drawn frame: one grid spacing at the
        #: upper end of the speed range.
        self.particle_step_s = spacing / self._speed_limit
        #: Past positions kept per particle; below two, no trail is drawn.
        self.trail_length = 8
        self.particle_radius_m = 0.3 * spacing
        #: Mean number of steps before a particle re-enters at a seed.
        self.particle_life = 400
        #: The settings that follow from the size and the speeds of the file, as
        #: computed above, which tells those chosen in the viewer from them.
        self._computed: dict[str, float] = {
            name: getattr(self, name)
            for name in (
                "streamline_length_m",
                "arrow_scale_s",
                "particle_step_s",
                "particle_radius_m",
            )
        }
        #: Origin and unit normal [m, Z up] of the plane that holds the seeds and
        #: the cut face, or ``None``.
        self.seed_plane: Optional[tuple[float, ...]] = None
        #: Field that colors the face where the plane cuts the mesh; empty for
        #: no face.
        self.cut_face = ""
        #: Colormap and range that a surface of the file uses for the field of
        #: the cut face, so that both read the same; ``None`` for no such surface.
        self.cut_look: Optional[tuple[str, tuple[float, float]]] = None
        #: Whether the last drawing had a cut face.
        self.cut_drawn = False
        self._cut_arrays: tuple[tuple[int, str], Any] = ((-1, ""), None)
        self._cut_ranges: dict[str, tuple[float, float]] = {}

        self._loaded: Optional[int] = None
        self._lumen: NDArray[np.float32] = np.empty((0, 3), np.float32)
        self._seeds: tuple[tuple[object, ...], Any] = ((), None)
        self._lookup: tuple[str, Any] = ("", None)
        self._lines: tuple[tuple[object, ...], Any] = ((), None)
        self._particles: tuple[tuple[object, ...], Any, Any] = ((), None, None)
        self._head = 0
        self._advections = 0
        self._shown: set[str] = set()
        described = read_attributes(
            self.prim, "PhysioFieldAPI", instance=self._velocity_name
        )
        if described.get("colormap") in colormaps:
            self.colormap = described["colormap"]
        self._show_first_view(read_attributes(self.prim, "PhysioFlowDisplayAPI"))

    def _show_first_view(self, view: dict[str, Any]) -> None:
        """Apply the settings of the file; what it leaves out stays as computed."""
        if "mode" in view:
            self.set_mode(view["mode"])
        if "seeding" in view:
            self.set_seeding(view["seeding"])
        if view.get("cut_face") in self.cut_fields:
            self.set_cut_face(view["cut_face"])
        if "max_speed_m_s" in view:
            self.set_speed_limit(view["max_speed_m_s"])
        self.set_streamlines(
            view.get("streamline_count", self.streamline_count),
            view.get("streamline_length_mm", 1e3 * self.streamline_length_m) * 1e-3,
        )
        self.set_arrows(
            view.get("arrow_count", self.arrow_count),
            view.get("arrow_scale_s", self.arrow_scale_s),
        )
        radius_mm = view.get("particle_radius_mm")
        self.set_particles(
            view.get("particle_count", self.particle_count),
            view.get("particle_step_s"),
            view.get("trail_length"),
            None if radius_mm is None else radius_mm * 1e-3,
        )

    def _frame(self, index: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """World points [m] and velocity [m/s], Z up, of the mesh at a frame."""
        time = Usd.TimeCode(self.timecodes[index])
        points = np.asarray(self._points.Get(time), dtype=np.float64)
        matrix = np.array(UsdGeom.XformCache(time).GetLocalToWorldTransform(self.prim))
        velocity = np.asarray(self._velocity.ComputeFlattened(time), dtype=np.float64)
        points = (points @ matrix[:3, :3] + matrix[3, :3]) * self._scale
        velocity = velocity @ matrix[:3, :3]
        if self._y_up:
            points = np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)
            velocity = np.stack(
                [velocity[:, 0], -velocity[:, 2], velocity[:, 1]], axis=1
            )
        return points.astype(np.float32), velocity.astype(np.float32)

    def _read_tetrahedra(self, time: Usd.TimeCode) -> Any:
        """The vertex indices of the tetrahedra at a time, as a Warp array."""
        corners = np.asarray(self._corners.Get(time), dtype=np.int32)
        return wp.array(corners.reshape(-1, 4), dtype=wp.int32)

    def _field(self, name: str) -> UsdGeom.Primvar:
        """The primvar of a field of the mesh."""
        return UsdGeom.PrimvarsAPI(self.prim).GetPrimvar(f"{FIELD_PREFIX}{name}")

    def _vertex_fields(self) -> list[str]:
        """Names of the scalar and 3D vector fields at the vertices of the mesh."""
        names = []
        for primvar in UsdGeom.PrimvarsAPI(self.prim).GetPrimvars():
            one = np.asarray(primvar.GetTypeName().scalarType.defaultValue)
            if (
                primvar.GetPrimvarName().startswith(FIELD_PREFIX)
                and primvar.GetInterpolation() == UsdGeom.Tokens.vertex
                and primvar.GetElementSize() == 1
                and one.dtype.kind in "fiu"
                and one.shape in ((), (3,))
            ):
                names.append(primvar.GetPrimvarName().removeprefix(FIELD_PREFIX))
        return names

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lower and upper corners [m] of the mesh at the first frame that has
        points."""
        frames = (self._frame(index)[0] for index in range(self.frame_count))
        points = next(points for points in frames if len(points))
        return points.min(axis=0).astype(np.float64), points.max(axis=0).astype(
            np.float64
        )

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """The speed range [m/s], which is the same for every frame."""
        return self.speed_limits()

    def speed_limits(self) -> tuple[float, float]:
        """Speeds [m/s] at the ends of the colormap; the lower one is zero."""
        if self.manual_speed_limit is not None:
            return 0.0, self.manual_speed_limit
        return 0.0, self._speed_limit

    def adopt(self, other: VisualizeFlowUSD) -> None:
        """Draw as another flow field was drawn, and under its drawing name,
        for a file that replaces it.

        A setting that follows from the size or the speeds of the file is taken
        over only if it was changed; else it stays as computed for this file.
        """
        if other.cut_face in self.cut_fields:
            self.cut_face = other.cut_face
        for name in (
            "drawing_name",
            "mode",
            "seeding",
            "colormap",
            "manual_speed_limit",
            "streamline_count",
            "arrow_count",
            "particle_count",
            "trail_length",
            "particle_life",
        ):
            setattr(self, name, getattr(other, name))
        for name, computed in other._computed.items():
            value = getattr(other, name)
            # The panel gives back an unchanged value in single precision.
            if not math.isclose(value, computed, rel_tol=1e-6):
                setattr(self, name, value)

    def set_mode(self, mode: str) -> None:
        """Draw nothing, streamlines, arrows or particles; see ``MODES``."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode = mode

    def set_seeding(self, seeding: str) -> None:
        """Seed on the plane of :meth:`set_seed_plane` or over the whole lumen.

        Without a plane, ``"cutting plane"`` seeds the whole lumen; a plane
        that does not cross the lumen gives no seeds, and nothing is drawn.
        """
        if seeding not in self.SEEDINGS:
            raise ValueError(f"seeding must be one of {self.SEEDINGS}")
        self.seeding = seeding

    def set_seed_plane(
        self,
        origin: Optional[NDArray[np.float64]],
        normal: Optional[NDArray[np.float64]] = None,
    ) -> None:
        """Give the plane [m, Z up] whose cut through the lumen holds the seeds.

        Args:
            origin: A point on the plane, or ``None`` for no plane.
            normal: Unit normal of the plane.
        """
        if origin is None or normal is None:
            self.seed_plane = None
        else:
            self.seed_plane = (*(float(c) for c in origin), *(float(c) for c in normal))

    @property
    def shown(self) -> bool:
        """Whether the flow or a cut face is shown."""
        return self.mode != "none" or bool(self.cut_face)

    @property
    def cuts_velocity(self) -> bool:
        """Whether the cut face shows the speed."""
        return bool(self.cut_face == self._velocity_name)

    @property
    def shows_speed(self) -> bool:
        """Whether a color of this layer means a speed."""
        return self.mode != "none" or self.cuts_velocity

    def set_cut_face(self, field: str) -> None:
        """Show the face where the plane of :meth:`set_seed_plane` cuts the mesh.

        Args:
            field: One of :attr:`cut_fields`, or an empty string for no face.
                The face shows the values of a scalar field and the length of a
                vector field.
        """
        if field and field not in self.cut_fields:
            raise ValueError(f"cut_face must be one of {self.cut_fields}")
        self.cut_face = field

    def cut_colormap(self) -> str:
        """The matplotlib colormap of the cut face."""
        from matplotlib import colormaps

        if self.cuts_velocity:
            return self.colormap
        if self.cut_look is not None:
            return self.cut_look[0]
        described = read_attributes(self.prim, "PhysioFieldAPI", instance=self.cut_face)
        colormap = described.get("colormap", "")
        return colormap if colormap in colormaps else "viridis"

    def cut_limits(self) -> tuple[float, float]:
        """Values at the ends of the colormap of the cut face.

        They are those of the speed for the velocity, and else those of a surface
        that shows the field, of the file, or of all frames.
        """
        if self.cuts_velocity:
            return self.speed_limits()
        if self.cut_look is not None:
            return self.cut_look[1]
        if self.cut_face not in self._cut_ranges:
            described = read_attributes(
                self.prim, "PhysioFieldAPI", instance=self.cut_face
            )
            low, high = described.get("display_range", (0.0, 0.0))
            if not low < high:
                frames = [self._cut_values(i) for i in range(self.frame_count)]
                shown = np.concatenate(
                    [
                        values[:, 0] if scalar else np.linalg.norm(values, axis=1)
                        for values, scalar in frames
                    ]
                )
                if len(shown):
                    low, high = float(shown.min()), float(shown.max())
            self._cut_ranges[self.cut_face] = (low, max(high, low + 1e-9))
        return self._cut_ranges[self.cut_face]

    def set_colormap(self, colormap: str) -> None:
        """Choose the matplotlib colormap of the speed."""
        from matplotlib import colormaps

        if colormap not in colormaps:
            raise ValueError(f"Unknown colormap: {colormap}")
        self.colormap = colormap

    def set_speed_limit(self, speed_m_s: Optional[float]) -> None:
        """Set the speed [m/s] at the upper end of the colormap.

        ``None`` returns to the percentile of all frames.
        """
        if speed_m_s is not None and speed_m_s <= 0:
            raise ValueError("The speed limit must be positive")
        self.manual_speed_limit = speed_m_s

    def set_streamlines(self, count: int, length_m: float) -> None:
        """Set the number of streamlines and the length [m] each is traced."""
        if count < 1 or length_m <= 0:
            raise ValueError("count and length_m must be positive")
        self.streamline_count, self.streamline_length_m = int(count), float(length_m)

    def set_arrows(self, count: int, scale_s: float) -> None:
        """Set the number of arrows and their length [m] per speed [m/s]."""
        if count < 1 or scale_s <= 0:
            raise ValueError("count and scale_s must be positive")
        self.arrow_count, self.arrow_scale_s = int(count), float(scale_s)

    def set_particles(
        self,
        count: int,
        step_s: Optional[float] = None,
        trail_length: Optional[int] = None,
        radius_m: Optional[float] = None,
    ) -> None:
        """Set the particles; an omitted value is kept.

        Args:
            count: Number of particles.
            step_s: Time [s] that a particle moves per drawn frame.
            trail_length: Past positions kept per particle; below two, no
                trail is drawn.
            radius_m: Radius [m] of the drawn particles.
        """
        if count < 1:
            raise ValueError("count must be positive")
        if (step_s is not None and step_s <= 0) or (
            radius_m is not None and radius_m <= 0
        ):
            raise ValueError("step_s and radius_m must be positive")
        self.particle_count = int(count)
        if step_s is not None:
            self.particle_step_s = float(step_s)
        if trail_length is not None:
            self.trail_length = max(int(trail_length), 0)
        if radius_m is not None:
            self.particle_radius_m = float(radius_m)

    def _load(self) -> bool:
        """Sample the shown frame onto the grid, once per frame.

        Returns:
            Whether the frame has a mesh; one without points or tetrahedra
            has no flow.
        """
        if self._loaded == self.index:
            return True
        points, velocity = self._frame(self.index)
        if self._corners.GetNumTimeSamples() > 1:
            self._tetrahedra = self._read_tetrahedra(
                Usd.TimeCode(self.timecodes[self.index])
            )
        if not len(points) or not self._tetrahedra.shape[0]:
            return False
        self.tracers.load_tetrahedra(
            points, self._tetrahedra, velocity, self._dimensions
        )
        if not len(self._lumen):
            # Seeds come from the lumen of the first frame shown that has one,
            # so they do not jump from frame to frame when the wall moves.
            self._seeds = ((), None)
            assert self.tracers.mask is not None
            inside = np.argwhere(self.tracers.mask.numpy() > 0.5)  # type: ignore[attr-defined]
            self._lumen = (self._origin + self.tracers.spacing * inside).astype(
                np.float32
            )
        self._loaded = self.index
        return True

    def _seed_points(self, count: int) -> tuple[tuple[object, ...], Any]:
        """A key of the seed choice and up to ``count`` seeds as a Warp array,
        or ``None`` when the seed plane does not cross the lumen."""
        plane = self.seed_plane if self.seeding == self.SEEDINGS[0] else None
        key = (count, plane)
        if self._seeds[0] != key:
            candidates = self._lumen
            if plane is not None:
                origin, normal = np.array(plane[:3]), np.array(plane[3:])
                height = (candidates - origin) @ normal
                near = np.abs(height) <= 0.5 * self.tracers.spacing
                # The grid points next to the plane, moved onto it.
                candidates = (candidates[near] - height[near, None] * normal).astype(
                    np.float32
                )
            picks = np.random.default_rng(0).choice(
                len(candidates), min(count, len(candidates)), replace=False
            )
            seeds = self.tracers.seeds(candidates[picks]) if len(picks) else None
            self._seeds = (key, seeds)
        return self._seeds

    def _cut_values(self, index: int) -> tuple[NDArray[np.float32], bool]:
        """The field of the cut face at a frame as (n, 3) values, and whether it
        is a scalar, which is in the first column. A field without a value at the
        frame gives none."""
        if self.cuts_velocity:
            return self._frame(index)[1], False
        time = Usd.TimeCode(self.timecodes[index])
        flattened = self._field(self.cut_face).ComputeFlattened(time)
        if flattened is None:
            return np.empty((0, 3), np.float32), True
        values = np.asarray(flattened, dtype=np.float32)
        if values.ndim == 2:
            return values, False
        return np.pad(values[:, None], ((0, 0), (0, 2))), True

    def _draw_cut(self, target: DrawTarget) -> None:
        """Send the face where the plane cuts the mesh, or hide it."""
        name = f"flow{self.name}/cut"
        if not self.cut_face or self.seed_plane is None:
            if self.cut_drawn:
                empty = wp.empty(0, dtype=wp.vec3)
                target.log_mesh(
                    name, empty, wp.empty(0, dtype=wp.int32), hidden=True, on_plane=True
                )
            self.cut_drawn = False
            return
        key = (self.index, self.cut_face)
        if self._cut_arrays[0] != key:
            vertices, _ = self._frame(self.index)
            values, scalar = self._cut_values(self.index)
            tetrahedra = self._tetrahedra
            if self._corners.GetNumTimeSamples() > 1:
                tetrahedra = self._read_tetrahedra(
                    Usd.TimeCode(self.timecodes[self.index])
                )
            if len(values) != len(vertices) or not len(vertices):
                # A frame without the mesh or the field has nothing to cut.
                tetrahedra = wp.empty((0, 4), dtype=wp.int32)
            self._cut_arrays = (
                key,
                (
                    wp.array(vertices, dtype=wp.vec3),
                    wp.array(values, dtype=wp.vec3),
                    scalar,
                    tetrahedra,
                ),
            )
        plane = np.array(self.seed_plane)
        points, values, scalar, tetrahedra = self._cut_arrays[1]
        corners, field = ProcessCutFace.cut(
            points, values, scalar, tetrahedra, plane[:3], plane[3:]
        )
        low, high = self.cut_limits()
        shown = (field.numpy() - low) / (high - low)
        self.cut_drawn = bool(len(shown))
        target.log_mesh(
            name,
            corners,
            wp.array(np.arange(len(shown)), dtype=wp.int32),
            scalars=wp.array(shown, dtype=wp.float32),
            colormap=self.cut_colormap(),
            dynamic=True,
            backface_culling=False,
            on_plane=True,
        )

    def _colors(self) -> Any:
        """The lookup table of the colormap, uploaded once per colormap."""
        if self._lookup[0] != self.colormap:
            self._lookup = (self.colormap, self.tracers.lookup(self.colormap))
        return self._lookup[1]

    def _hide(self, target: DrawTarget, keep: tuple[str, ...]) -> None:
        """Hide what was drawn before and is not part of the mode.

        Names start with ``flow``, not with the prim path: ViewerRTX makes a
        prim of every name, and one under the mesh's prim is hidden with it.
        """
        empty = wp.zeros(1, dtype=wp.vec3)
        for kind in sorted(self._shown.difference(keep)):
            name = f"flow{self.name}/{kind}"
            if kind == "particles":
                target.log_points(name, empty, 0.0, (0.0, 0.0, 0.0), hidden=True)
            elif kind == "arrows":
                target.log_arrows(name, empty, empty, None, hidden=True)
            else:
                target.log_lines(name, empty, empty, None, hidden=True)
        self._shown.intersection_update(keep)

    def draw(self, target: DrawTarget) -> None:
        """Send the tracers and the cut face of the current frame to a viewer."""
        self._draw_cut(target)
        kinds: dict[str, tuple[str, ...]] = {
            "none": (),
            "streamlines": ("streamlines",),
            "arrows": ("arrows",),
            "particles": ("particles", "trails")
            if self.trail_length >= 2
            else ("particles",),
        }
        counts = {
            "streamlines": self.streamline_count,
            "arrows": self.arrow_count,
            "particles": self.particle_count,
        }
        seeds = None
        if self.mode != "none" and self._load():
            seed_key, seeds = self._seed_points(counts[self.mode])
        if seeds is None:
            self._hide(target, ())
            return
        self._hide(target, kinds[self.mode])
        tracers, limits, lookup = self.tracers, self.speed_limits(), self._colors()
        width = 0.15 * tracers.spacing
        name = f"flow{self.name}"
        self._shown.update(kinds[self.mode])
        if self.mode == "streamlines":
            step = 0.5 * tracers.spacing
            steps = max(int(self.streamline_length_m / step), 1)
            key = (self.index, seed_key, steps, self.colormap, limits)
            if self._lines[0] != key:
                starts, ends = tracers.streamlines(seeds, steps, step)
                colors = tracers.colors(starts, lookup, limits)
                self._lines = (key, (starts, ends, colors))
            starts, ends, colors = self._lines[1]
            target.log_lines(f"{name}/streamlines", starts, ends, colors, width=width)
        elif self.mode == "arrows":
            target.log_arrows(
                f"{name}/arrows",
                seeds,
                tracers.arrows(seeds, self.arrow_scale_s),
                tracers.colors(seeds, lookup, limits),
                width=2.0 * width,
            )
        else:
            self._draw_particles(target, name, width, seed_key, seeds)

    def _draw_particles(
        self,
        target: DrawTarget,
        name: str,
        width: float,
        seed_key: tuple[object, ...],
        seeds: Any,
    ) -> None:
        """Move the particles a step and send them, with their trails."""
        tracers, limits, lookup = self.tracers, self.speed_limits(), self._colors()
        key = (seed_key, self.particle_count, self.trail_length)
        if self._particles[0] != key:
            picks = np.random.default_rng(1).choice(seeds.shape[0], self.particle_count)
            positions = tracers.seeds(seeds.numpy()[picks])
            trail = (
                tracers.trail(positions, self.trail_length)
                if self.trail_length >= 2
                else None
            )
            self._particles = (key, positions, trail)
            self._head = 0
        _, positions, trail = self._particles
        if trail is not None:
            self._head = (self._head + 1) % self.trail_length
        tracers.advect(
            positions,
            seeds,
            self.particle_step_s,
            self._advections,
            respawn=1.0 / self.particle_life,
            trail=trail,
            head=self._head,
        )
        self._advections += 1
        target.log_points(
            f"{name}/particles",
            positions,
            self.particle_radius_m,
            tracers.colors(positions, lookup, limits),
        )
        if trail is not None:
            starts, ends, colors = tracers.trail_segments(
                trail, self._head, lookup, limits
            )
            target.log_lines(f"{name}/trails", starts, ends, colors, width=width)
