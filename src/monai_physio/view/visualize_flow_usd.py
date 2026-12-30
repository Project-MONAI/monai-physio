"""Show a velocity or displacement field of a USD file as streamlines, arrows or particles.

:class:`VisualizeFlowUSD` reads one ``UsdGeom.TetMesh``, or one grid with
``PhysioGridAPI``, that carries a per-point vector primvar whose name starts with
``velocity`` or is ``displacement_m``, as
:meth:`monai_physio.aorta.AortaVisualizeFlow.save_flow_usd` and
:class:`monai_physio.ConvertFieldsToUSD` write them, and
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

A displacement is drawn in the same way, as arrows of its own length or as
streamlines. It carries no particles. What is said here of a velocity [m/s] and a
speed holds for a displacement [m] and its length.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar, Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray
from pxr import Usd, UsdGeom

from ..usd_schema import FIELD_PREFIX, FLOW_MODES, read_attributes
from .process_cut_face import ProcessCutFace
from .process_flow_tracers import ProcessFlowTracers
from .visualize_base import DrawTarget, VisualizeBase


class VisualizeFlowUSD(VisualizeBase):
    """Trace the velocity or displacement in a tetrahedral mesh or a grid on the GPU."""

    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {"speed": ("speed (m/s)", "turbo")}
    #: Quantity of the field -> label, colormap and factor of its scalar bar.
    QUANTITIES: ClassVar[dict[str, tuple[str, str, float]]] = {
        "velocity": (*FIELDS["speed"], 1.0),
        "displacement": ("displacement (mm)", "viridis", 1e3),
    }
    #: Where seeds are placed; the plane one needs :meth:`set_seed_plane`.
    SEEDINGS = ("cutting plane", "whole lumen")
    #: Grid points along the longest side of the mesh.
    GRID_CELLS = 192
    #: The upper end of the speed range is this percentile of the vertex
    #: speeds of all frames.
    SPEED_PERCENTILE = 99.0

    @classmethod
    def _vector_primvar(cls, prim: Usd.Prim) -> Optional[UsdGeom.Primvar]:
        """The per-vertex vector primvar of a prim whose name starts with
        ``velocity``, else the one named ``displacement_m``."""
        for quantity in cls.QUANTITIES:
            for primvar in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
                name = primvar.GetPrimvarName().removeprefix(FIELD_PREFIX)
                # A displacement is drawn as long as it is, so its unit matters.
                named = (
                    name.startswith(quantity)
                    if quantity == "velocity"
                    else name == "displacement_m"
                )
                if named and primvar.GetInterpolation() == UsdGeom.Tokens.vertex:
                    samples = primvar.GetAttr().GetTimeSamples()
                    value = primvar.Get(
                        samples[0] if samples else Usd.TimeCode.Default()
                    )
                    array = np.asarray([] if value is None else value)
                    if array.ndim == 2 and array.shape[1] == 3:
                        return primvar
        return None

    @staticmethod
    def _grid_dimensions(prim: Usd.Prim) -> Optional[tuple[int, int, int]]:
        """Number of points of a grid along i, j and k; ``None`` for another prim."""
        size = read_attributes(prim, "PhysioGridAPI").get("dimensions")
        return None if size is None else (int(size[0]), int(size[1]), int(size[2]))

    @classmethod
    def flow_prims(cls, path: Path) -> list[str]:
        """Paths of the tetrahedral meshes and grids of a USD file that carry a
        velocity or a displacement."""
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError(f"Cannot open USD stage: {path}")
        return [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if (prim.IsA(UsdGeom.TetMesh) or cls._grid_dimensions(prim) is not None)
            and cls._vector_primvar(prim) is not None
        ]

    def __init__(
        self, path: Path, prim_path: Optional[str] = None, *, loop: bool = True
    ) -> None:
        """Open the stage and prepare the grid that the velocity is traced on.

        The primvar is taken as metres per second, or metres for a displacement, in
        the axes of the stage.

        Args:
            path: A ``.usd``, ``.usda`` or ``.usdc`` file.
            prim_path: The tetrahedral mesh or grid to show; the first of
                :meth:`flow_prims` when omitted.
            loop: Wrap around after the last frame while playing.
        """
        from matplotlib import colormaps

        prims = self.flow_prims(path)
        if not prims:
            raise ValueError(
                f"No tetrahedral mesh or grid with a velocity or displacement in {path}"
            )
        if prim_path is not None and prim_path not in prims:
            raise ValueError(f"{prim_path} is not one of: {', '.join(prims)}")
        self.stage = Usd.Stage.Open(str(path))
        self.path = Path(path)
        self.prim = self.stage.GetPrimAtPath(prim_path or prims[0])
        self.name = str(self.prim.GetPath())
        primvar = self._vector_primvar(self.prim)
        assert primvar is not None
        self._velocity = primvar
        self._velocity_name = primvar.GetPrimvarName().removeprefix(FIELD_PREFIX)
        #: What the field is: one of :attr:`QUANTITIES`.
        self.quantity = next(
            name for name in self.QUANTITIES if self._velocity_name.startswith(name)
        )
        self._grid = self._grid_dimensions(self.prim)
        self._points = UsdGeom.PointBased(self.prim).GetPointsAttr()
        self._corners = UsdGeom.TetMesh(self.prim).GetTetVertexIndicesAttr()
        # What places the points: they and the tetrahedra, or the grid.
        placing: tuple[Any, ...] = (
            (UsdGeom.Xformable(self.prim),)
            if self._grid
            else (self._points, self._corners)
        )
        #: Fields that can color the cut face, which only tetrahedra have.
        self.cut_fields = [] if self._grid else self._vertex_fields()
        # The frames of the fields, of the points and of the tetrahedra, which may
        # differ.
        fields = [self._field(name) for name in self.cut_fields]
        samples = sorted(
            {
                time
                for sampled in (primvar, *placing, *fields)
                for time in sampled.GetTimeSamples()
            }
        )
        self.timecodes: list[float] = samples or [self.stage.GetStartTimeCode()]
        rate = self.stage.GetTimeCodesPerSecond() or 24.0
        super().__init__(np.asarray(self.timecodes, dtype=np.float64) / rate, loop=loop)
        label, colormap, _ = self.QUANTITIES[self.quantity]
        self.fields = {"speed": (label, colormap)}
        self._y_up = UsdGeom.GetStageUpAxis(self.stage) == UsdGeom.Tokens.y
        self._scale = UsdGeom.GetStageMetersPerUnit(self.stage) or 1.0

        lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
        speeds = []
        for index in range(self.frame_count):
            points, velocity = self._frame(index)
            if not len(points):
                continue
            low, high = self._box(index, points)
            lower, upper = np.minimum(lower, low), np.maximum(upper, high)
            speeds.append(np.linalg.norm(velocity, axis=1))
        if not speeds:
            raise ValueError(f"{self.name} in {path} has no points with a value")
        if not all(np.isfinite(speed).all() for speed in speeds):
            raise ValueError(f"{self.name} in {path} has values that are not finite")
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
        self._tetrahedra: Any = (
            None if self._grid else self._read_tetrahedra(Usd.TimeCode.EarliestTime())
        )

        self.mode = self.modes[-1]
        self.seeding = "whole lumen"
        self.colormap = colormap
        #: Upper end [m/s] of the speed range set by hand; ``None`` uses the
        #: percentile of all frames.
        self.manual_speed_limit: Optional[float] = None
        self.streamline_count = 300
        self.streamline_length_m = 0.25 * self.size
        self.arrow_count = 1500
        #: Arrow length [m] per unit of speed [m/s]: the upper end of the
        #: speed range is drawn 3% of the size of the mesh long. A displacement is
        #: drawn as long as it is.
        self.arrow_scale_s = (
            0.03 * self.size / self._speed_limit if self.quantity == "velocity" else 1.0
        )
        self.particle_count = 5000
        # Arrows end, not start, at their seeds if these are where the
        # displacement has taken them.
        self._arriving = self._follows_the_field()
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
        self._has_field = False
        # The points of the tracer grid that seeds are taken from, and where they are.
        self._lumen: NDArray[np.float32] = np.empty((0, 3), np.float32)
        self._seeded: NDArray[np.bool_] = np.empty((0, 0, 0), np.bool_)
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

    @property
    def modes(self) -> tuple[str, ...]:
        """What can be drawn; see the module description."""
        return FLOW_MODES[self.quantity]

    def legend(self) -> tuple[str, str, tuple[float, float]]:
        """Label, colormap and values at the ends of the scalar bar of the speed."""
        label, _, factor = self.QUANTITIES[self.quantity]
        low, high = self.speed_limits()
        return label, self.colormap, (factor * low, factor * high)

    @property
    def _turn(self) -> NDArray[np.float64]:
        """The rotation from the axes of the stage to Z up."""
        y_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        return y_up if self._y_up else np.eye(3)

    def _grid_to_world(self, index: int) -> NDArray[np.float64]:
        """The 4 x 4 matrix from indices ``(i, j, k, 1)`` of the grid to the world
        [m], Z up, at a frame."""
        cache = UsdGeom.XformCache(Usd.TimeCode(self.timecodes[index]))
        place = np.array(cache.GetLocalToWorldTransform(self.prim)).T
        to_world = np.eye(4)
        to_world[:3] = self._scale * (self._turn @ place[:3])
        return to_world

    def _grid_velocity(self, index: int) -> NDArray[np.float32]:
        """Velocity [m/s], Z up, at every point of the grid at a frame, with i
        fastest."""
        time = Usd.TimeCode(self.timecodes[index])
        # The axes of the prim are those of the grid; its vectors are along the
        # axes that the grid is placed in.
        parent = UsdGeom.XformCache(time).GetParentToWorldTransform(self.prim)
        axes = self._turn @ np.array(parent).T[:3, :3]
        velocity = np.asarray(self._velocity.ComputeFlattened(time), dtype=np.float64)
        assert self._grid is not None
        if velocity.shape != (int(np.prod(self._grid)), 3):
            raise ValueError(f"{self.name} does not have one vector per grid point")
        return np.asarray(velocity @ axes.T, dtype=np.float32)

    def _box(
        self, index: int, points: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lower and upper corners [m] of the points of a frame; those of a grid
        reach half a cell farther, as its field does."""
        margin = np.zeros(3)
        if self._grid is not None:
            margin = 0.5 * np.abs(self._grid_to_world(index)[:3, :3]).sum(axis=1)
        return points.min(axis=0) - margin, points.max(axis=0) + margin

    def _follows_the_field(self) -> bool:
        """Whether the points of every frame are those at rest, which the file has
        without a time, moved by the displacement."""
        if self.quantity != "displacement" or self._grid is not None:
            return False
        rest = self._points.Get()
        if rest is None or not self._points.GetNumTimeSamples():
            return False
        for timecode in self.timecodes:
            points = np.asarray(self._points.Get(timecode), dtype=np.float64)
            moved = np.asarray(self._velocity.ComputeFlattened(Usd.TimeCode(timecode)))
            if len({points.shape, moved.shape, np.shape(rest)}) > 1 or not np.allclose(
                self._scale * (points - rest), moved, rtol=0.0, atol=1e-5
            ):
                return False
        return True

    def _frame(self, index: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """World points [m] and velocity [m/s], Z up, of the mesh at a frame.

        Those of a grid are its points with a velocity.
        """
        if self._grid is not None:
            velocity, to_world = self._grid_velocity(index), self._grid_to_world(index)
            inside = np.flatnonzero(velocity.any(axis=1))
            ijk = np.stack(np.unravel_index(inside, self._grid, order="F"), axis=1)
            world = ijk @ to_world[:3, :3].T + to_world[:3, 3]
            return world.astype(np.float32), velocity[inside]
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
        """Lower and upper corners [m] of the field at the first frame that has
        points."""
        frames = ((i, self._frame(i)[0]) for i in range(self.frame_count))
        return next(self._box(i, points) for i, points in frames if len(points))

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
        self.drawing_name = other.drawing_name
        if other.quantity != self.quantity:
            return
        if other.cut_face in self.cut_fields:
            self.cut_face = other.cut_face
        for name in (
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
        """Draw nothing, streamlines, arrows or particles: one of :attr:`modes`."""
        if mode not in self.modes:
            raise ValueError(f"mode must be one of {self.modes}")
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
            Whether the frame has a flow. A mesh without points or tetrahedra and
            a grid of zeros have none.
        """
        if self._loaded != self.index:
            self._has_field = self._sample()
            if self._has_field:
                self._find_lumen()
            self._loaded = self.index
        return self._has_field

    def _sample(self) -> bool:
        """Sample the shown frame onto the grid, if it has a flow."""
        if self._grid is not None:
            velocity = self._grid_velocity(self.index)
            if not velocity.any():
                return False
            to_index = np.linalg.inv(self._grid_to_world(self.index))
            self.tracers.load_grid(
                velocity.reshape(*self._grid, 3, order="F"),
                np.asarray(to_index, dtype=np.float64),
                self._dimensions,
            )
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
        return True

    def _find_lumen(self) -> None:
        """Take the seeds from the frame just sampled, unless it can use those there.

        Seeds come from the lumen of the first frame shown that has one, so they do
        not jump from frame to frame when the wall moves. The field of a grid can move
        or change its size: it keeps its seeds while more than half of the larger of
        both regions is common to them.
        """
        if len(self._lumen) and self._grid is None:
            return
        assert self.tracers.mask is not None
        inside = self.tracers.mask.numpy() > 0.5  # type: ignore[attr-defined]
        if len(self._lumen):
            common = int((inside & self._seeded).sum())
            if 2 * common > max(len(self._lumen), int(inside.sum())):
                return
        self._seeded = inside
        self._seeds = ((), None)
        lumen = self._origin + self.tracers.spacing * np.argwhere(inside)
        self._lumen = lumen.astype(np.float32)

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
            starts, ends = seeds, tracers.arrows(seeds, self.arrow_scale_s)
            if self._arriving:
                starts, ends = tracers.arrows(seeds, -self.arrow_scale_s), seeds
            target.log_arrows(
                f"{name}/arrows",
                starts,
                ends,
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
