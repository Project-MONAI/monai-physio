"""Write velocity and displacement fields into OpenUSD files as fields.

A field drawn as arrows or streamlines can only be looked at as it was drawn.
:class:`ConvertFieldsToUSD` stores the vectors themselves, described by the
attributes of :mod:`monai_physio.usd_schema`, so that ``monai-physio-view`` draws
the arrows, streamlines or particles that its user chooses; see
:class:`monai_physio.view.VisualizeFlowUSD`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Optional, Union

import itk
import numpy as np
import pyvista as pv
import vtk
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom, Vt

from .convert_to_usd_base import ConvertToUSDBase
from .convert_vtk_to_usd import (
    ConversionSettings,
    DataType,
    GenericArray,
    MaterialManager,
    MeshData,
    UsdMeshConverter,
    create_primvar,
    lps_normals_to_usd,
    lps_points_to_usd,
    sanitize_primvar_name,
)
from .process_flow_boundaries import ProcessFlowBoundaries
from .usd_schema import FLOW_MODES, describe_fields, write_attributes


class FieldQuantity(NamedTuple):
    """How a quantity is stored, and how its arrays are recognized by name."""

    #: Name of the field in the file, which ends in its unit.
    field: str
    #: Components of a value.
    components: int
    #: End of an array name -> factor from that unit to the one of the file.
    factors: Mapping[str, float]
    #: The end that is assumed for the name of the quantity alone; empty for none.
    assumed: str


class _Frame(NamedTuple):
    """One frame: values on the points of a grid or of tetrahedra."""

    is_grid: bool
    #: The matrix from grid indices to the USD frame, or the points [LPS mm].
    place: NDArray[np.float64]
    #: Number of grid points along i, j and k, or the corners of the tetrahedra.
    cells: NDArray[np.int32]
    #: Name -> values at the points, in LPS; those of a grid with i fastest.
    arrays: dict[str, NDArray[Any]]


class ConvertFieldsToUSD(ConvertToUSDBase):
    """Write the velocity or displacement field of one object into a USD file.

    The field is given on a regular grid or at the points of tetrahedra, at one or
    several times. It becomes ``/World/Fields/<name>``: an ``Xform`` with
    ``PhysioGridAPI``, or a ``TetMesh`` that other viewers do not draw. Its values
    are in SI units and in the axes of the file.

    An array is recognized by its name, in any case: ``velocity``,
    ``displacement`` or, on tetrahedra, ``pressure``, followed by anything and by
    its unit, as in ``velocity_mm_s`` and ``pressure_mmHg``. See
    :attr:`QUANTITIES` for the units. The names ``velocity`` and ``displacement``
    alone are taken as m/s and mm. :meth:`set_field` gives the meaning of an array
    with another name. One array is written for each quantity, the same in all
    frames: of those that state their unit, the one with the shortest name.

    A vector that is zero at a point of a grid means that the point is outside the
    field. A quantity that is zero at all points of a grid is not written.

    Example:
        >>> convert = ConvertFieldsToUSD("motion", ["phase0.mha", "phase1.mha"], [0, 1])
        >>> convert.add_to_usd("heart.usd")
    """

    GROUP = "Fields"
    #: Start of an array name -> what the array holds.
    QUANTITIES: ClassVar[Mapping[str, FieldQuantity]] = {
        "velocity": FieldQuantity(
            "velocity_m_s", 3, {"_m_s": 1.0, "_cm_s": 1e-2, "_mm_s": 1e-3}, "_m_s"
        ),
        "displacement": FieldQuantity(
            "displacement_m", 3, {"_m": 1.0, "_cm": 1e-2, "_mm": 1e-3}, "_mm"
        ),
        "pressure": FieldQuantity(
            "pressure_pa", 1, {"_pa": 1.0, "_mmhg": ProcessFlowBoundaries.MMHG_PA}, ""
        ),
    }

    def __init__(
        self,
        name: str,
        frames: Sequence[
            Union[itk.Image, pv.ImageData, pv.UnstructuredGrid, str, Path]
        ],
        times_s: Optional[Sequence[float]] = None,
        log_level: int | str = logging.INFO,
    ) -> None:
        """Name the field and its frames.

        Args:
            name: Name of the field in the scene.
            frames: The field at each time, in LPS millimetres: an ITK image of
                vectors, such as a displacement field [mm]; an image or
                tetrahedra of PyVista or VTK with point arrays; or a file of
                either. The frames of a grid have the same number of points. A
                file is read when it is needed, so the frames need not fit in
                memory together.
            times_s: Time of each frame on the clock of the USD file; needed for
                more than one frame.
            log_level: Logging level.
        """
        super().__init__(name, log_level)
        if not frames:
            raise ValueError("At least one frame is required")
        if times_s is None and len(frames) > 1:
            raise ValueError("A field that changes needs the time of each frame")
        if times_s is not None and len(times_s) != len(frames):
            raise ValueError(f"{len(frames)} frames but {len(times_s)} times")
        if times_s is not None and len(set(times_s)) != len(times_s):
            raise ValueError("The frames need different times")
        self.frames = list(frames)
        self.times_s = None if times_s is None else [float(t) for t in times_s]
        self.mode: Optional[str] = None
        #: Quantity -> name of its array, ``None`` for the only vectors, and factor.
        self._chosen: dict[str, tuple[Optional[str], float]] = {}
        # What check() finds out about the frames: quantity -> array and factor.
        self._sources: dict[str, tuple[str, float]] = {}
        #: Arrays of any frame that are not written -> their number of components.
        self._left: dict[str, int] = {}
        self._moves = False
        self._recut = False
        self._rest_mm: Optional[NDArray[np.float64]] = None

    def set_field(
        self, quantity: str, factor: float = 1.0, array: Optional[str] = None
    ) -> None:
        """Say which array holds a quantity, whatever its name.

        Args:
            quantity: ``"velocity"``, ``"displacement"`` or ``"pressure"``.
            factor: What the values are multiplied by to get m/s, m or Pa.
            array: Name of the array. When omitted, the only one with the
                components of the quantity in all frames, as an ITK image has.
        """
        if quantity not in self.QUANTITIES:
            raise ValueError(f"quantity must be one of {tuple(self.QUANTITIES)}")
        if not factor > 0:
            raise ValueError("factor must be positive")
        self._chosen[quantity] = (array, float(factor))

    def set_display(self, mode: str) -> None:
        """Choose how the field is shown first.

        Args:
            mode: ``"none"``, ``"streamlines"``, ``"arrows"`` or, for a velocity,
                ``"particles"``. By default a velocity is shown as particles, and
                a displacement as arrows of its own length.
        """
        if mode not in FLOW_MODES["velocity"]:
            raise ValueError(f"mode must be one of {FLOW_MODES['velocity']}")
        self.mode = mode

    @classmethod
    def can_hold_field(cls, mesh: Any) -> bool:
        """Whether a PyVista mesh is of a kind that can be written: grid or tetrahedra."""
        return isinstance(mesh, pv.ImageData) or cls._is_tetrahedra(mesh)

    @classmethod
    def has_field(
        cls, mesh: Union[pv.DataSet, vtk.vtkDataSet], array: Optional[str] = None
    ) -> bool:
        """Whether a mesh is a grid or tetrahedra with a velocity or displacement.

        Args:
            mesh: Any PyVista or VTK mesh.
            array: Name of an array of vectors that counts as one.
        """
        mesh = mesh if isinstance(mesh, pv.DataSet) else pv.wrap(mesh)
        if not cls.can_hold_field(mesh):
            return False
        components = {
            name: cls._components(np.asarray(mesh.point_data[name]))
            for name in mesh.point_data
        }
        return (array is not None and components.get(array) == 3) or any(
            cls.QUANTITIES[quantity].components == 3
            for quantity in cls._recognized(components)
        )

    @staticmethod
    def _is_tetrahedra(mesh: Any) -> bool:
        """Whether a mesh has tetrahedra and no other cells."""
        return isinstance(mesh, pv.UnstructuredGrid) and set(
            np.unique(mesh.celltypes)
        ) == {pv.CellType.TETRA}

    @staticmethod
    def _components(values: NDArray[Any]) -> int:
        """Number of components of each value; 0 for what is not a number."""
        if values.dtype.kind not in "fiu":
            return 0
        return 1 if values.ndim == 1 else int(values.shape[1])

    @staticmethod
    def _is_bare(name: str, quantity: str) -> bool:
        """Whether an array name is that of the quantity alone, without a unit."""
        return sanitize_primvar_name(name).lower() == quantity

    @classmethod
    def _recognized(cls, components: Mapping[str, int]) -> dict[str, dict[str, str]]:
        """Quantity -> name of each array that holds it -> the unit it is in.

        Args:
            components: Array name -> number of components.
        """
        found: dict[str, dict[str, str]] = {}
        for name, count in components.items():
            lowered = sanitize_primvar_name(name).lower()
            for quantity, kind in cls.QUANTITIES.items():
                if count != kind.components or not lowered.startswith(quantity):
                    continue
                ends = [end for end in kind.factors if lowered.endswith(end)]
                bare = cls._is_bare(name, quantity)
                unit = ends[0] if ends else kind.assumed if bare else ""
                if unit:
                    found.setdefault(quantity, {})[name] = unit
        return found

    def _choose(
        self, components: Mapping[str, int], is_grid: bool
    ) -> dict[str, tuple[str, float]]:
        """Quantity -> name of the array to write for it, and its factor.

        Args:
            components: Array name -> number of components, of the arrays that all
                frames have.
            is_grid: Whether the arrays are on a grid.

        Raises:
            ValueError: If an array of :meth:`set_field` is missing, or there is
                neither a velocity nor a displacement.
        """
        every = " in every frame" if len(self.frames) > 1 else ""
        sources: dict[str, tuple[str, float]] = {}
        for quantity, (array, factor) in self._chosen.items():
            count = self.QUANTITIES[quantity].components
            fitting = [
                name
                for name, own in components.items()
                if own == count and array in (None, name)
            ]
            if len(fitting) != 1:
                wanted = f"array {array}" if array is not None else "single array"
                raise ValueError(
                    f"{self.name} has no {wanted} with {count} component(s) for the "
                    f"{quantity}{every}"
                )
            sources[quantity] = (fitting[0], factor)
        taken = {name for name, _ in sources.values()}
        free = {name: own for name, own in components.items() if name not in taken}
        for quantity, units in self._recognized(free).items():
            if quantity not in sources:
                # A name that is only the quantity does not say the unit.
                name = min(
                    units,
                    key=lambda name: (self._is_bare(name, quantity), len(name), name),
                )
                factor = self.QUANTITIES[quantity].factors[units[name]]
                sources[quantity] = (name, factor)
        if is_grid:
            # Nothing shows a scalar on a grid; images are for those.
            sources.pop("pressure", None)
        if not {"velocity", "displacement"}.intersection(sources):
            raise ValueError(
                f"{self.name} has neither a velocity nor a displacement{every}; its "
                f"arrays: {', '.join(components) or 'none'}"
            )
        return sources

    def _values(self, frame: _Frame) -> dict[str, NDArray[np.float64]]:
        """Field name -> values of a frame in the unit of the file, in LPS."""
        return {
            self.QUANTITIES[quantity].field: factor
            * np.asarray(frame.arrays[name], dtype=np.float64)
            for quantity, (name, factor) in self._sources.items()
        }

    @classmethod
    def _read(cls, source: Any) -> _Frame:
        """Return a frame, read from its file if need be.

        Raises:
            TypeError: If it is another kind of mesh.
            ValueError: If it is an image without 3D vectors, or of one slice.
        """
        if isinstance(source, (str, Path)):
            is_vtk = Path(source).suffix.lower() in (".vtk", ".vti", ".vtu")
            source = pv.read(str(source)) if is_vtk else itk.imread(str(source))
        if isinstance(source, vtk.vtkDataSet) and not isinstance(source, pv.DataSet):
            source = pv.wrap(source)
        if isinstance(source, pv.DataSet):
            arrays = {
                name: np.asarray(source.point_data[name]) for name in source.point_data
            }
            if cls._is_tetrahedra(source):
                return _Frame(
                    False,
                    np.array(source.points, dtype=np.float64),
                    source.cells_dict[np.uint8(pv.CellType.TETRA)].astype(np.int32),
                    arrays,
                )
            if not isinstance(source, pv.ImageData):
                raise TypeError("A field must be on an image or on tetrahedra only")
            size = source.dimensions
            grid = pv.array_from_vtkmatrix(source.GetIndexToPhysicalMatrix())
            # The first point, which in an extracted part is not at index 0.
            grid = np.array(grid, dtype=np.float64)
            grid[:3, 3] += grid[:3, :3] @ np.array(source.extent[::2])
            place = cls._LPS_MM_TO_USD @ grid
        else:
            vectors = itk.array_view_from_image(source)
            if vectors.ndim != 4 or vectors.shape[3] != 3:
                raise ValueError("An ITK image of a field must hold 3D vectors")
            size = vectors.shape[2::-1]
            arrays = {"displacement_mm": vectors.reshape(-1, 3)}
            place = cls._index_to_usd(source)
        if min(size) < 2:
            raise ValueError("A grid needs two points or more along each axis")
        return _Frame(True, place, np.array(size, dtype=np.int32), arrays)

    def check(self) -> None:
        """Read every frame, to find what is wrong with one before writing, and what
        stays the same in all of them.

        Raises:
            TypeError: If a frame is another kind of mesh.
            ValueError: If no field is in all frames, the frames do not fit together
                or a value is not finite, if a field on a grid is zero everywhere, or
                if a displacement is to be shown as particles.
        """
        self._moves = self._recut = False
        first: Optional[_Frame] = None
        components: dict[str, int] = {}
        seen: dict[str, int] = {}
        for source in self.frames:
            frame = self._read(source)
            own = {name: self._components(v) for name, v in frame.arrays.items()}
            seen.update(own)
            if first is None:
                first, components = frame, own
                continue
            if frame.is_grid != first.is_grid:
                raise ValueError("The frames mix grids and tetrahedra")
            if frame.is_grid and not np.array_equal(frame.cells, first.cells):
                raise ValueError("The grids of the frames differ in size")
            self._recut |= not np.array_equal(frame.cells, first.cells)
            # The place of a grid is computed, in metres; points are as given.
            self._moves |= frame.place.shape != first.place.shape or not np.allclose(
                frame.place, first.place, rtol=0.0, atol=1e-9 if frame.is_grid else 0.0
            )
            components = {
                name: count
                for name, count in components.items()
                if own.get(name) == count
            }
        assert first is not None
        self._sources = self._choose(components, first.is_grid)

        follows = "displacement" in self._sources and not first.is_grid
        follows = follows and self._moves and not self._recut
        rest: Optional[NDArray[np.float64]] = None
        nonzero: set[str] = set()
        for source in self.frames:
            frame = self._read(source)
            values = self._values(frame)
            for name, data in {"place": frame.place, **values}.items():
                # Also what single precision, as in the file, cannot hold.
                if not (np.abs(data) <= np.finfo(np.float32).max).all():
                    raise ValueError(
                        f"The {name} of {self.name} has values that are not finite"
                        + ("; zero leaves a grid point out" if first.is_grid else "")
                    )
                if data.any():
                    nonzero.add(name)
            if follows:
                shape = frame.place - 1e3 * values["displacement_m"]
                rest = shape if rest is None else rest
                # Else the displacement is not from one shape to that of each frame.
                follows = rest.shape == shape.shape and np.allclose(
                    rest, shape, rtol=0.0, atol=1e-2
                )
        if first.is_grid:
            # The points of a grid are outside a field that is zero everywhere.
            for quantity in list(self._sources):
                if self.QUANTITIES[quantity].field not in nonzero:
                    if quantity in self._chosen or len(self._sources) == 1:
                        raise ValueError(
                            f"The {quantity} of {self.name} is zero everywhere"
                        )
                    del self._sources[quantity]
        if self.mode is not None and self.mode not in self._modes():
            raise ValueError(f"{self.name} cannot be shown as {self.mode}")
        taken = [name for name, _ in self._sources.values()]
        self._left = {name: n for name, n in seen.items() if name not in taken}
        self._rest_mm = rest if follows else None

    def _modes(self) -> tuple[str, ...]:
        """The ways to show the checked frames; the last one is the default."""
        return FLOW_MODES["velocity" if "velocity" in self._sources else "displacement"]

    def _write(self, stage: Usd.Stage) -> Usd.Prim:
        """Write the checked frames."""
        path = self._clear_place(stage)
        rate = stage.GetTimeCodesPerSecond()
        codes = None
        if self.times_s is not None:
            # Rounded, so that a time code n that was given as the time n / rate is
            # that of the other prims of the frame.
            codes = [round(time_s * rate, 9) for time_s in self.times_s]
        for index, source in enumerate(self.frames):
            frame = self._read(source)
            code = None if codes is None else codes[index]
            geometry = (
                self._place_grid(stage, path, frame, code)
                if frame.is_grid
                else self._place_tetrahedra(stage, path, frame, code)
            )
            for name, values in self._values(frame).items():
                vectors = values.ndim == 2 and values.shape[1] == 3
                data = np.asarray(lps_normals_to_usd(values)) if vectors else values
                create_primvar(
                    geometry,
                    GenericArray(name, data, 3 if vectors else 1, DataType.FLOAT),
                    code,
                )
            # Frame by frame, so that only one is in memory.
            stage.Save()
        prim = stage.GetPrimAtPath(path)
        if self._rest_mm is not None:
            mesh, rest = UsdGeom.TetMesh(prim), lps_points_to_usd(self._rest_mm)
            mesh.GetPointsAttr().Set(rest)
            mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(rest))
        describe_fields(prim, *(self.QUANTITIES[name].field for name in self._sources))
        write_attributes(
            prim,
            "PhysioFlowDisplayAPI",
            {
                "mode": self.mode or self._modes()[-1],
                "seeding": "whole lumen",
            },
        )
        if codes is not None:
            self._extend_time_range(stage, codes)
        stage.Save()
        for quantity, (array, _) in self._sources.items():
            if self._is_bare(array, quantity) and quantity not in self._chosen:
                unit = self.QUANTITIES[quantity].assumed.strip("_")
                self.log_warning("The unit of %s is taken as %s", array, unit)
        if self._left:
            # An array that could have been the field may be the one that is wanted.
            fitting = {"velocity", "displacement"} & self._recognized(self._left).keys()
            log = self.log_warning if fitting else self.log_info
            log("Not written with the field: %s", ", ".join(self._left))
        self.log_info("Wrote %d frame(s) of %s", len(self.frames), self.name)
        return prim

    def _place_grid(
        self, stage: Usd.Stage, path: str, frame: _Frame, code: Optional[float]
    ) -> UsdGeom.Xform:
        """Write where the points of a grid are, at the first frame or as it moves."""
        exists = bool(stage.GetPrimAtPath(path))
        xform = UsdGeom.Xform.Define(stage, path)
        # USD multiplies row vectors, so its matrix is the transpose.
        matrix = Gf.Matrix4d(frame.place.T.tolist())
        if not exists:
            size = Gf.Vec3i(*(int(count) for count in frame.cells))
            write_attributes(xform.GetPrim(), "PhysioGridAPI", {"dimensions": size})
            xform.AddTransformOp().Set(matrix)
        if self._moves:
            xform.GetOrderedXformOps()[0].Set(matrix, code)
        return xform

    def _place_tetrahedra(
        self, stage: Usd.Stage, path: str, frame: _Frame, code: Optional[float]
    ) -> UsdGeom.TetMesh:
        """Write tetrahedra at the first frame, and what changes of them later."""
        mesh = UsdGeom.TetMesh(stage.GetPrimAtPath(path))
        if not mesh:
            none = np.empty(0, dtype=np.int32)
            UsdMeshConverter(
                stage, ConversionSettings(), MaterialManager(stage)
            ).create_mesh(
                MeshData(frame.place, none, none, tet_vertex_indices=frame.cells),
                path,
                bind_material=False,
            )
            mesh = UsdGeom.TetMesh(stage.GetPrimAtPath(path))
            mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        if self._moves:
            points = lps_points_to_usd(frame.place)
            mesh.GetPointsAttr().Set(points, code)
            mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points), code)
        if self._recut:
            mesh.GetTetVertexIndicesAttr().Set(
                Vt.Vec4iArray.FromNumpy(frame.cells), code
            )
            mesh.GetSurfaceFaceVertexIndicesAttr().Set(
                UsdGeom.TetMesh.ComputeSurfaceFaces(mesh, code), code
            )
        return mesh
