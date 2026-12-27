"""Slices of a medical image stored in a USD file.

:class:`VisualizeImageUSD` shows an image that
:class:`~monai_physio.ConvertImageToUSD` wrote, starting with the slices and the
intensity window of the file. A phase is read when it is first shown.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Optional, overload

import numpy as np
from numpy.typing import NDArray
from pxr import Usd, UsdGeom

from ..usd_schema import attribute_name, read_attributes
from .visualize_image import VisualizeImage


class _Phases(Sequence[NDArray[Any]]):
    """The voxels of each phase, read from the file when asked for."""

    def __init__(
        self, attribute: Usd.Attribute, times: Sequence[Usd.TimeCode], dtype: str
    ) -> None:
        self.attribute, self.times, self.dtype = attribute, times, dtype
        size = read_attributes(attribute.GetPrim(), "PhysioImageAPI")["dimensions"]
        self.shape = (size[2], size[1], size[0])

    def __len__(self) -> int:
        return len(self.times)

    @overload
    def __getitem__(self, index: int) -> NDArray[Any]: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[NDArray[Any]]: ...
    def __getitem__(self, index: int | slice) -> NDArray[Any] | Sequence[NDArray[Any]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        voxels = np.asarray(self.attribute.Get(self.times[index]))
        return voxels.reshape(self.shape).astype(self.dtype)

    def __iter__(self) -> Iterator[NDArray[Any]]:
        return (self[index] for index in range(len(self)))


class VisualizeImageUSD(VisualizeImage):
    """Show slices of a 3D or 4D image of a USD file."""

    @staticmethod
    def _voxels_attribute(prim: Usd.Prim) -> Optional[Usd.Attribute]:
        """The attribute that holds the voxels of a prim, if it is an image."""
        for name in ("voxels", "voxels_float", "voxels_double"):
            attribute = prim.GetAttribute(attribute_name("PhysioImageAPI", name))
            if attribute and attribute.HasAuthoredValue():
                return attribute
        return None

    @classmethod
    def image_prims(cls, path: Path) -> list[str]:
        """Paths of the images of a USD file."""
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError(f"Cannot open USD stage: {path}")
        return [
            str(prim.GetPath())
            for prim in stage.Traverse()
            if cls._voxels_attribute(prim) is not None
        ]

    def __init__(self, path: Path, prim_path: str, *, loop: bool = True) -> None:
        """Open an image and apply the first view of the file.

        Args:
            path: A ``.usd``, ``.usda`` or ``.usdc`` file.
            prim_path: The image to show, one of :meth:`image_prims`.
            loop: Wrap around after the last phase while playing.
        """
        stage = Usd.Stage.Open(str(path))
        prim = stage.GetPrimAtPath(prim_path) if stage else None
        attribute = self._voxels_attribute(prim) if prim else None
        if attribute is None:
            raise ValueError(f"No image {prim_path} in {path}")
        samples = attribute.GetTimeSamples()
        times = [Usd.TimeCode(code) for code in samples] or [Usd.TimeCode.Default()]
        rate = stage.GetTimeCodesPerSecond() or 24.0
        details = read_attributes(prim, "PhysioImageAPI")
        dtype = details.get(
            "voxel_type", str(np.asarray(attribute.Get(times[0])).dtype)
        )
        # Row vectors in stage units -> column vectors in LPS millimetres.
        matrix = np.array(UsdGeom.XformCache(times[0]).GetLocalToWorldTransform(prim)).T
        if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
            matrix = (
                np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
                @ matrix
            )
        matrix[:3] *= 1e3 * (UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
        super().__init__(
            _Phases(attribute, times, dtype),
            matrix,
            np.array([code.GetValue() for code in times]) / rate if samples else None,
            name=prim_path,
            path=Path(path),
            labelmap=details.get("role") == "labelmap",
            loop=loop,
        )
        self.stage = stage
        # Phases that are given as positions in a cycle repeat with it.
        self.cyclic = len(times) > 1 and "phase_percent" in details
        #: Acquisition details of the image, by the names of ``PhysioDicomAPI``.
        self.details = read_attributes(prim, "PhysioDicomAPI")
        self.unit = str(details.get("unit", ""))
        self._show_first_view(read_attributes(prim, "PhysioImageDisplayAPI"))

    def _show_first_view(self, view: dict[str, Any]) -> None:
        """Apply the slices and the window of the file."""
        for plane in self.PLANES:
            if "planes" in view:
                self.set_plane_visible(plane, plane in view["planes"])
            if f"{plane}_mm" in view:
                self.set_position(plane, view[f"{plane}_mm"])
        if view.get("window_width", 0.0) > 0 and "window_center" in view:
            self.set_window(view["window_center"], view["window_width"])
            self.default_window = (self.window_center, self.window_width)

    def adopt(self, other: VisualizeImage) -> None:
        """Draw as another image was drawn, and under its drawing name, for a
        file that replaces it."""
        self.drawing_name = other.drawing_name
        self.visible = other.visible
        for plane, state in other.planes.items():
            self.set_plane_visible(plane, state.visible)
            self.set_position(plane, state.position_mm)
        self.set_window(other.window_center, other.window_width)
