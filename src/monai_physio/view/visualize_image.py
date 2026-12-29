"""Slices of a 3D or 4D medical image, drawn among surfaces and flows.

:class:`VisualizeImage` shows up to three slices of an image, axial, coronal
and sagittal, at their place in the patient. The slices follow the axes of the
patient, not those of the image: an obliquely acquired image is resampled,
linearly, or from the nearest voxel for a labelmap. An
intensity window, as in a DICOM viewer, maps the values to grays, and the
renderer shows those grays without lighting.

The viewer's world frame is LPS in metres, so a slice position in millimetres is
the LPS coordinate that ITK gives.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional, no_type_check

import numpy as np
import warp as wp
from numpy.typing import NDArray

from .visualize_base import Camera, DrawTarget, VisualizeBase

if TYPE_CHECKING:
    import itk


@wp.kernel
@no_type_check  # Warp's types do not cover indexing the vectors of a kernel.
def _slice_kernel(
    voxels: wp.array3d(dtype=Any),
    pixel_to_index: wp.mat44,
    low: wp.float32,
    width: wp.float32,
    nearest: wp.bool,
    pixels: wp.array3d(dtype=wp.uint8),
) -> None:
    row, column = wp.tid()
    # Index coordinates (i, j, k) of the pixel center.
    index = wp.transform_point(pixel_to_index, wp.vec3(float(column), float(row), 0.0))
    for axis in range(3):
        # A millionth-voxel rounding error must not empty the image's border.
        if index[axis] < -0.501 or index[axis] > float(voxels.shape[2 - axis]) - 0.499:
            pixels[row, column, 0] = wp.uint8(0)
            pixels[row, column, 1] = wp.uint8(0)
            return
    if nearest:
        index = wp.vec3(
            wp.floor(index[0] + 0.5), wp.floor(index[1] + 0.5), wp.floor(index[2] + 0.5)
        )
    i0 = int(wp.floor(index[0]))
    j0 = int(wp.floor(index[1]))
    k0 = int(wp.floor(index[2]))
    value = wp.float32(0.0)
    for corner in range(8):
        di, dj, dk = corner & 1, (corner >> 1) & 1, corner >> 2
        weight = (
            (1.0 - wp.abs(index[0] - float(i0 + di)))
            * (1.0 - wp.abs(index[1] - float(j0 + dj)))
            * (1.0 - wp.abs(index[2] - float(k0 + dk)))
        )
        i = wp.clamp(i0 + di, 0, voxels.shape[2] - 1)
        j = wp.clamp(j0 + dj, 0, voxels.shape[1] - 1)
        k = wp.clamp(k0 + dk, 0, voxels.shape[0] - 1)
        value += weight * float(voxels[k, j, i])
    gray = wp.clamp((value - low) / width, 0.0, 1.0)
    pixels[row, column, 0] = wp.uint8(int(gray * 255.0 + 0.5))
    pixels[row, column, 1] = wp.uint8(255)


# All usual types of voxels at once: Warp compiles the kernel again when it meets another.
for _dtype in (
    *(wp.int8, wp.int16, wp.int32, wp.int64),
    *(wp.uint8, wp.uint16, wp.uint32, wp.uint64),
    wp.float32,
):
    wp.overload(_slice_kernel, {"voxels": wp.array3d(dtype=_dtype)})


@dataclass
class SlicePlane:
    """Whether the slice of one orientation is shown, and where [mm, LPS]."""

    visible: bool
    position_mm: float


class VisualizeImage(VisualizeBase):
    """Show slices of a 3D image, or of a 4D image in step with the clock."""

    #: Orientation -> axes of LPS across the slice, along its rows and along
    #: its columns.
    PLANES: ClassVar[dict[str, tuple[int, int, int]]] = {
        "axial": (2, 0, 1),
        "coronal": (1, 0, 2),
        "sagittal": (0, 1, 2),
    }
    #: Percentiles of the first frame at the ends of the default window.
    _WINDOW_PERCENTILES = (0.5, 99.5)
    #: Most GPU memory [bytes] that the frames kept for replay may take.
    _KEPT_BYTES = 8 * 1024**3

    def __init__(
        self,
        voxels: Sequence[NDArray[Any]],
        index_to_lps_mm: NDArray[np.float64],
        times: Optional[NDArray[np.float64]] = None,
        *,
        name: str = "image",
        path: Optional[Path] = None,
        labelmap: bool = False,
        loop: bool = True,
    ) -> None:
        """Show the coronal slice through the center of the image.

        Args:
            voxels: The voxels of each frame, indexed ``[k, j, i]``. A frame is
                read when it is first shown, so the sequence may load it then.
            index_to_lps_mm: 4x4 matrix from ``(i, j, k, 1)`` to the LPS
                position [mm] of the center of a voxel.
            times: Time of each frame [s]; may be omitted for a 3D image.
            name: Name shown in the scene panel.
            path: File the image comes from, if any; the scene panel lists the
                image under it.
            labelmap: The voxels are labels, so slices show the nearest voxel
                rather than a value between them.
            loop: Wrap around after the last frame while playing.
        """
        if times is None:
            times = np.zeros(1)
        super().__init__(times, loop=loop)
        if len(voxels) != self.frame_count:
            raise ValueError(f"{len(voxels)} frames but {self.frame_count} times")
        self.name = name
        self.path = path
        self.labelmap = labelmap
        self.visible = True
        self._voxels = voxels
        self._to_lps = np.asarray(index_to_lps_mm, dtype=np.float64)
        self._to_index = np.linalg.inv(self._to_lps)
        #: Frames on the GPU, least recently shown first.
        self._kept: OrderedDict[int, Any] = OrderedDict()
        first = np.asarray(voxels[0])
        self.size: tuple[int, int, int] = (
            first.shape[2],
            first.shape[1],
            first.shape[0],
        )
        self._set_grid()
        self.planes = {
            plane: SlicePlane(plane == "coronal", 0.0) for plane in self.PLANES
        }
        for plane, (across, _, _) in self.PLANES.items():
            self.set_position(plane, float(self._centers[across].mean()))
        #: Smallest and largest value of the first frame.
        self.value_range = (float(np.nanmin(first)), float(np.nanmax(first)))
        low, high = np.nanpercentile(first, self._WINDOW_PERCENTILES)
        # An image of one value still needs a window.
        width = float(high - low) or 1.0
        self.default_window = (float(low + high) / 2.0, width)
        self.window_center, self.window_width = self.default_window
        #: Per plane: what its pixels were computed from, the corners, the pixels.
        self._drawn: dict[str, tuple[Any, NDArray[np.float32], Any]] = {}
        lower, upper = self.bounds()
        self.cameras = {"front": Camera.framing(lower, upper)}

    @classmethod
    def from_itk(
        cls,
        images: Sequence[itk.Image],
        times: Optional[NDArray[np.float64]] = None,
        **options: Any,
    ) -> VisualizeImage:
        """Show ITK images that share one grid, one per frame.

        Args:
            images: One scalar 3D image per frame.
            times: Time of each frame [s]; may be omitted for a 3D image.
            options: Further arguments of :class:`VisualizeImage`.
        """
        import itk

        grids = []
        for image in images:
            grid = np.eye(4)
            grid[:3, :3] = itk.array_from_matrix(image.GetDirection()) @ np.diag(
                np.asarray(image.GetSpacing())
            )
            # The first stored voxel, which in an extracted region is not at index 0.
            start = image.GetBufferedRegion().GetIndex()
            grid[:3, 3] = np.asarray(image.TransformIndexToPhysicalPoint(start))
            grids.append(grid)
        voxels = [itk.array_view_from_image(image) for image in images]
        if any(
            not np.allclose(grid, grids[0]) or frame.shape != voxels[0].shape
            for grid, frame in zip(grids, voxels)
        ):
            raise ValueError("The images of the frames have different grids")
        return cls(voxels, grids[0], times, **options)

    def _set_grid(self) -> None:
        """Lay a grid along the axes of the patient over the image.

        Its spacing along each axis is that of the image axis nearest to it, so
        for an image along those axes it is the grid of the voxels.
        """
        ends = np.array([[-0.5, size - 0.5] for size in self.size])
        corners = np.array(np.meshgrid(*ends, indexing="ij")).reshape(3, -1)
        lps = self._to_lps[:3, :3] @ corners + self._to_lps[:3, 3:]
        self._lower, self._upper = lps.min(axis=1), lps.max(axis=1)
        spacing = np.linalg.norm(self._to_lps[:3, :3], axis=0)
        nearest = np.abs(self._to_lps[:3, :3] / spacing).argmax(axis=1)
        self.step_mm: NDArray[np.float64] = spacing[nearest]
        counts = np.ceil((self._upper - self._lower) / self.step_mm - 1e-3).astype(int)
        #: Per axis of LPS, the positions [mm] of the grid.
        self._centers = [
            low + (np.arange(max(count, 1)) + 0.5) * step
            for low, step, count in zip(self._lower, self.step_mm, counts)
        ]

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Corners [m] of the box around the image, in the viewer's world frame."""
        return self._lower * 1e-3, self._upper * 1e-3

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """Return the values at the ends of the intensity window."""
        half = self.window_width / 2.0
        return self.window_center - half, self.window_center + half

    def set_visible(self, visible: bool) -> None:
        """Show or hide the image."""
        self.visible = bool(visible)

    def set_plane_visible(self, plane: str, visible: bool) -> None:
        """Show or hide the ``"axial"``, ``"coronal"`` or ``"sagittal"`` slice."""
        self.planes[plane].visible = bool(visible)

    def position_range(self, plane: str) -> tuple[float, float]:
        """Positions [mm, LPS] of the first and last slice of an orientation."""
        centers = self._centers[self.PLANES[plane][0]]
        return float(centers[0]), float(centers[-1])

    def set_position(self, plane: str, position_mm: float) -> None:
        """Move a slice to the slice position nearest to ``position_mm`` (LPS)."""
        centers = self._centers[self.PLANES[plane][0]]
        nearest = np.abs(centers - position_mm).argmin()
        self.planes[plane].position_mm = float(centers[nearest])

    def set_window(self, center: float, width: float) -> None:
        """Map values to grays: black at ``center - width / 2`` and below, white
        at ``center + width / 2`` and above (DICOM's ``LINEAR_EXACT``)."""
        if width <= 0:
            raise ValueError("width must be positive")
        self.window_center, self.window_width = float(center), float(width)

    def _frame(self) -> Any:
        """Return the shown frame on the GPU, and keep it for replay."""
        frame = self._kept.pop(self.index, None)
        if frame is None:
            values = np.ascontiguousarray(self._voxels[self.index])
            if values.dtype == np.float64:
                values = values.astype(np.float32)
            while self._kept and (len(self._kept) + 1) * values.nbytes > (
                self._KEPT_BYTES
            ):
                self._kept.popitem(last=False)
            frame = wp.array(values, dtype=wp.dtype_from_numpy(values.dtype))
        self._kept[self.index] = frame
        return frame

    def slice_pixels(self, plane: str) -> tuple[NDArray[np.float32], Any]:
        """Return a slice of the shown frame.

        Returns:
            The positions [m] of the outer corners of the slice at the first
            row and first column, first row and last column, last row and first
            column, and last row and last column; and a Warp ``uint8`` array,
            rows x columns x 2, with the gray of each pixel and 255 where the
            image covers it, else 0.
        """
        across, right, down = self.PLANES[plane]
        position = self.planes[plane].position_mm
        key = (self.index, position, self.window_center, self.window_width)
        drawn = self._drawn.get(plane)
        if drawn is not None and drawn[0] == key:
            return drawn[1], drawn[2]
        first = np.empty(3)
        first[across] = position
        first[right], first[down] = self._centers[right][0], self._centers[down][0]
        along_row, along_column = np.zeros(3), np.zeros(3)
        along_row[right], along_column[down] = self.step_mm[right], self.step_mm[down]
        columns, rows = len(self._centers[right]), len(self._centers[down])
        corner = first - (along_row + along_column) / 2.0
        corners = np.array(
            [
                corner + row * rows * along_column + column * columns * along_row
                for row in (0, 1)
                for column in (0, 1)
            ]
        )
        frame = self._frame()
        pixels = wp.empty((rows, columns, 2), dtype=wp.uint8, device=frame.device)
        pixel_to_lps = np.eye(4)
        pixel_to_lps[:3, 0] = along_row
        pixel_to_lps[:3, 1] = along_column
        pixel_to_lps[:3, 3] = first
        wp.launch(
            _slice_kernel,
            dim=(rows, columns),
            inputs=[
                frame,
                wp.mat44(*(self._to_index @ pixel_to_lps).ravel()),
                self.window_center - self.window_width / 2.0,
                self.window_width,
                self.labelmap,
                pixels,
            ],
            device=frame.device,
        )
        corners = (corners * 1e-3).astype(np.float32)
        self._drawn[plane] = (key, corners, pixels)
        return corners, pixels

    def draw(self, target: DrawTarget) -> None:
        """Draw the shown slices."""
        for plane, state in self.planes.items():
            if self.visible and state.visible:
                target.log_image(plane, *self.slice_pixels(plane))
            elif plane in self._drawn:
                target.log_image(plane, *self._drawn[plane][1:], hidden=True)
