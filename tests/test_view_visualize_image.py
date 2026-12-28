"""Tests of the axial, coronal and sagittal slices of 3D and 4D images."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import itk
import numpy as np
import pytest
from numpy.typing import NDArray

from monai_physio.view import Camera, VisualizeImage

pytestmark = pytest.mark.requires_gpu

#: Position of LPS x, y and z in the ``[k, j, i]`` index of an unrotated image.
_AXES = {"axial": 0, "coronal": 1, "sagittal": 2}


class _Recorder:
    """Keeps the images a layer draws."""

    def __init__(self) -> None:
        self.images: dict[str, tuple[Any, NDArray[np.uint8], bool]] = {}

    def log_image(
        self, name: str, corners: Any, pixels: Any, hidden: bool = False
    ) -> None:
        self.images[name] = (corners, pixels.numpy(), hidden)


def _grid(
    spacing: tuple[float, float, float], origin: tuple[float, float, float]
) -> NDArray[np.float64]:
    grid = np.diag([*spacing, 1.0])
    grid[:3, 3] = origin
    return grid


def _voxels(shape: tuple[int, int, int] = (4, 5, 6)) -> NDArray[np.int16]:
    """Values 0 to 255, so that a window of that range leaves them unchanged."""
    return np.random.default_rng(0).integers(0, 256, shape).astype(np.int16)


def _identity_window(image: VisualizeImage) -> VisualizeImage:
    image.set_window(127.5, 255.0)
    return image


@pytest.mark.parametrize("plane", VisualizeImage.PLANES)
def test_a_slice_through_voxel_centers_has_their_values(plane: str) -> None:
    """Every slice of an unrotated image, at its place in the patient."""
    voxels, axis = _voxels(), _AXES[plane]
    spacing, origin = (2.0, 3.0, 4.0), (-10.0, 20.0, 5.0)
    image = _identity_window(VisualizeImage([voxels], _grid(spacing, origin)))
    across, right, down = image.PLANES[plane]
    first, last = image.position_range(plane)
    count = voxels.shape[axis]
    assert first == pytest.approx(origin[across])
    assert last == pytest.approx(origin[across] + (count - 1) * spacing[across])
    for index, position in enumerate(np.linspace(first, last, count)):
        image.set_position(plane, position)
        corners, pixels = image.slice_pixels(plane)
        np.testing.assert_array_equal(
            pixels.numpy()[..., 0], np.take(voxels, index, axis)
        )
        assert (pixels.numpy()[..., 1] == 255).all()
        # The corners [m] are half a voxel outside the outer voxel centers.
        rows, columns = pixels.shape[:2]
        expected = np.empty(3)
        expected[across] = position
        expected[right] = origin[right] + (columns - 0.5) * spacing[right]
        expected[down] = origin[down] + (rows - 0.5) * spacing[down]
        np.testing.assert_allclose(corners[3], expected * 1e-3, atol=1e-6)
        expected[right] = origin[right] - 0.5 * spacing[right]
        expected[down] = origin[down] - 0.5 * spacing[down]
        np.testing.assert_allclose(corners[0], expected * 1e-3, atol=1e-6)


def test_an_image_stored_along_other_axes_gives_the_same_slices() -> None:
    """Flipping and permuting the stored axes does not move the anatomy."""
    voxels = _voxels()
    spacing, origin = (2.0, 3.0, 4.0), (-10.0, 20.0, 5.0)
    plain = _identity_window(VisualizeImage([voxels], _grid(spacing, origin)))
    # Stored index (i, j, k) = (z, x, y reversed).
    stored = voxels.transpose(1, 2, 0)[::-1]
    grid = np.zeros((4, 4))
    grid[2, 0], grid[0, 1], grid[1, 2] = spacing[2], spacing[0], -spacing[1]
    grid[:, 3] = [origin[0], origin[1] + 4 * spacing[1], origin[2], 1.0]
    turned = _identity_window(VisualizeImage([stored], grid))
    for plane in plain.PLANES:
        for position in np.linspace(*plain.position_range(plane), 4):
            plain.set_position(plane, position)
            turned.set_position(plane, position)
            corners, pixels = turned.slice_pixels(plane)
            expected_corners, expected = plain.slice_pixels(plane)
            np.testing.assert_allclose(corners, expected_corners, atol=1e-6)
            np.testing.assert_array_equal(pixels.numpy(), expected.numpy())


def test_an_oblique_image_is_resampled_along_the_axes_of_the_patient() -> None:
    """A linear ramp over the patient is the same ramp in an image turned 30
    degrees, and pixels outside the image are not covered."""
    angle = np.deg2rad(30.0)
    grid = np.eye(4)
    grid[:2, :2] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    _, j, i = np.meshgrid(*(np.arange(40.0),) * 3, indexing="ij")
    x = grid[0, 0] * i + grid[0, 1] * j
    image = VisualizeImage([(3.0 * x).astype(np.float32)], grid)
    image.set_window(60.0, 200.0)
    corners, pixels = image.slice_pixels("axial")
    gray, covered = np.moveaxis(pixels.numpy(), 2, 0)
    # The turned square covers this part of the box around it.
    assert (covered > 0).mean() == pytest.approx(
        1.0 / (np.cos(angle) + np.sin(angle)) ** 2, abs=0.02
    )
    columns = gray.shape[1]
    left, right = corners[0][0] * 1e3, corners[1][0] * 1e3
    centers = left + (np.arange(columns) + 0.5) * (right - left) / columns
    expected = np.clip((3.0 * centers + 40.0) / 200.0, 0.0, 1.0) * 255.0
    # Half a voxel beyond the outer voxel centers the border value is repeated.
    inner = covered > 0
    inner[1:-1, 1:-1] &= (
        (covered[:-2, 1:-1] > 0)
        & (covered[2:, 1:-1] > 0)
        & (covered[1:-1, :-2] > 0)
        & (covered[1:-1, 2:] > 0)
    )
    inner[[0, -1]] = inner[:, [0, -1]] = False
    np.testing.assert_allclose(
        gray[inner], np.broadcast_to(expected, gray.shape)[inner], atol=0.6
    )


def test_an_oblique_labelmap_shows_no_value_between_its_labels() -> None:
    """The slice of an image turned 30 degrees has the labels 0 and 200 only."""
    angle = np.deg2rad(30.0)
    grid = np.eye(4)
    grid[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    labels = np.zeros((20, 20, 20), np.uint8)
    labels[:, 5:15, 5:15] = 200
    shown = {}
    for labelmap in (False, True):
        image = VisualizeImage([labels], grid, labelmap=labelmap)
        image.set_window(127.5, 255.0)
        gray, covered = np.moveaxis(image.slice_pixels("axial")[1].numpy(), 2, 0)
        shown[labelmap] = set(gray[covered > 0].tolist())
    assert shown[True] == {0, 200}
    assert len(shown[False]) > 2


def test_the_window_maps_values_to_grays() -> None:
    """Black and white at center -+ width / 2, linear between, clamped outside."""
    values = np.array([-1000, -110, 40, 115, 190, 3000], np.int16)
    image = VisualizeImage([values.reshape(1, 1, 6)], np.eye(4))
    image.set_window(40.0, 300.0)
    np.testing.assert_array_equal(
        image.slice_pixels("axial")[1].numpy()[0, :, 0], [0, 0, 128, 191, 255, 255]
    )
    assert image.value_range == (-1000.0, 3000.0)
    with pytest.raises(ValueError, match="width"):
        image.set_window(40.0, 0.0)


def test_only_shown_slices_are_drawn_and_shown_ones_can_be_hidden() -> None:
    image = VisualizeImage([_voxels()], np.eye(4))
    target: Any = _Recorder()
    image.draw(target)
    assert list(target.images) == ["coronal"]
    image.set_plane_visible("axial", True)
    image.set_plane_visible("coronal", False)
    image.draw(target)
    assert [target.images[plane][2] for plane in ("axial", "coronal")] == [False, True]
    image.set_visible(False)
    image.draw(target)
    assert target.images["axial"][2]


def test_an_image_of_one_value_can_be_shown() -> None:
    image = VisualizeImage([np.zeros((2, 3, 4), np.int16)], np.eye(4))
    assert image.window_width > 0
    assert (image.slice_pixels("axial")[1].numpy()[..., 1] == 255).all()


def test_missing_values_do_not_spoil_the_window() -> None:
    """A NaN voxel leaves the window and the value range of the others."""
    voxels = _voxels().astype(np.float32)
    whole = VisualizeImage([voxels.copy()], np.eye(4))
    voxels[0, 0, 0] = np.nan
    image = VisualizeImage([voxels], np.eye(4))
    assert image.default_window == pytest.approx(whole.default_window, rel=0.05)
    assert np.isfinite(image.value_range).all()


def test_frames_and_grids_that_do_not_match_are_rejected() -> None:
    with pytest.raises(ValueError, match="2 frames but 1 times"):
        VisualizeImage([_voxels()] * 2, np.eye(4))
    images = [itk.image_from_array(_voxels()) for _ in range(2)]
    images[1].SetSpacing([1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="different grids"):
        VisualizeImage.from_itk(images, np.array([0.0, 1.0]))


def test_a_4d_heart_ct_follows_the_clock_and_a_3d_image_does_not_set_it(
    test_images: list[Any],
) -> None:
    """The slice at each time is that of the frame, read from the ITK image."""
    from monai_physio.view.viewer_base import ViewerBase

    times = np.linspace(0.0, 1.0, len(test_images))
    moving = VisualizeImage.from_itk(test_images, times, name="heart CT")
    still = VisualizeImage.from_itk(test_images[:1])
    viewer = ViewerBase([still, moving])
    still_pixels = still.slice_pixels("coronal")[1].numpy()
    for plane in moving.PLANES:
        moving.set_plane_visible(plane, True)
    center, width = 200.0, 800.0
    moving.set_window(center, width)
    for frame, time in enumerate(times):
        viewer.set_time(float(time))
        assert (still.index, moving.index) == (0, frame)
        for plane, (across, right, down) in moving.PLANES.items():
            corners, pixels = moving.slice_pixels(plane)
            gray = pixels.numpy()[..., 0]
            rows, columns = gray.shape
            row, column = rows // 3, columns // 2
            point = np.empty(3)
            point[across] = corners[0][across]
            for axis, corner, part in (
                (right, 1, (column + 0.5) / columns),
                (down, 2, (row + 0.5) / rows),
            ):
                low, high = corners[0][axis], corners[corner][axis]
                point[axis] = low + part * (high - low)
            interpolate = itk.LinearInterpolateImageFunction.New(test_images[frame])
            value = interpolate.Evaluate((point * 1e3).tolist())
            expected = np.clip((value - center) / width + 0.5, 0.0, 1.0) * 255.0
            assert gray[row, column] == pytest.approx(expected, abs=1.0)
    np.testing.assert_array_equal(
        still.slice_pixels("coronal")[1].numpy(), still_pixels
    )


def test_frames_are_read_when_first_shown_and_dropped_when_too_many(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read: list[int] = []

    class _Lazy(list[NDArray[np.int16]]):
        def __getitem__(self, index: Any) -> Any:
            read.append(index)
            return super().__getitem__(index)

    voxels = [_voxels() for _ in range(3)]
    monkeypatch.setattr(VisualizeImage, "_KEPT_BYTES", 2 * voxels[0].nbytes)
    image = VisualizeImage(_Lazy(voxels), np.eye(4), np.arange(3, dtype=np.float64))
    read.clear()
    for index in (0, 1, 0, 2, 0, 1):
        image.set_time(index)
        image.slice_pixels("axial")
    # Frame 1, the least recently shown, made room for frame 2.
    assert read == [0, 1, 2, 1]


@pytest.mark.parametrize(
    ("renderer", "tolerance"),
    [
        ("gl", 1),
        pytest.param(
            "rtx",
            6,
            marks=[
                pytest.mark.slow,
                pytest.mark.skipif(
                    find_spec("ovrtx") is None, reason="needs the view-rtx extra"
                ),
            ],
        ),
    ],
)
def test_the_viewer_shows_the_grays_of_the_window(
    renderer: str, tolerance: int
) -> None:
    """The screen shows each value at its place with its gray, unlit, with the
    patient's left on the right; a moved slice and a hidden one follow."""
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    # Blocks of 3 x 3 voxels of one value, so the center of each is flat.
    blocks = _voxels((6, 2, 8))
    voxels = blocks.repeat(3, axis=0).repeat(3, axis=2)
    size, distance = 100.0, 2.0
    first = (-23 / 6 * size, 0.0, -17 / 6 * size)
    grid = _grid((size / 3, size, size / 3), first)
    image = _identity_window(VisualizeImage([voxels], grid))
    image.cameras = {"front": Camera((0.0, -distance, 0.0), 90.0, 0.0)}
    height, width = 480, 640
    viewer = ViewerNewton(
        [image], renderer=renderer, headless=True, width=width, height=height
    )
    try:
        for j in (0, 1):
            image.set_position("coronal", j * size)
            viewer.run(frames=8)
            pixels = viewer.pixels()[..., :3].astype(int)
            fov = np.deg2rad(viewer.viewer.camera.fov)
            scale = height / 2.0 / np.tan(fov / 2.0) / (distance + j * size * 1e-3)
            for k in range(6):
                for i in range(8):
                    column = int(width / 2 + (i - 3.5) * size * 1e-3 * scale)
                    row = int(height / 2 - (k - 2.5) * size * 1e-3 * scale)
                    np.testing.assert_allclose(
                        pixels[row, column], blocks[k, j, i], atol=tolerance
                    )
        image.set_visible(False)
        viewer.run(frames=8)
        assert np.ptp(viewer.pixels()[height // 2, :, 0].astype(int)) < 30
    finally:
        viewer.close()
