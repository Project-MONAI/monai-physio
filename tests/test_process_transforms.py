"""
Test for transform tools functionality.

This test depends on test_register_images_ANTS and uses registration
transforms to test transform manipulation and application.
"""

from pathlib import Path
from typing import Any

import itk
import numpy as np
import pytest
import pyvista as pv
import vtk
from scipy.ndimage import binary_dilation

from monai_physio.process_images import ProcessImages
from monai_physio.process_transforms import ProcessTransforms


def _sphere_shell_samples(
    radius_mm: float = 12.0, size: int = 40
) -> tuple[Any, Any, Any, Any]:
    """A one-voxel sphere shell of displacement samples on a 1 mm grid.

    Returns a purely radial (expanding) field, a purely tangential (rotating) field, the per-voxel sample weights, and a
    binary mask of the sphere's interior. The two fields are the extremes the
    normal/tangential split has to separate: the radial one survives it whole,
    the tangential one is entirely what it must stop at the boundary.
    """
    center = 0.5 * (size - 1)
    grid = np.arange(size, dtype=np.float64) - center
    # (z, y, x) index space; the vector components stay in (x, y, z) order.
    dz, dy, dx = np.meshgrid(grid, grid, grid, indexing="ij")
    offset = np.stack([dx, dy, dz], axis=3)
    distance = np.linalg.norm(offset, axis=3)

    shell = np.abs(distance - radius_mm) <= 0.5
    normals = np.zeros_like(offset)
    normals[shell] = offset[shell] / distance[shell][:, None]

    radial = normals * 3.0
    # A rotation about +z: perpendicular to the normal everywhere on a sphere.
    tangential = np.zeros_like(offset)
    tangential[shell] = (
        np.stack([-dy, dx, np.zeros_like(dx)], axis=3)[shell] * 3.0 / radius_mm
    )

    weights = shell.astype(np.float32)
    interior = (distance <= radius_mm).astype(np.float32)
    return radial, tangential, weights, interior


def _as_field(array: Any) -> Any:
    """Wrap a ``(z, y, x, 3)`` array as the vector image type ITK rasterizes to."""
    return itk.image_from_array(
        np.ascontiguousarray(array.astype(np.float32)), is_vector=True
    )


def test_restrict_deformation_field_to_normal_falloff_outside_mask_stops_sliding() -> (
    None
):
    """Outside the mask only motion along the surface normal is propagated.

    The organ pushes outward (6 mm) while sliding (1 mm rotation). Beyond the
    2 mm slip layer the sliding is dropped over, the surroundings must still be
    pushed but no longer dragged around, while the inside keeps the whole
    motion.
    """
    radius_mm, sigma_mm = 12.0, 4.0
    radial, tangential, weights, interior = _sphere_shell_samples(radius_mm)
    samples = 2.0 * radial + tangential / 3.0
    tools = ProcessTransforms()
    weight_image = itk.image_from_array(weights)
    free = itk.array_from_image(
        tools.smooth_deformation_field_transform(
            _as_field(samples), sigma_mm, weight_image
        ).GetDisplacementField()
    )
    held, _ = _restrict_radial(samples, weights, interior, sigma_mm)

    grid = np.arange(40.0) - 19.5
    dz, dy, dx = np.meshgrid(grid, grid, grid, indexing="ij")
    distance = np.sqrt(dx**2 + dy**2 + dz**2)
    radial_unit = np.stack([dx, dy, dz], axis=3) / np.maximum(distance, 1e-9)[..., None]
    # The direction of the rotation about +z, i.e. of the drag along the surface.
    axis_distance = np.hypot(dx, dy)
    rotation_unit = (
        np.stack([-dy, dx, np.zeros_like(dx)], axis=3)
        / np.maximum(axis_distance, 1e-9)[..., None]
    )

    inside = distance < radius_mm - 2.0
    beyond_band = (
        (distance > radius_mm + 3.0)
        & (distance < radius_mm + 4.5)
        & (axis_distance > 3.0)
    )
    np.testing.assert_allclose(held[inside], free[inside], atol=1e-5)
    # The unrestricted spread really does drag the surroundings around; once
    # restricted, no drag is left on average. Single voxels keep a fraction of
    # a millimeter: each takes the normal of its nearest boundary voxel, which
    # is quantized to the grid.
    assert (free * rotation_unit).sum(axis=3)[beyond_band].mean() > 0.5
    assert abs((held * rotation_unit).sum(axis=3)[beyond_band].mean()) < 0.02
    pushed = (held * radial_unit).sum(axis=3)[beyond_band]
    assert pushed.min() > 0.5


@pytest.mark.parametrize("direction_sign", [1.0, -1.0])
def test_restrict_deformation_field_drops_sliding_within_band(
    direction_sign: float,
) -> None:
    """Sliding fades out within the fixed band, split along the mask's normal.

    The synthetic volume is 64 x 8 x 8 voxels at 0.5 x 0.5 x 2 mm, the mask
    the half with x index below 32. The field pushes 2 mm across that face and
    slides 3 mm along it. At the mask
    the slide must continue the interior's, a few millimeters past the default
    2 mm band it must be gone however large it was, and the push must survive
    throughout -- also when the image direction flips its x axis.
    """
    shape = (8, 8, 64)
    field_arr = np.zeros(shape + (3,), dtype=np.float32)
    field_arr[..., 0] = 2.0 * direction_sign
    field_arr[..., 1] = 3.0
    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[..., :32] = 1

    def _image(array: Any, is_vector: bool = False) -> Any:
        image = itk.image_from_array(array, is_vector=is_vector)
        image.SetSpacing((0.5, 0.5, 2.0))
        image.SetDirection(itk.matrix_from_array(np.diag([direction_sign, 1.0, 1.0])))
        return image

    restricted = itk.array_from_image(
        ProcessTransforms()
        .restrict_deformation_field_to_normal_falloff_outside_mask(
            _image(field_arr, True),
            _image(mask_arr),
        )
        .GetDisplacementField()
    )
    np.testing.assert_allclose(restricted[..., :32, :], field_arr[..., :32, :])
    assert restricted[..., 32, 1].min() > 1.8
    assert np.abs(restricted[..., 42:, 1]).max() < 1e-3
    assert np.abs(restricted[..., 32:, 2]).max() < 1e-6
    assert (direction_sign * restricted[..., 32:35, 0]).min() > 1.9
    # Gone 4 mm (2 x 2 mm) past the slip layer, plus the outside smoothing.
    assert np.abs(restricted[..., 48:, 0]).max() < 1e-3


@pytest.mark.parametrize(
    ("spacing", "axis"),
    [((2.0, 2.0, 2.0), 0), ((2.7, 2.7, 6.7), 0), ((2.7, 2.7, 6.7), 2)],
)
def test_restrict_deformation_field_slides_over_two_voxels_on_a_coarse_grid(
    spacing: tuple[float, float, float], axis: int
) -> None:
    """On a grid coarser than the slip layer, sliding still fades over two voxels.

    The synthetic volume is 24 voxels per side, the mask the half below index
    12 along ``axis`` (x or z), sliding 3 mm along y. Two voxels along the
    normal are 4 to 13.4 mm here, wider than the 2 mm slip layer, so the first
    voxel outside keeps part of the slide instead of none of it.
    """
    shape = (24, 24, 24)
    field_arr = np.zeros(shape + (3,), dtype=np.float32)
    field_arr[..., 1] = 3.0
    mask_arr = np.zeros(shape, dtype=np.uint8)
    array_axis = 2 - axis
    index = [slice(None)] * 3
    index[array_axis] = slice(0, 12)
    mask_arr[tuple(index)] = 1

    def _image(array: Any, is_vector: bool = False) -> Any:
        image = itk.image_from_array(array, is_vector=is_vector)
        image.SetSpacing(spacing)
        return image

    restricted = itk.array_from_image(
        ProcessTransforms()
        .restrict_deformation_field_to_normal_falloff_outside_mask(
            _image(field_arr, True),
            _image(mask_arr),
        )
        .GetDisplacementField()
    )
    slide = np.moveaxis(restricted[..., 1], array_axis, 0)[:, 8:16, 8:16]
    first_outside = slide[12]
    assert first_outside.min() > 0.3
    assert first_outside.max() < 2.7
    assert np.abs(slide[16:]).max() < 1e-3


def test_restrict_deformation_field_rejects_non_positive_distances() -> None:
    """Both fade distances must be positive."""
    field = _as_field(np.zeros((4, 4, 4, 3)))
    mask = itk.image_from_array(np.ones((4, 4, 4), dtype=np.uint8))
    for slip_layer_mm, normal_fade_ratio in ((0.0, 1.0), (2.0, 0.0)):
        with pytest.raises(ValueError, match="must be finite and > 0"):
            ProcessTransforms().restrict_deformation_field_to_normal_falloff_outside_mask(
                field,
                mask,
                slip_layer_mm=slip_layer_mm,
                normal_fade_ratio=normal_fade_ratio,
            )


def test_restrict_deformation_field_to_normal_falloff_outside_mask_decays_to_zero() -> (
    None
):
    """The normal-only displacement outside the mask fades to zero with distance.

    The push fades over 2 times its size past the 2 mm slip layer, so it reaches
    no further than that.
    """
    radius_mm, sigma_mm = 12.0, 4.0
    radial, _, weights, interior = _sphere_shell_samples(radius_mm)
    weight_image = itk.image_from_array(weights)
    tools = ProcessTransforms()

    smoothed = tools.smooth_deformation_field_transform(
        _as_field(radial), sigma_mm, weight_image
    )
    restricted = tools.restrict_deformation_field_to_normal_falloff_outside_mask(
        smoothed.GetDisplacementField(),
        itk.image_from_array(interior),
    )
    restricted_arr = itk.array_from_image(restricted.GetDisplacementField())
    smoothed_arr = itk.array_from_image(smoothed.GetDisplacementField())

    distance = np.linalg.norm(
        np.stack(np.meshgrid(*(3 * [np.arange(40.0) - 19.5]), indexing="ij"), axis=3),
        axis=3,
    )
    near = (distance > radius_mm + 1.0) & (distance < radius_mm + 2.0)
    boundary = np.abs(distance - radius_mm) <= 0.5
    reach_mm = 2.0 + 2.0 * np.linalg.norm(smoothed_arr[boundary], axis=1).max()
    # Plus the one-voxel smoothing of the outside field.
    far = distance > radius_mm + reach_mm + 4.0

    assert np.abs(restricted_arr[near]).max() > 0.5
    assert np.abs(restricted_arr[far]).max() < 1e-3


def _restrict_radial(
    radial: Any,
    weights: Any,
    interior: Any,
    sigma_mm: float,
    zero_displacement_distance_map: Any = None,
) -> tuple[Any, Any]:
    """Spread and restrict a radial field; return (restricted, unrestricted)."""
    tools = ProcessTransforms()
    weight_image = itk.image_from_array(weights)
    smoothed = tools.smooth_deformation_field_transform(
        _as_field(radial), sigma_mm, weight_image
    ).GetDisplacementField()
    restricted = tools.restrict_deformation_field_to_normal_falloff_outside_mask(
        smoothed,
        itk.image_from_array(interior),
        zero_displacement_distance_map=zero_displacement_distance_map,
    )
    return (
        itk.array_from_image(restricted.GetDisplacementField()),
        itk.array_from_image(smoothed),
    )


def _outward_field_jacobian(restricted: Any, size: int, radius_mm: float) -> Any:
    """Jacobian determinant of a 1 mm field outside a centered sphere."""
    # du_i/dx_j, with the array axes (z, y, x) reversed relative to (x, y, z).
    gradient = np.stack(
        [
            np.stack(np.gradient(restricted[..., i]), axis=-1)[..., ::-1]
            for i in range(3)
        ],
        axis=-2,
    )
    jacobian = np.linalg.det(np.eye(3) + gradient)
    grid = np.arange(float(size)) - 0.5 * (size - 1)
    distance = np.linalg.norm(
        np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=3), axis=3
    )
    outside = (distance > radius_mm + 1.0) & (distance < 0.5 * size - 2.0)
    assert np.abs(restricted[outside]).max() > 1.0
    return jacobian[outside]


def test_restrict_deformation_field_falloff_never_folds_a_shrinking_organ() -> None:
    """The tissue around a shrinking organ follows it without the warp folding.

    The warp samples the image at x + u(x), so a field pointing outward makes
    the organ shrink in the warped image and compresses the tissue the fade
    spans: the direction that can fold. Faded over 2 times its size, a flat
    push keeps a Jacobian determinant of about 1 - 1.5 / 2 = 0.25. The
    synthetic volume is 64 voxels per side.
    """
    radius_mm, sigma_mm, size = 8.0, 4.0, 64
    radial, _, weights, interior = _sphere_shell_samples(radius_mm, size)
    # 5 mm outward at the surface, over half the radius: a hard test for the fade.
    restricted, _ = _restrict_radial(radial * (5.0 / 3.0), weights, interior, sigma_mm)
    assert _outward_field_jacobian(restricted, size, radius_mm).min() > 0.2


def test_restrict_deformation_field_does_not_fold_at_boundary_on_anisotropic_grid() -> (
    None
):
    """A planar mask edge on a coarse-in-z grid keeps a positive Jacobian there.

    The synthetic volume is 64 x 8 x 8 voxels at 0.5 x 0.5 x 5 mm. A constant
    2 mm outward normal displacement is smoothed outside the mask only; blurring
    the fine x axis over the coarse z spacing would pull the first outside
    samples back across the restored interior and fold the field there. The
    whole fade, from the mask edge to where the push is gone, is checked.
    """
    shape = (8, 8, 64)
    spacing = (0.5, 0.5, 5.0)
    field_arr = np.zeros(shape + (3,), dtype=np.float32)
    field_arr[..., 0] = 2.0
    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[..., :32] = 1

    def _image(array: Any, is_vector: bool = False) -> Any:
        image = itk.image_from_array(array, is_vector=is_vector)
        image.SetSpacing(spacing)
        return image

    tools = ProcessTransforms()
    restricted = tools.restrict_deformation_field_to_normal_falloff_outside_mask(
        _image(field_arr, True),
        _image(mask_arr),
    ).GetDisplacementField()
    jacobian = itk.array_from_image(
        tools.compute_jacobian_determinant_from_field(restricted)
    )
    assert jacobian[2:-2, 2:-2, 28:48].min() > 0.2
    # The interior keeps its motion and the outside is still pushed.
    array = itk.array_from_image(restricted)
    assert np.allclose(array[..., :32, 0], 2.0)
    assert array[..., 32, 0].min() > 1.0


def test_restrict_deformation_field_does_not_fold_between_slabs_on_coarse_axis() -> (
    None
):
    """Two opposing slab faces across a gap on a coarse axis keep a positive Jacobian.

    The synthetic volume is 24 x 8 x 8 voxels at 0.5 x 0.5 x 5 mm. The slabs
    move toward each other by 6 mm along the coarse z axis, so the two exterior
    slices between them take opposite displacements from their nearest slab;
    only averaging over about a voxel along z removes that step.
    """
    shape = (24, 8, 8)
    spacing = (0.5, 0.5, 5.0)
    field_arr = np.zeros(shape + (3,), dtype=np.float32)
    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[:7] = 1
    mask_arr[9:] = 1
    field_arr[:7, ..., 2] = 6.0
    field_arr[9:, ..., 2] = -6.0

    def _image(array: Any, is_vector: bool = False) -> Any:
        image = itk.image_from_array(array, is_vector=is_vector)
        image.SetSpacing(spacing)
        return image

    tools = ProcessTransforms()
    restricted = tools.restrict_deformation_field_to_normal_falloff_outside_mask(
        _image(field_arr, True),
        _image(mask_arr),
    ).GetDisplacementField()
    jacobian = itk.array_from_image(
        tools.compute_jacobian_determinant_from_field(restricted)
    )
    assert jacobian[5:11, 2:-2, 2:-2].min() > 0.0


def _box_mask_image(spacing: tuple[float, float, float]) -> tuple[Any, Any]:
    """A 10 x 12 x 14 voxel box inside a 20 x 22 x 24 grid with ``spacing``.

    Returns the box as a (z, y, x) boolean array and as a mask image.
    """
    shape = (20, 22, 24)
    mask = np.zeros(shape, dtype=bool)
    mask[3:13, 4:16, 5:19] = True
    return mask, _mask_image(mask, spacing)


def _mask_image(mask: Any, spacing: tuple[float, float, float]) -> Any:
    """Wrap a (z, y, x) boolean array as a uint8 mask image with ``spacing``."""
    image = itk.image_from_array(np.asarray(mask, dtype=np.uint8))
    image.SetSpacing(spacing)
    return image


def _box_edge_distance(mask: Any, spacing: tuple[float, float, float]) -> Any:
    """The exact distance from each box voxel to the box's nearest face layer."""
    expected = np.zeros(mask.shape)
    z, y, x = np.nonzero(mask)
    lows = [index.min() for index in (z, y, x)]
    highs = [index.max() for index in (z, y, x)]
    per_axis = [
        np.minimum(index - low, high - index) * step
        for index, low, high, step in zip((z, y, x), lows, highs, spacing[::-1])
    ]
    expected[mask] = np.minimum.reduce(per_axis)
    return expected


def test_interior_distance_map_measures_to_the_mask_edge() -> None:
    """Inside a box the map is the distance to its nearest face, zero outside.

    The synthetic grid is 24 x 22 x 20 voxels at 0.7 x 1.0 x 2.5 mm, so a
    spacing mix-up between axes changes the answer.
    """
    spacing = (0.7, 1.0, 2.5)
    mask, image = _box_mask_image(spacing)
    distance_map = ProcessTransforms.interior_distance_map(image)
    distance = itk.array_from_image(distance_map)
    np.testing.assert_allclose(distance, _box_edge_distance(mask, spacing), atol=1e-5)
    assert np.all(distance[~mask] == 0.0)
    assert tuple(distance_map.GetSpacing()) == spacing


def test_interior_distance_map_rejects_masks_without_an_edge() -> None:
    """An empty mask, or one covering the whole grid, has no edge to measure to."""
    mask, _ = _box_mask_image((1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="at least one voxel"):
        ProcessTransforms.interior_distance_map(
            _mask_image(np.zeros_like(mask), (1.0, 1.0, 1.0))
        )
    with pytest.raises(ValueError, match="covers the whole grid"):
        ProcessTransforms.interior_distance_map(
            _mask_image(np.ones_like(mask), (1.0, 1.0, 1.0))
        )


def test_displaced_voxel_mask_applies_the_threshold() -> None:
    """Only voxels moved by more than the threshold are marked."""
    field = np.zeros((2, 2, 3, 3))
    field[0, 0, 0] = (0.0, 0.0, 0.02)
    field[0, 0, 1] = (0.005, 0.0, 0.0)
    field[1, 1, 2] = (3.0, -4.0, 0.0)
    marked = ProcessTransforms.displaced_voxel_mask(_as_field(field), 0.01)
    expected = np.zeros((2, 2, 3), dtype=np.uint8)
    expected[0, 0, 0] = expected[1, 1, 2] = 1
    np.testing.assert_array_equal(itk.array_from_image(marked), expected)


def test_restrict_with_zero_displacement_map_fades_to_its_edge() -> None:
    """With a map, the push stays whole to the slip layer and is gone at the map's edge.

    The synthetic volume is 64 x 8 x 8 voxels at 1 mm. The mask is the half
    with x index below 32 and pushes 2 mm along +x. The shared boundary is
    the edge of x index below 50, so an outside voxel at x index ``i`` is
    ``s = i - 33`` mm past the 2 mm slip layer and ``D = 49 - i`` mm inside the
    boundary; the push there is ``2 * (1 - smoothstep(s / (s + D)))``.
    """
    shape = (8, 8, 64)
    field_arr = np.zeros(shape + (3,), dtype=np.float32)
    field_arr[..., 0] = 2.0
    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[..., :32] = 1
    union = np.zeros(shape, dtype=bool)
    union[..., :50] = True

    tools = ProcessTransforms()
    mask_image = itk.image_from_array(mask_arr)
    distance_map = tools.interior_distance_map(_mask_image(union, (1.0, 1.0, 1.0)))
    np.testing.assert_allclose(
        itk.array_from_image(distance_map)[0, 0, 33:50], 49.0 - np.arange(33, 50)
    )
    pushed = itk.array_from_image(
        tools.restrict_deformation_field_to_normal_falloff_outside_mask(
            _as_field(field_arr),
            mask_image,
            zero_displacement_distance_map=distance_map,
        ).GetDisplacementField()
    )[..., 0].mean(axis=(0, 1))

    np.testing.assert_allclose(pushed[:32], 2.0)
    assert pushed[32:35].min() > 1.9
    # Half way from the slip layer to the boundary, smoothstep(1/2) = 1/2.
    assert abs(pushed[41] - 1.0) < 0.05
    assert np.all(np.diff(pushed[32:52]) <= 1e-6)
    # Zero on the boundary, plus the one-voxel outside smoothing.
    assert np.abs(pushed[52:]).max() < 1e-3


def test_restrict_with_zero_displacement_map_stops_a_wider_slip_layer_at_its_edge() -> (
    None
):
    """Nothing moves past the map's edge, even with a slip layer reaching beyond it.

    The synthetic volume is 64 x 8 x 8 voxels at 1 mm, the mask the half with
    x index below 32 pushing 2 mm along +x, and the map's edge at x index 39.
    A 12 mm slip layer, wider than the one such a map is built with, keeps the
    push whole out to x index 43; the map's edge must still stop it.
    """
    shape = (8, 8, 64)
    field_arr = np.zeros(shape + (3,), dtype=np.float32)
    field_arr[..., 0] = 2.0
    mask_arr = np.zeros(shape, dtype=np.uint8)
    mask_arr[..., :32] = 1
    union = np.zeros(shape, dtype=bool)
    union[..., :40] = True

    tools = ProcessTransforms()
    pushed = itk.array_from_image(
        tools.restrict_deformation_field_to_normal_falloff_outside_mask(
            _as_field(field_arr),
            itk.image_from_array(mask_arr),
            slip_layer_mm=12.0,
            zero_displacement_distance_map=tools.interior_distance_map(
                _mask_image(union, (1.0, 1.0, 1.0))
            ),
        ).GetDisplacementField()
    )[..., 0].mean(axis=(0, 1))

    assert pushed[32:36].min() > 1.9
    # The one-voxel outside smoothing softens the stop over a few voxels.
    assert np.abs(pushed[42:]).max() < 0.05


def test_restrict_with_shared_map_gives_every_stage_one_boundary() -> None:
    """A small and a large stage fade to zero on the same, union boundary.

    With the distance ratio, the stage that pushes 1 mm stops far closer to
    the organ than the one that pushes 3 mm. The union of what both displace
    then gives both the large stage's reach. The synthetic volume is 64
    voxels per side at 1 mm, around a 10 mm sphere.
    """
    radius_mm, sigma_mm, size = 10.0, 4.0, 64
    radial, _, weights, interior = _sphere_shell_samples(radius_mm, size)
    stages = [radial, radial / 3.0]
    tools = ProcessTransforms()

    by_ratio = [
        _restrict_radial(stage, weights, interior, sigma_mm)[0] for stage in stages
    ]
    displaced = [
        itk.array_from_image(tools.displaced_voxel_mask(_as_field(field))) > 0
        for field in by_ratio
    ]
    union = displaced[0] | displaced[1] | (interior > 0.5)
    distance_map = tools.interior_distance_map(_mask_image(union, (1.0, 1.0, 1.0)))
    by_map = [
        _restrict_radial(stage, weights, interior, sigma_mm, distance_map)[0]
        for stage in stages
    ]

    outside_organ = interior < 0.5
    large_reach = displaced[0] & outside_organ
    small_reach = displaced[1] & outside_organ
    assert small_reach.sum() < 0.6 * large_reach.sum()
    # The small stage now reaches where only the large one did, ...
    newly_reached = large_reach & ~small_reach
    small_by_map = np.linalg.norm(by_map[1], axis=3)
    assert np.median(small_by_map[newly_reached]) > 0.02
    # ... and neither reaches past the union's edge, plus the tail of the
    # outside smoothing (4 mm, as for the ratio rule above).
    far = ~binary_dilation(union, iterations=4)
    for field in by_map:
        assert np.abs(field[far]).max() < 1e-3


def test_restrict_with_shared_map_never_folds_a_shrinking_organ() -> None:
    """A shrinking organ's push, faded to a shared boundary, does not fold the warp.

    Same 5 mm outward field on an 8 mm sphere in a 64-voxel volume as the
    ratio-rule test, with the boundary taken from what that stage displaces
    itself.
    """
    radius_mm, sigma_mm, size = 8.0, 4.0, 64
    radial, _, weights, interior = _sphere_shell_samples(radius_mm, size)
    push = radial * (5.0 / 3.0)
    tools = ProcessTransforms()
    by_ratio, _ = _restrict_radial(push, weights, interior, sigma_mm)
    union = (
        itk.array_from_image(tools.displaced_voxel_mask(_as_field(by_ratio))) > 0
    ) | (interior > 0.5)
    restricted, _ = _restrict_radial(
        push,
        weights,
        interior,
        sigma_mm,
        tools.interior_distance_map(_mask_image(union, (1.0, 1.0, 1.0))),
    )
    assert _outward_field_jacobian(restricted, size, radius_mm).min() > 0.2


def test_restrict_rejects_a_distance_map_off_the_field_grid() -> None:
    """The zero-displacement map must lie on the field's grid."""
    field = _as_field(np.zeros((4, 4, 4, 3)))
    mask = itk.image_from_array(np.ones((4, 4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="zero_displacement_distance_map must lie"):
        ProcessTransforms().restrict_deformation_field_to_normal_falloff_outside_mask(
            field,
            mask,
            zero_displacement_distance_map=itk.image_from_array(
                np.zeros((4, 4, 5), dtype=np.float32)
            ),
        )


def test_generate_grid_image_clamps_boundary_lines() -> None:
    """
    Grid image clamps boundary slices for an ITK image with axes (X, Y, Z).

    The synthetic ITK image has axes (X, Y, Z) = (7, 6, 5), created from
    NumPy array shape (Z, Y, X) = (5, 6, 7).
    """
    image_arr = np.zeros((5, 6, 7), dtype=np.float32)
    image_arr[-1, -1, -1] = 5.0
    image = itk.image_from_array(image_arr)

    grid_image = ProcessTransforms().generate_grid_image(
        image, grid_size=2, line_width=3
    )
    grid_arr = itk.array_from_image(grid_image)

    assert grid_arr.shape == image_arr.shape
    assert grid_arr[0, 0, 0] == 5.0


def _small_reference_image() -> itk.Image:
    """Return a small grid to compose against."""
    image = itk.Image[itk.F, 3].New()
    region = itk.ImageRegion[3]()
    region.SetSize([40, 40, 40])
    image.SetRegions(region)
    image.SetSpacing([2.0, 2.0, 2.0])
    image.SetOrigin([-40.0, -40.0, -40.0])
    image.Allocate()
    image.FillBuffer(0)
    return image


def _affine_and_translation() -> tuple[Any, Any]:
    """Return two transforms whose composition is not the identity."""
    affine = itk.AffineTransform[itk.D, 3].New()
    affine.SetMatrix(
        itk.GetMatrixFromArray(
            np.array([[1.02, 0.01, 0.0], [0.0, 0.99, 0.02], [0.01, 0.0, 1.01]])
        )
    )
    offset = itk.Vector[itk.D, 3]()
    for index, value in enumerate((1.5, -2.0, 0.75)):
        offset[index] = value
    affine.SetTranslation(offset)

    translation = itk.TranslationTransform[itk.D, 3].New()
    translation.SetOffset([0.6, -0.4, 0.9])
    return affine, translation


def test_composing_at_unit_weight_chains_the_inputs_instead_of_rasterizing() -> None:
    """Composing with nothing to apply must not build a displacement field.

    A CompositeTransform chains its members lazily, so rasterizing them first
    only reproduces what it would compute anyway -- less accurately, since
    sampling onto a grid and interpolating back adds error that evaluating the
    originals does not.

    It is also what dominated memory. The distance-map caller composes on a grid
    padded to 2.5 * mask_dilation_mm per side; on the lung chest CT that is
    758 x 758 x 664, where one ``Vector<double, 3>`` field is 9.2 GB, and both
    directions together retained 36.6 GB to hold what is really an affine plus a
    175-cubed field.
    """
    transform_tools = ProcessTransforms()
    affine, translation = _affine_and_translation()

    composed = transform_tools.combine_displacement_field_transforms(
        affine, translation, reference_image=_small_reference_image(), mode="compose"
    )

    # The members are the inputs themselves, not fields sampled from them.
    # Every ITK transform surfaces in Python as ``itkTransformD33``, so
    # ``isinstance`` cannot tell them apart and would pass vacuously here;
    # ``GetNameOfClass`` is what actually discriminates.
    assert composed.GetNumberOfTransforms() == 2
    members = [
        composed.GetNthTransform(index).GetNameOfClass()
        for index in range(composed.GetNumberOfTransforms())
    ]
    assert members == ["AffineTransform", "TranslationTransform"], (
        f"Composing at unit weight should chain the inputs unchanged, got {members}"
    )

    expected = itk.CompositeTransform[itk.D, 3].New()
    expected.AddTransform(affine)
    expected.AddTransform(translation)
    for point in (
        [-20.0, -10.0, 5.0],
        [0.0, 0.0, 0.0],
        [15.0, 20.0, -25.0],
        [30.0, -30.0, 30.0],
    ):
        got = np.array(list(composed.TransformPoint(point)))
        want = np.array(list(expected.TransformPoint(point)))
        assert np.allclose(got, want, atol=1e-9), (
            f"Chained composition disagreed with an explicit CompositeTransform "
            f"at {point}: {got} vs {want}"
        )


def test_composing_with_a_weight_or_a_blur_still_rasterizes() -> None:
    """Weighting and blurring need the field, so those keep the sampling path.

    This is the half of the branch the existing callers rely on: scaling or
    smoothing a transform cannot be expressed by chaining it unchanged.
    """
    transform_tools = ProcessTransforms()
    affine, translation = _affine_and_translation()
    reference = _small_reference_image()

    for description, kwargs in (
        ("a non-unit weight", {"tfm2_weight": 0.5}),
        ("a blur", {"tfm2_blur_sigma": 0.5}),
    ):
        composed = transform_tools.combine_displacement_field_transforms(
            affine, translation, reference_image=reference, mode="compose", **kwargs
        )
        assert (
            composed.GetNthTransform(1).GetNameOfClass() == "DisplacementFieldTransform"
        ), f"Composing with {description} must still build a displacement field"


def _geometry_image(
    size: int,
    origin: tuple[float, float, float],
    spacing: float,
    direction: Any,
) -> itk.Image:
    """Return a cubic scalar image of 64 voxels or fewer per side."""
    image = itk.Image[itk.F, 3].New()
    region = itk.ImageRegion[3]()
    region.SetSize([size, size, size])
    image.SetRegions(region)
    image.SetOrigin(list(origin))
    image.SetSpacing([spacing] * 3)
    image.SetDirection(itk.GetMatrixFromArray(np.asarray(direction, dtype=float)))
    image.Allocate()
    image.FillBuffer(0)
    return image


def _linear_displacement(points: Any) -> Any:
    """Displacement that is linear in physical position, exact under interpolation."""
    return points * np.array([0.01, 0.02, 0.03])


@pytest.mark.parametrize(
    ("description", "origin", "spacing", "direction"),
    [
        ("another origin", (2.0, 3.0, 4.0), 1.0, np.eye(3)),
        ("another spacing", (0.0, 0.0, 0.0), 0.5, np.eye(3)),
        (
            "another direction",
            (0.0, 0.0, 0.0),
            1.0,
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ),
    ],
)
def test_displacement_field_transform_is_returned_on_the_reference_grid(
    description: str,
    origin: tuple[float, float, float],
    spacing: float,
    direction: Any,
) -> None:
    """A field with the reference's voxel count but another grid is resampled.

    The field is a 12-voxel cube; the reference has the same shape but another
    grid. Reference points beyond the field's domain get zero displacement.
    """
    size = 12
    field_grid = _geometry_image(size, (0.0, 0.0, 0.0), 1.0, np.eye(3))
    field_points = np.stack(
        np.meshgrid(*[np.arange(size, dtype=float)] * 3, indexing="ij")[::-1], axis=-1
    )
    field = ProcessImages().convert_array_to_image_of_vectors(
        _linear_displacement(field_points),
        ptype=itk.D,
        reference_image=field_grid,
    )
    transform = itk.DisplacementFieldTransform[itk.D, 3].New()
    transform.SetDisplacementField(field)
    reference = _geometry_image(size, origin, spacing, direction)

    output = ProcessTransforms().convert_transform_to_displacement_field(
        transform, reference
    )

    assert np.allclose(output.GetOrigin(), reference.GetOrigin()), description
    assert np.allclose(output.GetSpacing(), reference.GetSpacing()), description
    assert np.allclose(output.GetDirection(), reference.GetDirection()), description
    index = np.stack(
        np.meshgrid(*[np.arange(size, dtype=float)] * 3, indexing="ij")[::-1], axis=-1
    )
    reference_points = np.asarray(origin) + (
        index * spacing @ np.asarray(direction, dtype=float).T
    )
    inside = np.all(
        (reference_points >= -1e-9) & (reference_points <= size - 1 + 1e-9), axis=-1
    )
    np.testing.assert_allclose(
        itk.array_from_image(output),
        np.where(inside[..., None], _linear_displacement(reference_points), 0.0),
        atol=1e-4,
        err_msg=f"Field with {description} was not resampled onto the reference grid",
    )


def test_images_with_another_region_start_are_not_on_the_same_grid() -> None:
    """Equal size, origin, spacing and direction do not make grids equal."""
    first = _geometry_image(12, (0.0, 0.0, 0.0), 1.0, np.eye(3))
    shifted = _geometry_image(12, (0.0, 0.0, 0.0), 1.0, np.eye(3))
    region = shifted.GetLargestPossibleRegion()
    region.SetIndex([3, 0, 0])
    shifted.SetRegions(region)

    assert ProcessTransforms._is_on_grid(first, first)
    assert not ProcessTransforms._is_on_grid(first, shifted)


def test_a_partly_buffered_image_does_not_cover_the_reference_grid() -> None:
    """Only the buffered voxels can be reused, so all of them must be present."""
    reference = _geometry_image(12, (0.0, 0.0, 0.0), 1.0, np.eye(3))
    partial = _geometry_image(12, (0.0, 0.0, 0.0), 1.0, np.eye(3))
    region = itk.ImageRegion[3]()
    region.SetSize([12, 12, 6])
    partial.SetBufferedRegion(region)
    partial.Allocate()

    assert not ProcessTransforms._is_on_grid(partial, reference)


@pytest.mark.slow
class TestProcessTransforms:
    """Test suite for ProcessTransforms functionality."""

    @pytest.fixture(scope="class")
    def test_contour(self, test_images: list[Any]) -> Any:
        """Create a simple test contour mesh."""
        # Create a sphere mesh for testing
        sphere = pv.Sphere(radius=50.0, center=(100, 100, 100))
        return sphere

    def test_transform_tools_initialization(
        self, transform_tools: ProcessTransforms
    ) -> None:
        """Test that ProcessTransforms initializes correctly."""
        assert transform_tools is not None, "ProcessTransforms not initialized"
        print("\nProcessTransforms initialized successfully")

    def test_transform_image_linear(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
        test_directories: dict[str, Path],
    ) -> None:
        """Test transforming image with linear interpolation."""
        output_dir = test_directories["output"]
        tfm_output_dir = output_dir / "transform_tools"
        tfm_output_dir.mkdir(exist_ok=True)

        moving_image = test_images[1]
        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nTransforming image with linear interpolation...")

        transformed_image = transform_tools.transform_image(
            moving_image,
            fixed_to_moving_transform,
            fixed_image,
            interpolation_method="linear",
        )

        # Verify result
        assert transformed_image is not None, "Transformed image is None"
        assert itk.size(transformed_image) == itk.size(fixed_image), "Size mismatch"
        assert itk.spacing(transformed_image) == itk.spacing(fixed_image), (
            "Spacing mismatch"
        )

        print("Image transformed with linear interpolation")
        print(f"  Output size: {itk.size(transformed_image)}")
        print(f"  Output spacing: {itk.spacing(transformed_image)}")

        # Save transformed image
        itk.imwrite(
            transformed_image,
            str(tfm_output_dir / "transformed_linear.mha"),
            compression=True,
        )

    def test_transform_image_nearest(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
        test_directories: dict[str, Path],
    ) -> None:
        """Test transforming image with nearest neighbor interpolation."""
        output_dir = test_directories["output"]
        tfm_output_dir = output_dir / "transform_tools"
        tfm_output_dir.mkdir(exist_ok=True)

        moving_image = test_images[1]
        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nTransforming image with nearest neighbor interpolation...")

        transformed_image = transform_tools.transform_image(
            moving_image,
            fixed_to_moving_transform,
            fixed_image,
            interpolation_method="nearest",
        )

        assert transformed_image is not None, "Transformed image is None"
        assert itk.size(transformed_image) == itk.size(fixed_image), "Size mismatch"

        print("Image transformed with nearest neighbor interpolation")

        # Save transformed image
        itk.imwrite(
            transformed_image,
            str(tfm_output_dir / "transformed_nearest.mha"),
            compression=True,
        )

    def test_transform_image_sinc(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
        test_directories: dict[str, Path],
    ) -> None:
        """Test transforming image with sinc interpolation."""
        output_dir = test_directories["output"]
        tfm_output_dir = output_dir / "transform_tools"
        tfm_output_dir.mkdir(exist_ok=True)

        moving_image = test_images[1]
        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nTransforming image with sinc interpolation...")

        transformed_image = transform_tools.transform_image(
            moving_image,
            fixed_to_moving_transform,
            fixed_image,
            interpolation_method="sinc",
        )

        assert transformed_image is not None, "Transformed image is None"
        assert itk.size(transformed_image) == itk.size(fixed_image), "Size mismatch"

        print("Image transformed with sinc interpolation")

        # Save transformed image
        itk.imwrite(
            transformed_image,
            str(tfm_output_dir / "transformed_sinc.mha"),
            compression=True,
        )

    def test_transform_image_invalid_method(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
    ) -> None:
        """Test that invalid interpolation method raises error."""
        moving_image = test_images[1]
        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nTesting invalid interpolation method...")

        with pytest.raises(ValueError):
            transform_tools.transform_image(
                moving_image,
                fixed_to_moving_transform,
                fixed_image,
                interpolation_method="invalid",
            )

        print("Invalid method correctly raises ValueError")

    def test_transform_pvcontour_without_deformation(
        self,
        transform_tools: ProcessTransforms,
        test_contour: Any,
        test_transforms: dict[str, Any],
    ) -> None:
        """Test transforming PyVista contour without deformation magnitude."""
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nTransforming contour without deformation magnitude...")
        print(f"  Original contour points: {test_contour.n_points}")

        transformed_contour = transform_tools.transform_pvcontour(
            test_contour, fixed_to_moving_transform, with_deformation_magnitude=False
        )

        # Verify result
        assert transformed_contour is not None, "Transformed contour is None"
        assert transformed_contour.n_points == test_contour.n_points, (
            "Point count changed"
        )
        assert "DeformationMagnitude" not in transformed_contour.point_data, (
            "DeformationMagnitude should not be present"
        )

        # Check that points actually changed
        original_points = test_contour.points
        transformed_points = transformed_contour.points

        max_diff = np.max(np.abs(transformed_points - original_points))

        print("Contour transformed without deformation magnitude")
        print(f"  Transformed contour points: {transformed_contour.n_points}")
        print(f"  Max point displacement: {max_diff:.2f} mm")

    def test_transform_pvcontour_with_deformation(
        self,
        transform_tools: ProcessTransforms,
        test_contour: Any,
        test_transforms: dict[str, Any],
        test_directories: dict[str, Path],
    ) -> None:
        """Test transforming PyVista contour with deformation magnitude."""
        output_dir = test_directories["output"]
        tfm_output_dir = output_dir / "transform_tools"
        tfm_output_dir.mkdir(exist_ok=True)

        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nTransforming contour with deformation magnitude...")

        transformed_contour = transform_tools.transform_pvcontour(
            test_contour, fixed_to_moving_transform, with_deformation_magnitude=True
        )

        # Verify result
        assert transformed_contour is not None, "Transformed contour is None"
        assert "DeformationMagnitude" in transformed_contour.point_data, (
            "DeformationMagnitude not present"
        )

        # Check deformation magnitude values
        deformation = transformed_contour["DeformationMagnitude"]
        assert len(deformation) == transformed_contour.n_points, (
            "Deformation array size mismatch"
        )
        assert np.all(deformation >= 0), "Deformation magnitude should be non-negative"

        mean_def = np.mean(deformation)
        max_def = np.max(deformation)

        print("Contour transformed with deformation magnitude")
        print(f"  Mean deformation: {mean_def:.2f} mm")
        print(f"  Max deformation: {max_def:.2f} mm")

        # Save transformed contour
        transformed_contour.save(str(tfm_output_dir / "transformed_contour.vtp"))

    def test_transform_dataset_preserves_unstructured_grid_topology(
        self,
        transform_tools: ProcessTransforms,
    ) -> None:
        """Transform UnstructuredGrid points with image shape (Z, Y, X) = (3, 3, 3)."""
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cells = np.array([4, 0, 1, 2, 3])
        celltypes = np.array([pv.CellType.TETRA])
        mesh = pv.UnstructuredGrid(cells, celltypes, points)
        mesh.cell_data["label"] = np.array([7], dtype=np.uint8)
        mesh.point_data["weights"] = np.arange(mesh.n_points, dtype=np.float64)

        transform = itk.AffineTransform[itk.D, 3].New()
        transform.SetIdentity()
        transform.SetTranslation((1.0, 2.0, 3.0))

        output = transform_tools.transform_dataset(mesh, transform)

        assert isinstance(output, pv.UnstructuredGrid)
        assert output.n_cells == mesh.n_cells
        np.testing.assert_array_equal(output.celltypes, mesh.celltypes)
        np.testing.assert_array_equal(
            output.cell_data["label"], mesh.cell_data["label"]
        )
        np.testing.assert_array_equal(
            output.point_data["weights"], mesh.point_data["weights"]
        )
        np.testing.assert_allclose(output.points, points + np.array([1.0, 2.0, 3.0]))

    def test_convert_transform_to_displacement_field(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
        test_directories: dict[str, Path],
    ) -> None:
        """Test converting transform to deformation field image."""
        output_dir = test_directories["output"]
        tfm_output_dir = output_dir / "transform_tools"
        tfm_output_dir.mkdir(exist_ok=True)

        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nConverting transform to deformation field...")

        deformation_field = transform_tools.convert_transform_to_displacement_field(
            fixed_to_moving_transform, fixed_image
        )

        # Verify deformation field
        assert deformation_field is not None, "Deformation field is None"
        assert itk.size(deformation_field) == itk.size(fixed_image), "Size mismatch"

        # Check that it's a vector image
        field_arr = itk.array_from_image(deformation_field)
        assert field_arr.shape[-1] == 3, "Should have 3 components (x, y, z)"

        print("Transform converted to deformation field")
        print(f"  Field size: {itk.size(deformation_field)}")
        print(f"  Field shape: {field_arr.shape}")

        # Save deformation field using imwrite_vd3 (for double precision vector images)
        image_tools = ProcessImages()
        image_tools.imwrite_vd3(
            deformation_field,
            str(tfm_output_dir / "deformation_field.mha"),
            compression=True,
        )

    def test_convert_vtk_matrix_to_itk_transform(
        self, transform_tools: ProcessTransforms
    ) -> None:
        """Test converting VTK matrix to ITK transform."""
        # Create a VTK matrix
        vtk_matrix = vtk.vtkMatrix4x4()
        vtk_matrix.Identity()

        # Set translation
        vtk_matrix.SetElement(0, 3, 10.0)
        vtk_matrix.SetElement(1, 3, 20.0)
        vtk_matrix.SetElement(2, 3, 30.0)

        print("\nConverting VTK matrix to ITK transform...")

        itk_transform = transform_tools.convert_vtk_matrix_to_itk_transform(vtk_matrix)

        # Verify transform
        assert itk_transform is not None, "ITK transform is None"
        assert isinstance(itk_transform, itk.AffineTransform), (
            "Should be an AffineTransform"
        )

        # Check translation
        offset = itk_transform.GetOffset()
        assert abs(offset[0] - 10.0) < 0.01, "X translation incorrect"
        assert abs(offset[1] - 20.0) < 0.01, "Y translation incorrect"
        assert abs(offset[2] - 30.0) < 0.01, "Z translation incorrect"

        print("VTK matrix converted to ITK transform")
        print(f"  Translation: [{offset[0]:.1f}, {offset[1]:.1f}, {offset[2]:.1f}]")

    def test_compute_jacobian_determinant_from_field(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
        test_directories: dict[str, Path],
    ) -> None:
        """Test computing Jacobian determinant from deformation field."""
        output_dir = test_directories["output"]
        tfm_output_dir = output_dir / "transform_tools"
        tfm_output_dir.mkdir(exist_ok=True)

        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        # First convert transform to field
        print("\nComputing Jacobian determinant from deformation field...")

        deformation_field = transform_tools.convert_transform_to_displacement_field(
            fixed_to_moving_transform, fixed_image
        )

        jacobian_det = transform_tools.compute_jacobian_determinant_from_field(
            deformation_field
        )

        # Verify Jacobian determinant
        assert jacobian_det is not None, "Jacobian determinant is None"
        assert itk.size(jacobian_det) == itk.size(fixed_image), "Size mismatch"

        # Check values
        jac_arr = itk.array_from_image(jacobian_det)
        mean_jac = np.mean(jac_arr)
        min_jac = np.min(jac_arr)
        max_jac = np.max(jac_arr)

        print("Jacobian determinant computed")
        print(f"  Mean: {mean_jac:.3f}")
        print(f"  Min: {min_jac:.3f}")
        print(f"  Max: {max_jac:.3f}")

        # Jacobian determinant should be around 1.0 for volume-preserving transforms
        assert mean_jac > 0, "Mean Jacobian should be positive"

        # Save Jacobian determinant
        itk.imwrite(
            jacobian_det,
            str(tfm_output_dir / "jacobian_determinant.mha"),
            compression=True,
        )

    def test_detect_folding_in_field(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
    ) -> None:
        """Test detecting spatial folding in deformation field."""
        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        # Convert transform to field
        print("\nDetecting folding in deformation field...")

        deformation_field = transform_tools.convert_transform_to_displacement_field(
            fixed_to_moving_transform, fixed_image
        )

        # Compute jacobian determinant from field
        jacobian_det = transform_tools.compute_jacobian_determinant_from_field(
            deformation_field
        )

        has_folding = transform_tools.detect_folding_in_field(jacobian_det)

        # Verify result
        assert isinstance(has_folding, bool), "Result should be boolean"

        print("Folding detection complete")
        print(f"  Has folding: {has_folding}")

    def test_interpolate_transforms(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
    ) -> None:
        """Test temporal interpolation between transforms."""
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        # Create an identity transform as second transform
        identity_tfm = itk.AffineTransform[itk.D, 3].New()
        identity_tfm.SetIdentity()

        fixed_image = test_images[0]

        print("\nInterpolating between transforms...")

        # Interpolate at midpoint (portion=0.5)
        interpolated_tfm = transform_tools.combine_displacement_field_transforms(
            fixed_to_moving_transform,
            identity_tfm,
            fixed_image,
            tfm1_weight=0.5,
            tfm2_weight=0.5,
            mode="add",
        )

        # Verify result
        assert interpolated_tfm is not None, "Interpolated transform is None"
        assert isinstance(interpolated_tfm, itk.DisplacementFieldTransform), (
            "Should be a DisplacementFieldTransform"
        )

        print("Transform interpolation complete")
        print("  Interpolation alpha: 0.5")
        print(f"  Result type: {type(interpolated_tfm).__name__}")

    def test_combine_displacement_field_transforms(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
    ) -> None:
        """Test composing two transforms with various weights."""
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]
        fixed_image = test_images[0]

        # Create an identity transform as second transform
        identity_tfm = itk.AffineTransform[itk.D, 3].New()
        identity_tfm.SetIdentity()

        print("\nComposing transforms...")

        # Test 1: Equal weights (should be similar to interpolation at 0.5)
        print("  Test 1: Equal weights (0.5, 0.5)")
        composed_tfm1 = transform_tools.combine_displacement_field_transforms(
            fixed_to_moving_transform,
            identity_tfm,
            fixed_image,
            tfm1_weight=0.5,
            tfm2_weight=0.5,
            mode="add",
        )

        # Verify result
        assert composed_tfm1 is not None, "Composed transform is None"
        assert isinstance(composed_tfm1, itk.DisplacementFieldTransform), (
            "Should be a DisplacementFieldTransform"
        )

        # Test 2: First transform only (weight 1.0, 0.0)
        print("  Test 2: First transform only (1.0, 0.0)")
        composed_tfm2 = transform_tools.combine_displacement_field_transforms(
            fixed_to_moving_transform,
            identity_tfm,
            fixed_image,
            tfm1_weight=1.0,
            tfm2_weight=0.0,
            mode="add",
        )

        assert composed_tfm2 is not None, "Composed transform is None"

        # Test 3: Second transform only (weight 0.0, 1.0)
        print("  Test 3: Second transform only (0.0, 1.0)")
        composed_tfm3 = transform_tools.combine_displacement_field_transforms(
            fixed_to_moving_transform,
            identity_tfm,
            fixed_image,
            tfm1_weight=0.0,
            tfm2_weight=1.0,
            mode="add",
        )

        assert composed_tfm3 is not None, "Composed transform is None"

        # Test 4: Custom weights
        print("  Test 4: Custom weights (0.75, 0.25)")
        composed_tfm4 = transform_tools.combine_displacement_field_transforms(
            fixed_to_moving_transform,
            identity_tfm,
            fixed_image,
            tfm1_weight=0.75,
            tfm2_weight=0.25,
            mode="add",
        )

        assert composed_tfm4 is not None, "Composed transform is None"

        # Test 5: With blur sigma
        print("  Test 5: With blur sigma (1.0, 1.0)")
        composed_tfm5 = transform_tools.combine_displacement_field_transforms(
            fixed_to_moving_transform,
            identity_tfm,
            fixed_image,
            tfm1_weight=0.5,
            tfm2_weight=0.5,
            tfm1_blur_sigma=1.0,
            tfm2_blur_sigma=1.0,
            mode="add",
        )

        assert composed_tfm5 is not None, "Composed transform with blur is None"

        # Verify that different weights produce different results
        field1 = composed_tfm1.GetDisplacementField()
        field2 = composed_tfm2.GetDisplacementField()
        field3 = composed_tfm3.GetDisplacementField()

        arr1 = itk.array_from_image(field1)
        arr2 = itk.array_from_image(field2)
        arr3 = itk.array_from_image(field3)

        # field2 (1.0, 0.0) should be different from field3 (0.0, 1.0)
        diff_2_3 = np.mean(np.abs(arr2 - arr3))

        # field1 (0.5, 0.5) should be between field2 and field3
        # Check that field1 magnitude is between field2 and field3 magnitudes
        mag1 = np.mean(np.linalg.norm(arr1, axis=-1))
        mag2 = np.mean(np.linalg.norm(arr2, axis=-1))
        mag3 = np.mean(np.linalg.norm(arr3, axis=-1))

        print("Transform composition complete")
        print(f"  Field magnitude (0.5, 0.5): {mag1:.3f} mm")
        print(f"  Field magnitude (1.0, 0.0): {mag2:.3f} mm")
        print(f"  Field magnitude (0.0, 1.0): {mag3:.3f} mm")
        print(f"  Difference between (1.0,0.0) and (0.0,1.0): {diff_2_3:.3f} mm")

        # The difference should be non-zero since fixed_to_moving_transform is not identity
        assert diff_2_3 > 0, "Different weights should produce different results"

    def test_smooth_transform(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
    ) -> None:
        """Test smoothing a transform."""
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]
        fixed_image = test_images[0]

        print("\nSmoothing transform...")

        # Smooth the transform
        smoothed_tfm = transform_tools.smooth_transform(
            fixed_to_moving_transform, sigma=2.0, reference_image=fixed_image
        )

        # Verify result
        assert smoothed_tfm is not None, "Smoothed transform is None"
        assert isinstance(smoothed_tfm, itk.DisplacementFieldTransform), (
            "Should be a DisplacementFieldTransform"
        )

        print("Transform smoothing complete")
        print("  Smoothing sigma: 2.0")

    def test_multiple_transform_applications(
        self,
        transform_tools: ProcessTransforms,
        test_transforms: dict[str, Any],
        test_images: list[Any],
    ) -> None:
        """Test applying multiple transforms in sequence."""
        moving_image = test_images[1]
        fixed_image = test_images[0]
        fixed_to_moving_transform = test_transforms["fixed_to_moving_transform"]

        print("\nApplying transforms multiple times...")

        # Apply transform once
        result1 = transform_tools.transform_image(
            moving_image,
            fixed_to_moving_transform,
            fixed_image,
            interpolation_method="linear",
        )

        # Apply transform again (should work even though it's already transformed)
        result2 = transform_tools.transform_image(
            result1,
            fixed_to_moving_transform,
            fixed_image,
            interpolation_method="linear",
        )

        assert result1 is not None, "First transform result is None"
        assert result2 is not None, "Second transform result is None"

        print("Multiple sequential transforms applied")

    def test_identity_transform(
        self, transform_tools: ProcessTransforms, test_images: list[Any]
    ) -> None:
        """Test that identity transform doesn't change the image."""
        moving_image = test_images[1]
        fixed_image = test_images[0]

        # Create identity transform
        identity_tfm = itk.AffineTransform[itk.D, 3].New()
        identity_tfm.SetIdentity()

        print("\nTesting identity transform...")

        transformed_image = transform_tools.transform_image(
            moving_image, identity_tfm, fixed_image, interpolation_method="linear"
        )

        # Images should be very similar (small differences due to interpolation)
        transformed_arr = itk.array_from_image(transformed_image)

        # Resample moving to fixed grid first for fair comparison
        resampler = itk.ResampleImageFilter.New(
            Input=moving_image, UseReferenceImage=True, ReferenceImage=fixed_image
        )
        resampler.Update()
        resampled_moving = resampler.GetOutput()
        resampled_arr = itk.array_from_image(resampled_moving)

        diff = np.abs(resampled_arr - transformed_arr)
        mean_diff = np.mean(diff)

        print("Identity transform tested")
        print(f"  Mean difference: {mean_diff:.4f}")

        # Should be very small (just interpolation error)
        assert mean_diff < 10.0, "Identity transform changed image too much"


def test_transform_dataset_holds_a_displacement_field_at_its_edge(
    transform_tools: ProcessTransforms,
) -> None:
    """Inside its field a composite warp matches ITK; past it, the edge holds."""
    field = itk.Image[itk.Vector[itk.D, 3], 3].New()
    field.SetRegions([5, 5, 5])
    field.Allocate(True)
    field.SetOrigin((10.0, 20.0, 30.0))
    field.SetSpacing((1.0, 2.0, 1.5))
    flip = np.diag([-1.0, -1.0, 1.0])
    field.SetDirection(itk.matrix_from_array(flip))
    index = np.stack(np.meshgrid(*[np.arange(5.0)] * 3, indexing="ij"), axis=-1)
    # Displacement grows along the field's own i axis, by 0.1 mm per voxel.
    itk.array_view_from_image(field)[..., 0] = 0.1 * index[..., 2]
    field_tfm = itk.DisplacementFieldTransform[itk.D, 3].New()
    field_tfm.SetDisplacementField(field)
    affine = itk.AffineTransform[itk.D, 3].New()
    affine.SetTranslation((1.0, 2.0, 3.0))
    composite = itk.CompositeTransform[itk.D, 3].New()
    composite.AddTransform(affine)
    composite.AddTransform(field_tfm)

    def physical(continuous_index: list[float]) -> np.ndarray:
        point: np.ndarray = np.array((10.0, 20.0, 30.0)) + flip @ (
            np.array(continuous_index) * np.array((1.0, 2.0, 1.5))
        )
        return point

    inside = np.array(
        [physical(c) for c in ([0.5, 1.2, 3.7], [3.9, 0.0, 2.2], [2.0, 3.3, 1.1])]
    )
    # Six voxels past the field's last i index, on the field's -x side.
    outside = np.array([physical([10.0, 2.0, 2.0])])
    mesh = pv.PolyData(np.vstack([inside, outside]))

    warped = np.asarray(transform_tools.transform_dataset(mesh, composite).points)

    expected_inside = [composite.TransformPoint(p.tolist()) for p in inside]
    np.testing.assert_allclose(warped[:3], expected_inside, atol=1e-9)
    edge_displacement = np.array([0.4, 0.0, 0.0])
    np.testing.assert_allclose(
        warped[3], outside[0] + edge_displacement + np.array([1.0, 2.0, 3.0])
    )


def test_transform_dataset_reads_a_displacement_field_from_its_region_start(
    transform_tools: ProcessTransforms,
) -> None:
    """A field whose buffered region starts past index 0 warps as ITK does."""
    field = itk.Image[itk.Vector[itk.D, 3], 3].New()
    region = itk.ImageRegion[3]()
    region.SetIndex([3, 1, 2])
    region.SetSize([5, 5, 5])
    field.SetRegions(region)
    field.Allocate(True)
    field.SetSpacing((1.0, 2.0, 1.5))
    rng = np.random.default_rng(0)
    itk.array_view_from_image(field)[:] = rng.uniform(-1.0, 1.0, (5, 5, 5, 3))
    field_tfm = itk.DisplacementFieldTransform[itk.D, 3].New()
    field_tfm.SetDisplacementField(field)
    # Continuous indices inside the region, mapped through the unit direction.
    inside = np.array([[3.5, 1.2, 5.7], [6.9, 4.0, 2.2], [5.0, 3.3, 3.1]]) * np.array(
        (1.0, 2.0, 1.5)
    )

    warped = np.asarray(
        transform_tools.transform_dataset(pv.PolyData(inside), field_tfm).points
    )

    expected = [field_tfm.TransformPoint(p.tolist()) for p in inside]
    np.testing.assert_allclose(warped, expected, atol=1e-9)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
