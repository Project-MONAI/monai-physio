"""Tests of the frame clock and fields of VisualizeBase."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from numpy.typing import NDArray

from monai_physio.view import Camera, VisualizeBase
from monai_physio.view.visualize_base import ray_triangles


class _Constant(VisualizeBase):
    """A visualizer with two fields and no drawing; times are 5 frames."""

    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {
        "a": ("A", "turbo"),
        "b": ("B", "plasma"),
    }


def _make(loop: bool = True) -> _Constant:
    """Five frames spaced 0.5 s from t = 1 s."""
    return _Constant(1.0 + 0.5 * np.arange(5, dtype=np.float64), loop=loop)


@pytest.mark.parametrize(
    "times",
    [np.array([], dtype=np.float64), np.array([0.0, 0.0]), np.array([[0.0, 1.0]])],
)
def test_times_must_be_non_empty_increasing_1d(times: NDArray[np.float64]) -> None:
    """Empty, repeated or 2D times are rejected."""
    with pytest.raises(ValueError, match="strictly increasing"):
        _Constant(times)


def test_set_time_clips_to_the_saved_range() -> None:
    """Out-of-range indices stay on the first or last frame."""
    viewer = _make()
    viewer.set_time(99)
    assert viewer.index == 4
    viewer.set_time(-3)
    assert viewer.index == 0


def test_set_field_rejects_unknown_names() -> None:
    """The first field is the default; unknown names raise."""
    viewer = _make()
    assert viewer.field == "a"
    viewer.set_field("b")
    assert viewer.field == "b"
    with pytest.raises(ValueError, match="Unknown field"):
        viewer.set_field("c")


def test_advance_is_idle_until_playing() -> None:
    """A paused visualizer keeps its frame."""
    viewer = _make()
    viewer.advance(1.6)
    assert viewer.index == 0


def test_advance_loops_over_the_time_axis() -> None:
    """Each frame is shown from its own time and playback wraps around."""
    viewer = _make()
    viewer.playing = True
    viewer.advance(1.0)
    assert viewer.index == 0
    viewer.advance(1.6)
    assert viewer.index == 1
    viewer.advance(3.1)
    assert viewer.index == 4
    viewer.advance(3.6)
    assert viewer.index == 0


def test_advance_without_loop_stops_on_the_last_frame() -> None:
    """With looping off, playback ends on the last frame and pauses."""
    viewer = _make(loop=False)
    viewer.playing = True
    viewer.advance(9.0)
    assert viewer.index == 4
    assert not viewer.playing


def test_single_frame_axis_does_not_divide_by_zero() -> None:
    """One frame has no spacing; playback stays on it."""
    viewer = _Constant(np.array([2.0]))
    viewer.playing = True
    viewer.advance(5.0)
    assert viewer.index == 0


def test_rendering_hooks_are_abstract() -> None:
    """Subclasses must supply field limits and drawing."""
    viewer = _make()
    with pytest.raises(NotImplementedError):
        viewer.field_limits("a", np.arange(2))
    with pytest.raises(NotImplementedError):
        viewer.draw(None)  # type: ignore[arg-type]


def test_framing_camera_looks_at_the_box_center_from_the_anterior_side() -> None:
    """With no turn the camera looks along +y; a turn and tilt keep the center."""
    lower, upper = np.zeros(3), np.array([1.0, 2.0, 4.0])
    front = Camera.framing(lower, upper)
    assert (front.yaw, front.pitch) == pytest.approx((90.0, 0.0))
    assert front.position[0] == pytest.approx(0.5)
    assert front.position[2] == pytest.approx(2.0)
    assert front.position[1] < 1.0 - 0.5 * np.linalg.norm(upper)
    turned = Camera.framing(lower, upper, azimuth=30.0, elevation=25.0)
    assert (turned.yaw, turned.pitch) == pytest.approx((120.0, -25.0))
    yaw, pitch = np.radians(turned.yaw), np.radians(turned.pitch)
    forward = [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
    offset = np.array([0.5, 1.0, 2.0]) - np.asarray(turned.position)
    assert np.linalg.norm(offset) == pytest.approx(
        np.linalg.norm(np.asarray(front.position) - [0.5, 1.0, 2.0])
    )
    np.testing.assert_allclose(offset / np.linalg.norm(offset), forward, atol=1e-9)


def test_a_ray_reports_the_corner_nearest_its_hit() -> None:
    """In a sliver the corner of the largest weight is not the nearest one."""
    corners = np.array([[[0, 0, 0], [0.1, 0, 0], [0, 0.001, 0]]], np.float64)
    found = ray_triangles(
        np.array([0.04, 0.0003, 1.0]), np.array([0.0, 0.0, -1.0]), corners, 0.0, 10.0
    )
    assert found is not None
    assert found[0] == pytest.approx(1.0) and found[1:] == (0, 0)
    # From behind, the triangle counts only when back faces do.
    behind = (np.array([0.04, 0.0003, -1.0]), np.array([0.0, 0.0, 1.0]))
    assert ray_triangles(*behind, corners, 0.0, 10.0) is not None
    assert ray_triangles(*behind, corners, 0.0, 10.0, front_only=True) is None
    front = (np.array([0.04, 0.0003, 1.0]), np.array([0.0, 0.0, -1.0]))
    assert ray_triangles(*front, corners, 0.0, 10.0, front_only=True) is not None
