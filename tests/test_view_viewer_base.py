"""Tests of the shared clock of ViewerBase."""

from __future__ import annotations

import numpy as np
import pytest

from monai_physio.view import Camera, VisualizeBase
from monai_physio.view.viewer_base import ViewerBase


class _Layer(VisualizeBase):
    """A layer that records nothing; only its frame index matters."""


def _viewer(loop: bool = True) -> tuple[ViewerBase, _Layer, _Layer]:
    """A 1 s layer at 4 frames and a 2 s layer at 3 frames, from t = 0 s."""
    fast = _Layer(np.array([0.0, 0.25, 0.5, 1.0]))
    slow = _Layer(np.array([0.0, 1.0, 2.0]))
    return ViewerBase([fast, slow], loop=loop), fast, slow


def test_clock_spans_all_layers_and_each_layer_shows_its_last_frame() -> None:
    """The clock runs to the latest frame; layers hold their frame at or before it."""
    viewer, fast, slow = _viewer()
    assert (viewer.start_s, viewer.end_s) == (0.0, 2.0)
    viewer.set_time(0.6)
    assert (fast.index, slow.index) == (2, 0)
    viewer.set_time(1.5)
    assert (fast.index, slow.index) == (3, 1)
    viewer.set_time(99.0)
    assert viewer.time_s == 2.0
    assert slow.index == 2


def test_scrub_maps_a_fraction_of_the_span() -> None:
    """Scrubbing to 0.25 moves the clock a quarter of the way."""
    viewer, _, _ = _viewer()
    viewer.scrub(0.25)
    assert viewer.time_s == pytest.approx(0.5)


def test_step_advances_only_while_playing_and_wraps() -> None:
    """A paused viewer holds; a playing one shows the last frame as long as
    the frame before it, then wraps."""
    viewer, _, _ = _viewer()
    viewer.step(0.5)
    assert viewer.time_s == 0.0
    viewer.set_playing(True)
    viewer.step(1.5)
    assert viewer.time_s == pytest.approx(1.5)
    # The last two frames are 1 s apart: the last one is held for 1 s.
    assert viewer.tail_s == 1.0
    viewer.step(1.0)
    assert viewer.time_s == 2.0
    viewer.step(1.0)
    assert viewer.time_s == pytest.approx(0.5)


def test_a_loop_shows_its_last_frame() -> None:
    """Steps that never land on the last frame's time still show it."""
    layer = _Layer(np.array([0.0, 1.0]))
    viewer = ViewerBase([layer])
    viewer.set_playing(True)
    shown = []
    for _ in range(12):
        viewer.step(0.27)
        shown.append(layer.index)
    assert shown == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1]
    # Giving the layers again, as a sent surface does, is not a seek.
    for _ in range(2):
        viewer.set_layers(viewer.layers)
        viewer.step(0.27)
    assert layer.index == 1
    viewer.step(0.27)
    assert layer.index == 0
    # Frames added after the one that is held are played, not skipped.
    viewer.set_time(1.0)
    viewer.step(0.5)
    viewer.set_layers([_Layer(np.array([0.0, 1.0, 1.5, 2.0]))])
    viewer.step(0.25)
    assert viewer.time_s == pytest.approx(1.25)
    # Nor does a hold outlast a timeline that became shorter.
    viewer.set_time(2.0)
    viewer.step(0.4)
    viewer.set_layers([_Layer(np.array([0.0, 1.0, 1.1]))])
    viewer.step(0.05)
    assert viewer.time_s == pytest.approx(1.1)


def test_the_rate_scales_the_playback_speed() -> None:
    viewer, _, _ = _viewer()
    viewer.set_playing(True)
    viewer.set_rate(0.5)
    viewer.step(1.0)
    assert viewer.time_s == pytest.approx(0.5)
    with pytest.raises(ValueError):
        viewer.set_rate(0.0)


def test_step_frame_pauses_and_moves_between_the_frames_of_all_layers() -> None:
    """From 0.6 s the shown frame is the one at 0.5 s; the ends hold."""
    viewer, fast, slow = _viewer()
    times = np.unique(np.concatenate([fast.times, slow.times]))
    shown = int(np.searchsorted(times, 0.6, "right")) - 1
    viewer.set_playing(True)
    viewer.set_time(0.6)
    viewer.step_frame(1)
    assert not viewer.playing
    assert viewer.time_s == pytest.approx(times[shown + 1])
    viewer.step_frame(-2)
    assert viewer.time_s == pytest.approx(times[shown - 1])
    viewer.step_frame(-99)
    assert viewer.time_s == viewer.start_s
    viewer.step_frame(99)
    assert viewer.time_s == viewer.end_s


def test_step_without_loop_pauses_at_the_end() -> None:
    """With looping off the clock stops on the last frame."""
    viewer, _, _ = _viewer(loop=False)
    viewer.set_playing(True)
    viewer.step(5.0)
    assert viewer.time_s == 2.0
    assert not viewer.playing


def test_cameras_merge_with_the_first_layer_winning() -> None:
    """A repeated camera name keeps the first layer's viewpoint."""
    viewer, fast, slow = _viewer()
    fast.cameras["front"] = Camera((0.0, -1.0, 0.0), 90.0, 0.0)
    slow.cameras["front"] = Camera((9.0, 9.0, 9.0), 0.0, 0.0)
    slow.cameras["top"] = Camera((0.0, 0.0, 1.0), 0.0, -90.0)
    assert viewer.cameras["front"].position == (0.0, -1.0, 0.0)
    assert set(viewer.cameras) == {"front", "top"}


def test_a_viewer_needs_a_layer() -> None:
    """An empty layer list is rejected."""
    with pytest.raises(ValueError, match="layer"):
        ViewerBase([])
