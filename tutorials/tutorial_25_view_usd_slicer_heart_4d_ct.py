"""
Tutorial 25 (Slicer Heart): View the Time-Sampled USD With the Newton Viewer

Purpose
-------
Play the animated USD that Tutorial 1 wrote, with the Newton viewer behind
``monai-physio-view``: render screenshots offscreen at three times of the
cycle, and optionally open the interactive window. The viewer only reads the
file.

Data Required
-------------
``tutorials/output/tutorial_01_convert_to_usd_slicer_heart_4d_ct/
cardiac_model.all_painted.usd``, written by
``tutorial_01_convert_to_usd_slicer_heart_4d_ct.py``.

Requires the ``view`` extra: ``pip install "monai-physio[view]"``. The same
file opens from a terminal with ``monai-physio-view --opengl <file.usd>``;
without ``--opengl`` it uses the ray-traced RTX renderer (extra ``view-rtx``).
"""

# Imports
from __future__ import annotations

import logging
from pathlib import Path

from parameters_base import ParametersBase

from monai_physio import ProcessTests
from monai_physio.view.viewer_newton import ViewerNewton
from monai_physio.view.visualize_usd import VisualizeUSD

if __name__ == "__main__":
    # Data directory specification
    repo_root = Path(__file__).resolve().parent.parent
    class_name = "tutorial_25_view_usd_slicer_heart_4d_ct"

    tutorial_paths = ParametersBase()
    test_mode = ProcessTests.running_as_test()
    output_dir = tutorial_paths.output_directory(test_mode) / class_name
    usd_file = (
        tutorial_paths.output_directory(test_mode)
        / "tutorial_01_convert_to_usd_slicer_heart_4d_ct"
        / "cardiac_model.all_painted.usd"
    )

    # Set True to open the interactive window after the screenshots. Drag to
    # orbit, use the Controls tab for the time slider, play and loop.
    show_window = False
    renderer = "gl"  # or "rtx" with the view-rtx extra
    log_level = logging.INFO

    # Directory setup and data reading
    output_dir.mkdir(parents=True, exist_ok=True)
    if not usd_file.is_file():
        raise FileNotFoundError(
            f"{usd_file} not found. Run "
            "tutorial_01_convert_to_usd_slicer_heart_4d_ct.py first."
        )

    # Visualizer: the time axis, meshes and cameras of the USD file
    visualize = VisualizeUSD(usd_file)

    # Viewer execution: one offscreen frame at the start, middle and end
    screenshots = []
    viewer = ViewerNewton([visualize], renderer=renderer, headless=True)
    try:
        for name, fraction in (("start", 0.0), ("middle", 0.5), ("end", 1.0)):
            viewer.scrub(fraction)
            viewer.run(frames=2)
            path = output_dir / f"usd_view_{name}.png"
            viewer.screenshot(path)
            screenshots.append(path)
    finally:
        viewer.close()

    if show_window:
        window = ViewerNewton([visualize], renderer=renderer)
        try:
            window.set_playing(True)
            window.run()
        finally:
            window.close()

    tutorial_results = {
        "usd_file": usd_file,
        "frames": visualize.frame_count,
        "times_s": [float(visualize.times[0]), float(visualize.times[-1])],
        "meshes": len(visualize.meshes),
        "screenshots": screenshots,
    }
