"""
Command-line viewer of time-sampled USD files.

Plays the meshes of a USD file written by the MONAI Physio exporters in a
Newton window, with a time slider, play and loop controls, and the file's
cameras. The file is only read. Needs ``pip install monai-physio[view]``
(``[view-rtx]`` for ``--renderer rtx``). Run as a separate process, for
example from Slicer, so a viewer failure cannot affect the caller.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional


def main() -> int:
    """Open the viewer, or save one screenshot with ``--screenshot``."""
    parser = argparse.ArgumentParser(
        description="View a time-sampled USD file written by MONAI Physio."
    )
    parser.add_argument("usd", type=Path, help="USD file (.usd, .usda or .usdc)")
    parser.add_argument(
        "--renderer",
        choices=["gl", "rtx"],
        default="gl",
        help="OpenGL (default) or ray-traced RTX renderer",
    )
    parser.add_argument("--camera", help="Name of a camera in the file to look through")
    parser.add_argument(
        "--time", type=float, default=None, help="Start time in seconds"
    )
    parser.add_argument(
        "--no-loop", action="store_true", help="Stop at the end when playing"
    )
    parser.add_argument(
        "--play", action="store_true", help="Start playing instead of paused"
    )
    parser.add_argument(
        "--cut",
        choices=["x", "y", "z"],
        help="Start with a cutting plane facing this axis through the scene center",
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        help="Render one frame offscreen to this image and exit",
    )
    args = parser.parse_args()
    screenshot: Optional[Path] = args.screenshot

    try:
        from monai_physio.view.viewer_newton import ViewerNewton
        from monai_physio.view.visualize_usd import VisualizeUSD

        viewer = ViewerNewton(
            [VisualizeUSD(args.usd, loop=not args.no_loop)],
            renderer=args.renderer,
            headless=screenshot is not None,
            loop=not args.no_loop,
        )
        try:
            if args.camera is not None:
                viewer.pick_camera(args.camera)
            if args.time is not None:
                viewer.set_time(args.time)
            if args.cut is not None:
                viewer.cutting_plane.set_axis(args.cut)
                viewer.cutting_plane.enabled = True
            viewer.set_playing(args.play)
            if screenshot is not None:
                viewer.run(frames=2)
                viewer.screenshot(screenshot)
            else:
                viewer.run()
        finally:
            viewer.close()
    except (ImportError, FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
