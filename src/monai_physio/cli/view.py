"""
Command-line viewer of time-sampled USD files.

Plays the meshes of a USD file written by the MONAI Physio exporters in a
Newton window, with a time slider, play and loop controls, and the file's
cameras. The velocity of a tetrahedral mesh can be shown as streamlines,
arrows or particles; particles seeded over the whole lumen are the default.
Slices of the 3D and 4D medical images of the file are shown among them. The
file says how it is first shown, and the options below take precedence.
The file is only read. The default OpenGL renderer needs
``pip install monai-physio[view]``; ``--rtx`` uses the ray-traced renderer,
which needs ``monai-physio[view-rtx]``. Run as a separate process, for
example from Slicer, so a viewer failure cannot affect the caller.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from monai_physio.view.visualize_base import VisualizeBase

#: Longest time [s] that ``--prepare`` may take, without and with ``--rtx``. On a fast
#: computer, compiling takes seconds without it and some minutes with it.
PREPARE_LIMIT_S, PREPARE_RTX_LIMIT_S = 300.0, 1800.0


def build_parser() -> argparse.ArgumentParser:
    """The command-line options of the viewer."""
    parser = argparse.ArgumentParser(
        description="View a time-sampled USD file written by MONAI Physio."
    )
    parser.add_argument(
        "usd",
        type=Path,
        nargs="?",
        help="USD file (.usd, .usda or .usdc); may be omitted with --control, "
        "to show only what the other program sends, and with --prepare",
    )
    parser.add_argument(
        "--rtx",
        action="store_true",
        help="Use the ray-traced RTX renderer instead of the default OpenGL one",
    )
    parser.add_argument("--camera", help="Name of a camera in the file to look through")
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="Start time in seconds (default: that of the file)",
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
        "--color-by",
        metavar="FIELD",
        help="Color the surfaces by this value of the file instead of their USD "
        "color; an unknown name lists the available ones",
    )
    parser.add_argument(
        "--colormap",
        help="Matplotlib colormap name for --color-by (default: automatic)",
    )
    parser.add_argument(
        "--range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Color range for --color-by (default: the values of all frames)",
    )
    parser.add_argument(
        "--flow",
        choices=["none", "streamlines", "arrows", "particles"],
        help="Show the velocity and displacement fields of the file this way; a "
        "displacement has no particles (default: velocity as particles, "
        "displacement as arrows)",
    )
    parser.add_argument(
        "--control",
        action="store_true",
        help="Obey the commands another program writes to standard input "
        "(see monai_physio.view.process_control); with --screenshot, the image "
        "is made once that program closes the pipe",
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        help="Render one frame offscreen to this image and exit",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Show nothing, but do what the first use of the viewer would take "
        "time for, such as compiling its GPU code, and exit; with --rtx, for "
        "the RTX renderer instead, which takes minutes",
    )
    return parser


def _layers(source: ProcessUSDSource, args: argparse.Namespace) -> list[VisualizeBase]:
    """Open the file and apply the options that choose what is shown."""
    from monai_physio.view.visualize_flow_usd import VisualizeFlowUSD
    from monai_physio.view.visualize_usd import VisualizeUSD

    layers = source.layers(loop=not args.no_loop)
    if args.color_by is not None:
        layer = layers[0]
        if not isinstance(layer, VisualizeUSD):
            raise ValueError(f"--color-by needs surfaces; {args.usd} has none")
        if args.color_by not in layer.fields:
            raise ValueError(
                f"Unknown field {args.color_by}; the file has: "
                + ", ".join(layer.fields)
            )
        layer.set_field(args.color_by)
        layer.set_colormap(args.colormap)
        if args.range is not None:
            layer.set_range("manual", *args.range)
    if args.flow is not None:
        flows = [layer for layer in layers if isinstance(layer, VisualizeFlowUSD)]
        flows = [flow for flow in flows if args.flow in flow.modes]
        if not flows and args.flow != "none":
            raise ValueError(f"{args.usd} has no field that is shown as {args.flow}")
        for flow in flows:
            flow.set_mode(args.flow)
    return layers


def _import_newton() -> None:
    """Import Newton; the main thread imports it again, and reports what is wrong."""
    with contextlib.suppress(Exception):
        import newton.viewer  # noqa: F401


def _limit_preparation(
    reader: Optional[subprocess.Popen[bytes]], limit_s: float
) -> None:
    """End this process and ``reader`` after ``limit_s`` seconds, whatever they do."""

    def give_up() -> None:
        try:
            print(f"Error: not done after {limit_s:g} s", file=sys.stderr)
            if reader is not None:
                reader.terminate()
        finally:
            # The only way out while the main thread hangs in a call.
            os._exit(1)

    # Never cancelled, as Python may hang when it ends too.
    limit = threading.Timer(limit_s, give_up)
    limit.daemon = True
    limit.start()


def _prepare(reader: Optional[subprocess.Popen[bytes]], rtx: bool) -> int:
    """Prepare the viewer, and wait until the files of its packages are read."""
    try:
        from monai_physio.view.prepare_renderer import prepare_renderer

        prepare_renderer("rtx" if rtx else "gl")
    except Exception as error:  # noqa: BLE001 - CLI boundary
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if reader is not None:
        reader.wait()
    return 0


def main() -> int:
    """Open the viewer, save one ``--screenshot``, or ``--prepare`` for a launch.

    Call it with ``--prepare`` only in a process of its own, which that may end.
    """
    parser = build_parser()
    args = parser.parse_args()
    if args.usd is None and not args.control and not args.prepare:
        parser.error("a USD file is required unless --control or --prepare is given")

    from monai_physio.view.read_ahead import read_ahead

    with read_ahead(
        ["numpy", "pxr", "warp", "newton", "imgui_bundle", "pyglet", "matplotlib"]
    ) as reader:
        if args.prepare:
            _limit_preparation(
                reader, PREPARE_RTX_LIMIT_S if args.rtx else PREPARE_LIMIT_S
            )
        try:
            # Importing pxr modules in two threads at once can fail. Before the thread
            # below starts, import all that it would import, and what the viewer uses.
            from pxr import (  # noqa: F401
                Gf,
                Sdf,
                Usd,
                UsdGeom,
                UsdPhysics,
                UsdShade,
                UsdUtils,
                Vt,
            )
        except ImportError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        # Importing Newton takes about as long as reading a file: do both at once.
        threading.Thread(target=_import_newton).start()
        return _prepare(reader, args.rtx) if args.prepare else _view(args)


def _view(args: argparse.Namespace) -> int:
    """Open the viewer, or save one screenshot with ``--screenshot``."""
    screenshot: Optional[Path] = args.screenshot
    try:
        from monai_physio.view.process_usd_source import ProcessUSDSource
        from monai_physio.view.viewer_newton import ViewerNewton
        from monai_physio.view.visualize_arrays import VisualizeArrays
        from monai_physio.view.visualize_flow_usd import VisualizeFlowUSD

        source = None if args.usd is None else ProcessUSDSource(args.usd)
        viewer = ViewerNewton(
            [VisualizeArrays()] if source is None else _layers(source, args),
            renderer="rtx" if args.rtx else "gl",
            headless=screenshot is not None,
            loop=not args.no_loop,
        )
        viewer.source = source
        if args.control:
            from monai_physio.view.process_control import ProcessControl

            # Unbuffered: Python cannot exit while a thread waits in sys.stdin.
            viewer.control = ProcessControl(
                io.FileIO(sys.stdin.fileno(), closefd=False)
            )
        try:
            if source is not None:
                viewer.show_first_view(source.first_view)
            if args.camera is not None:
                viewer.pick_camera(args.camera)
            if args.time is not None:
                viewer.set_time(args.time)
            if args.cut is not None:
                viewer.cutting_plane.set_axis(args.cut)
                viewer.cutting_plane.enabled = True
            if args.play:
                viewer.set_playing(True)
            if screenshot is not None:
                # The picture is of the requested time, whatever the file asks for.
                viewer.set_playing(args.play)
                if viewer.control is not None:
                    viewer.control.wait()
                # Particles need steps to spread from their seeds.
                particles = any(
                    isinstance(layer, VisualizeFlowUSD) and layer.mode == "particles"
                    for layer in viewer.layers
                )
                viewer.run(frames=200 if particles else 2)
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
