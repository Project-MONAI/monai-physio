"""Browse, screenshot or record the saved compliant-aorta FSI fields.

By default this opens a Newton window (needs ``monai-physio[view]``).
``--screenshot PATH`` saves one frame; ``--movie PATH`` records the reported
beat off screen into an MP4, with a slice 10 mm above the root, velocity arrows
and color limits fixed over that beat.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from monai_physio.view import Camera, VisualizeFlowFieldsNS

ROOT = Path(__file__).resolve().parent
CAPTION = (
    "Candidate-20 lumen and Neo-Hookean wall (E 1 MPa); P2/P1 Warp FEM; RCR outlets\n"
    "Demonstration: true wall motion (not exaggerated); not validated physiology"
)


def top_view(viewer: VisualizeFlowFieldsNS) -> None:
    """Look down the Z axis with Y up, as these results' Y-up frame needs."""
    lower, upper = np.asarray(viewer.grid.bounds).reshape(3, 2).T
    center = (lower + upper) / 2.0
    front = Camera.framing(lower, upper)
    distance = float(np.linalg.norm(np.asarray(front.position) - center))
    viewer.cameras["front"] = Camera(
        (float(center[0]), float(center[1]), float(center[2]) + distance), 90.0, -90.0
    )


def main() -> None:
    """Open the viewer, save one frame or record a movie."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preparation", type=Path, default=ROOT / "output" / "prepared"
    )
    parser.add_argument("--results", type=Path, default=ROOT / "output" / "fsi")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--movie", type=Path)
    parser.add_argument(
        "--field",
        choices=[*VisualizeFlowFieldsNS.FIELDS, "displacement"],
        default="pressure",
    )
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    viewer = VisualizeFlowFieldsNS(args.results, caption=CAPTION)
    top_view(viewer)
    viewer.set_field(args.field)
    if args.index is not None:
        viewer.set_time(args.index)
    if args.movie:
        ports = json.loads((args.preparation / "ports.json").read_text())
        low, high = viewer.grid.bounds[2:4]
        root = ports["root_inlet"]["center_m"][1]
        viewer.set_slice("y", (root + 0.010 - low) / (high - low))
        viewer.set_vectors(True)
        run = json.loads((args.results / "run.json").read_text())
        start = run["report_from_s"]
        report = viewer.record_movie(args.movie.resolve(), start)
        print(json.dumps(report, indent=2))
    elif args.screenshot:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        viewer.screenshot(args.screenshot)
        print(json.dumps(viewer.snapshot(), indent=2))
    else:
        from monai_physio.view.viewer_newton import ViewerNewton

        # A new window starts its clock at the first frame: keep the shown one.
        shown_s = float(viewer.times[viewer.index])
        window = ViewerNewton([viewer])
        window.set_time(shown_s)
        window.run()


if __name__ == "__main__":
    main()
