"""Show the last beat of the rigid 3D aortic flow.

By default this opens the viewer (needs ``monai-physio[view]``).
``--screenshot PATH`` saves one frame and ``--movie PATH.mp4`` records the beat
off screen, with the field on a cross-section 10 mm above the root and velocity
arrows there; ``--field`` and ``--time`` choose what they show.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "BloodFlow-1D-Rigid-Warp"))
from flow_usd import USD_FILE, view

CAPTION = (
    "Rigid sample-69 anatomy; P2/P1 Warp FEM; RCR outlets\n"
    "Demonstration: time and mesh convergence not established"
)
FIELDS = {"pressure": "pressure_pa", "velocity": "velocity_m_s"}

if __name__ == "__main__":
    view(__doc__, ROOT / "output" / "flow" / USD_FILE, CAPTION, FIELDS, True)
