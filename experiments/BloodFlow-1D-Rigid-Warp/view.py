"""Show the 1D trunk fields over the fixed source anatomy.

The coloured tube shows section-mean values from run.py, not a 3D field; the
translucent anatomy takes the value of the nearest section.
By default this opens the viewer (needs ``monai-physio[view]``).
``--screenshot PATH`` saves one frame and ``--movie PATH.mp4`` records the beat
off screen; ``--field`` and ``--time`` choose what they show.
"""

from __future__ import annotations

from pathlib import Path

from flow_usd import USD_FILE, view

ROOT = Path(__file__).resolve().parent
CAPTION = (
    "Rigid sample-69 anatomy; the tube shows 1D section means\n"
    "RCR outlet; rigid wall; no branch flow"
)
FIELDS = {"velocity": "mean_velocity_m_s", "pressure": "pressure_pa"}

if __name__ == "__main__":
    view(__doc__, ROOT / "output" / "flow" / USD_FILE, CAPTION, FIELDS)
