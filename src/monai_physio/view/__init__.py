"""Visualizers of time-sampled results and the viewers that draw them.

A :class:`VisualizeBase` provides what to show and when; a viewer draws it.
``import monai_physio`` does not load this subpackage. The Newton viewer needs
the ``view`` extra (``pip install monai-physio[view]``) and checks for it when
it is imported.
"""

from .visualize_base import Camera, DrawTarget, VisualizeBase

__all__ = ["Camera", "DrawTarget", "VisualizeBase"]
