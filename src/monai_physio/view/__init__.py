"""Visualizers of time-sampled results and the viewers that draw them.

A :class:`VisualizeBase` provides what to show and when; a viewer draws it.
The saved-flow visualizers :class:`VisualizeFlowFieldsNS`,
:class:`VisualizeFlowFieldsLB` and :class:`VisualizeFlowFields1DNS` are here. ``import monai_physio`` does not
load this subpackage. The Newton viewer needs the ``view`` extra
(``pip install monai-physio[view]``) and checks for it when it is imported;
the visualizers load it, for screenshots and movies, only when those are made.
:func:`launch` starts the viewer as a process of its own, for other programs.
"""

from .launch import launch, launch_command
from .process_control import send_command
from .visualize_arrays import VisualizeArrays
from .visualize_base import Camera, DrawTarget, VisualizeBase
from .visualize_flow_fields_1d_ns import VisualizeFlowFields1DNS
from .visualize_flow_fields_base import VisualizeFlowFieldsBase
from .visualize_flow_fields_lb import VisualizeFlowFieldsLB
from .visualize_flow_fields_ns import VisualizeFlowFieldsNS
from .visualize_flow_usd import VisualizeFlowUSD

__all__ = [
    "Camera",
    "DrawTarget",
    "VisualizeArrays",
    "VisualizeBase",
    "VisualizeFlowFields1DNS",
    "VisualizeFlowFieldsBase",
    "VisualizeFlowFieldsLB",
    "VisualizeFlowFieldsNS",
    "VisualizeFlowUSD",
    "launch",
    "launch_command",
    "send_command",
]
