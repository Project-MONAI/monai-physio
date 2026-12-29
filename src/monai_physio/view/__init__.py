"""Visualizers of time-sampled results and the viewers that draw them.

A :class:`VisualizeBase` provides what to show and when; a viewer draws it.
``import monai_physio`` does not load this subpackage, which itself loads each
class at its first use. The Newton viewer needs the ``view`` extra
(``pip install monai-physio[view]``) and checks for it when it is imported;
:class:`RecordUSD`, which makes screenshots and movies of a USD file, imports it
when it opens the file.
:func:`launch` starts the viewer as a process of its own, for other programs, and
:func:`prepare` compiles its GPU code beforehand.
"""

from typing import TYPE_CHECKING, Any

from .._lazy_imports import lazy_attribute

# Not at first use: the module and the function have the same name, and importing
# the module later would put it in the place of the function.
from .launch import launch, launch_command, prepare

if TYPE_CHECKING:
    from .process_control import send_command
    from .record_usd import RecordUSD
    from .visualize_arrays import VisualizeArrays
    from .visualize_base import Camera, DrawTarget, VisualizeBase
    from .visualize_flow_usd import VisualizeFlowUSD
    from .visualize_image import VisualizeImage
    from .visualize_image_usd import VisualizeImageUSD

#: Public name -> module that defines it, as in the imports above.
_MODULE_OF = {
    "Camera": "visualize_base",
    "DrawTarget": "visualize_base",
    "RecordUSD": "record_usd",
    "VisualizeArrays": "visualize_arrays",
    "VisualizeBase": "visualize_base",
    "VisualizeFlowUSD": "visualize_flow_usd",
    "VisualizeImage": "visualize_image",
    "VisualizeImageUSD": "visualize_image_usd",
    "send_command": "process_control",
}

__all__ = [
    "Camera",
    "DrawTarget",
    "RecordUSD",
    "VisualizeArrays",
    "VisualizeBase",
    "VisualizeFlowUSD",
    "VisualizeImage",
    "VisualizeImageUSD",
    "launch",
    "launch_command",
    "prepare",
    "send_command",
]

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        return lazy_attribute(__name__, _MODULE_OF, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
