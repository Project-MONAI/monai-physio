"""Tests of the script that moves visualizer imports to monai_physio.view."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "utils" / "migrate_view_flow.py"
_SPEC = importlib.util.spec_from_file_location("migrate_view_flow", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_package_imports_split_and_module_imports_move() -> None:
    """Other names stay in monai_physio; the visualizers come from the view."""
    old = (
        "from monai_physio import ProcessTests, VisualizeFlowFieldsNS as V\n"
        "from monai_physio.visualize_flow_fields_1d_ns import "
        "VisualizeFlowFields1DNS\n"
        "from monai_physio import WarpFlowNS\n"
    )
    assert _MODULE.convert(old) == (
        "from monai_physio import ProcessTests\n"
        "from monai_physio.view import VisualizeFlowFieldsNS as V\n"
        "from monai_physio.view import VisualizeFlowFields1DNS\n"
        "from monai_physio import WarpFlowNS\n"
    )


def test_dotted_names_move_and_other_names_are_untouched() -> None:
    """Documentation references follow the move."""
    old = ":class:`monai_physio.VisualizeFlowFieldsNS` and monai_physio.WarpFlowNS"
    assert _MODULE.convert(old) == (
        ":class:`monai_physio.view.VisualizeFlowFieldsNS` and monai_physio.WarpFlowNS"
    )
