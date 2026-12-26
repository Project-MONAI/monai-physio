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
    assert _MODULE.convert(old, code=False) == (
        ":class:`monai_physio.view.VisualizeFlowFieldsNS` and monai_physio.WarpFlowNS"
    )


def test_code_that_uses_a_dotted_name_imports_the_view() -> None:
    """``import monai_physio`` does not load ``monai_physio.view``."""
    old = "import monai_physio\n\nviewer = monai_physio.VisualizeFlowFieldsNS(r)\n"
    new = (
        "import monai_physio\nimport monai_physio.view\n\n"
        "viewer = monai_physio.view.VisualizeFlowFieldsNS(r)\n"
    )
    assert _MODULE.convert(old) == new
    assert _MODULE.convert(new) == new
    compile(new, "migrated.py", "exec")
    # A comment after the import does not hide it.
    commented = _MODULE.convert(old.replace("physio\n", "physio  # views\n", 1))
    assert commented == new.replace("physio\n", "physio  # views\n", 1)


def test_a_comment_after_a_parenthesized_import_does_not_hide_it() -> None:
    old = "from monai_physio import (\n    VisualizeFlowFieldsNS,\n)  # noqa: F401\n"
    new = "from monai_physio.view import VisualizeFlowFieldsNS\n"
    assert _MODULE.convert(old) == new


def test_comments_in_a_parenthesized_import_do_not_join_names() -> None:
    old = (
        "from monai_physio import (\n"
        "    VisualizeFlowFieldsNS,  # viewer\n"
        "    ProcessTests,\n"
        ")\n"
    )
    new = _MODULE.convert(old)
    assert new == (
        "from monai_physio import ProcessTests\n"
        "from monai_physio.view import VisualizeFlowFieldsNS\n"
    )
    compile(new, "migrated.py", "exec")


def test_an_import_continued_by_backslashes_is_read_to_its_end() -> None:
    new = (
        "from monai_physio import ProcessTests\n"
        "from monai_physio.view import VisualizeFlowFieldsNS\n"
    )
    for old in (
        "from monai_physio import VisualizeFlowFieldsNS, \\\n    ProcessTests\n",
        "from monai_physio import \\\n    ProcessTests, \\\n    VisualizeFlowFieldsNS\n",
        "from monai_physio \\\n    import (VisualizeFlowFieldsNS, ProcessTests)\n",
    ):
        assert _MODULE.convert(old) == new
    # A backslash that ends a comment continues nothing.
    old = "from monai_physio import VisualizeFlowFieldsNS  # a \\\nx = 1\n"
    assert _MODULE.convert(old) == (
        "from monai_physio.view import VisualizeFlowFieldsNS\nx = 1\n"
    )


def test_every_function_that_imports_the_package_imports_the_view() -> None:
    """No function depends on another one having been called before it."""
    function = (
        "def {name}():\n    import monai_physio\n"
        "    return monai_physio.VisualizeFlowFieldsNS\n"
    )
    old = function.format(name="first") + function.format(name="second")
    new = _MODULE.convert(old)
    assert new.count("    import monai_physio\n    import monai_physio.view\n") == 2
    assert _MODULE.convert(new) == new
    compile(new, "migrated.py", "exec")
    # One import at the top level serves the functions too.
    new = _MODULE.convert("import monai_physio\n" + old)
    assert new.count("import monai_physio.view\n") == 1
    assert new.startswith("import monai_physio\nimport monai_physio.view\n")
