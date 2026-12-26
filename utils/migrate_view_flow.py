"""Move code that imports the flow-field visualizers to ``monai_physio.view``.

``VisualizeFlowFieldsBase``, ``VisualizeFlowFieldsNS``,
``VisualizeFlowFieldsLB`` and ``VisualizeFlowFields1DNS`` left the ``monai_physio`` namespace; they are
imported from ``monai_physio.view``.  In ``.py``, ``.rst`` and ``.md`` files
this script rewrites:

- ``from monai_physio import A, VisualizeFlowFieldsNS`` into
  ``from monai_physio import A`` and
  ``from monai_physio.view import VisualizeFlowFieldsNS``;
- ``from monai_physio.visualize_flow_fields_<ns|lb|base|1d_ns> import ...`` into
  the same names from ``monai_physio.view``;
- dotted names such as ``monai_physio.VisualizeFlowFieldsNS`` into
  ``monai_physio.view.VisualizeFlowFieldsNS``, and in ``.py`` files
  ``import monai_physio`` gets ``import monai_physio.view`` after it, which
  the dotted names need.

Comments inside or after a ``from monai_physio import (...)`` that is
rewritten are dropped.

The Trame interface and the PyVista plotter are gone, so the script only
warns, and leaves the code for review, where a file uses ``create_app``,
``.plotter``, ``rotate_camera``, ``zoom_camera`` or ``off_screen``; the
migration guide shows their replacements.

Usage::

    python utils/migrate_view_flow.py PATH [PATH ...]           # dry run
    python utils/migrate_view_flow.py PATH [PATH ...] --apply   # rewrite
"""

from __future__ import annotations

import argparse
import difflib
import re
from pathlib import Path

CLASSES = (
    "VisualizeFlowFields1DNS",
    "VisualizeFlowFieldsBase",
    "VisualizeFlowFieldsLB",
    "VisualizeFlowFieldsNS",
)
MODULES = (
    "visualize_flow_fields_1d_ns",
    "visualize_flow_fields_base",
    "visualize_flow_fields_lb",
    "visualize_flow_fields_ns",
)
_SUFFIXES = {".py", ".rst", ".md"}
_REVIEW = re.compile(r"\.create_app\(|\.plotter\b|rotate_camera|zoom_camera|off_screen")
#: Space between words, which a backslash can continue on the next line.
_SPACE = r"(?:[ \t]|\\\n)+"
_FROM_PACKAGE = re.compile(
    rf"^(?P<indent>[ \t]*)from{_SPACE}monai_physio{_SPACE}import{_SPACE}"
    r"(?P<names>\([^)]*\)|(?:\\\n|[^\n(#])*)(?:[ \t]*#[^\n]*)?$",
    re.MULTILINE,
)
_FROM_MODULE = re.compile(
    rf"from monai_physio\.(?:{'|'.join(MODULES)}) import", re.MULTILINE
)
_DOTTED = re.compile(rf"\bmonai_physio\.(?P<name>{'|'.join(CLASSES)})\b")
_IMPORT_PACKAGE = re.compile(
    r"^(?P<indent>[ \t]*)import monai_physio[ \t]*(?:#[^\n]*)?$", re.MULTILINE
)
_IMPORT_VIEW = re.compile(r"^import monai_physio\.view\b", re.MULTILINE)
_COMMENT = re.compile(r"#[^\n]*")


def _split_imports(match: re.Match[str]) -> str:
    """Move the visualizer names of one ``from monai_physio import``."""
    listed = _COMMENT.sub("", match["names"].strip("()"))
    names = [n.strip() for n in re.sub(r"\\?\n", " ", listed).split(",")]
    names = [n for n in names if n]
    moved = [n for n in names if n.split(" as ")[0] in CLASSES]
    if not moved:
        return match.group(0)
    kept = [n for n in names if n not in moved]
    indent = match["indent"]
    lines = []
    if kept:
        lines.append(f"{indent}from monai_physio import {', '.join(kept)}")
    lines.append(f"{indent}from monai_physio.view import {', '.join(moved)}")
    return "\n".join(lines)


def _import_view(text: str) -> str:
    """Add ``import monai_physio.view`` beside ``import monai_physio``.

    Beside the one at the top level of the file, which serves all of it, or
    without one beside each, as every function has its own.
    """
    if _IMPORT_VIEW.search(text):
        return text
    top = any(not match["indent"] for match in _IMPORT_PACKAGE.finditer(text))

    def add(match: re.Match[str]) -> str:
        if top and match["indent"]:
            return match.group(0)
        return f"{match.group(0)}\n{match['indent']}import monai_physio.view"

    return _IMPORT_PACKAGE.sub(add, text)


def convert(text: str, code: bool = True) -> str:
    """Return the text with the visualizer imports and dotted names moved.

    Args:
        text: Contents of a file.
        code: Whether the text is Python code, where a moved dotted name
            needs ``import monai_physio.view`` beside ``import monai_physio``.
    """
    text = _FROM_PACKAGE.sub(_split_imports, text)
    text = _FROM_MODULE.sub("from monai_physio.view import", text)
    text, moved = _DOTTED.subn(r"monai_physio.view.\g<name>", text)
    return _import_view(text) if code and moved else text


def main() -> None:
    """Dry-run or apply the conversion on the files under the given paths."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true", help="rewrite the files")
    arguments = parser.parse_args()
    files = [
        f
        for path in arguments.paths
        for f in ([path] if path.is_file() else sorted(path.rglob("*")))
        if f.suffix in _SUFFIXES and f.is_file()
    ]
    for file in files:
        old = file.read_text(encoding="utf-8")
        new = convert(old, code=file.suffix == ".py")
        if _REVIEW.search(new) and any(c in new for c in CLASSES):
            print(f"{file}: review create_app, plotter, camera or off_screen use")
        if new == old:
            continue
        if arguments.apply:
            file.write_text(new, encoding="utf-8", newline="")
        else:
            print(
                "".join(
                    difflib.unified_diff(
                        old.splitlines(True), new.splitlines(True), str(file), str(file)
                    )
                )
            )


if __name__ == "__main__":
    main()
