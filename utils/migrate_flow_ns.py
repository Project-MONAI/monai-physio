"""Convert code that uses the 2026.11.2 blood-flow API to the NS/base split.

The Warp blood-flow modules of 2026.11.2 were split into solver-independent
parts and Navier-Stokes (NS) parts.  The old names and their new homes:

- ``warp_navier_stokes``: ``WarpNavierStokes`` -> ``WarpFlowNS``;
  ``Windkessel`` -> ``Windkessel``; ``inlet_flow`` ->
  ``ProcessFlowBoundaries.inlet_flow``; ``find_cudss_library`` ->
  ``WarpCuDssFactor.find_library``; ``CuDssFactor`` -> ``WarpCuDssFactor``;
  ``tetrahedron_edges`` and ``triangle_nodes`` -> ``ProcessVolumetricMesh``
  static methods; ``LENGTH``, ``SPEED``, ``PRECISIONS`` and ``CELL_CHUNK``
  -> ``WarpFlowNS`` class constants.
- ``warp_fluid_structure``: ``WarpFluidStructure`` ->
  ``WarpFluidStructureNS``; ``WarpHyperelasticWall`` ->
  ``WarpHyperelasticWall``; ``laplacian`` and ``quasi_newton_update`` ->
  ``WarpFluidStructureNS`` static methods; ``TRIANGLE_MASS`` and
  ``to_scipy`` -> ``WarpHyperelasticWall`` members.
- ``visualize_flow_fields``: ``VisualizeFlowFields`` ->
  ``VisualizeFlowFieldsNS``; ``create_app(viewer, ...)`` ->
  ``viewer.create_app(...)``; ``VTK_TET_EDGES`` ->
  ``VisualizeFlowFieldsNS.VTK_TET_EDGES``; ``MMHG`` ->
  ``ProcessFlowBoundaries.MMHG_PA``.

Every class above is exported by ``monai_physio``.  The Warp kernels and
FEM integrands keep their names in ``warp_flow_ns`` (from
``warp_navier_stokes``) and ``warp_hyperelastic_wall`` (from
``warp_fluid_structure``).  ``MMHG`` was 133.322; ``MMHG_PA`` is
133.322387415, so converted pressures change in the sixth digit.

Python files are converted through their syntax tree:

- ``from monai_physio.<old module> import ...``, with or without ``as``,
  becomes imports of the new homes, and the names it bound are rewritten
  where they are read, so keyword arguments and assignment targets of the
  same name are left alone;
- ``import monai_physio.<old module> [as alias]`` and ``from monai_physio
  import <old module> [as alias]``: the attributes read through the module
  are rewritten;
- ``from monai_physio import WarpNavierStokes`` and the other renamed
  classes: the import and the names it bound are renamed;
- ``create_app(viewer, ...)`` becomes ``viewer.create_app(...)`` only where
  ``create_app`` comes from ``visualize_flow_fields``.

Then, in every ``.py``, ``.rst`` and ``.md`` file, dotted paths such as
``monai_physio.warp_navier_stokes.inlet_flow`` and the renamed class names
are rewritten in the remaining text (strings, comments, documentation).
A Python file that does not parse gets only this text pass.

The script warns, and leaves the code for review, where a Python file:

- also binds a moved name, as a variable, parameter, function or class;
- uses an old module other than by reading its attributes, for example
  ``monkeypatch.setattr(wns, ...)`` or ``wns.CELL_CHUNK = 4``;
- uses ``create_app`` of ``visualize_flow_fields`` other than as
  ``create_app(viewer, ...)``, for example with the viewer as a keyword;
- reads a moved name in an f-string.

Usage::

    python utils/migrate_flow_ns.py PATH [PATH ...]           # dry run
    python utils/migrate_flow_ns.py PATH [PATH ...] --apply   # rewrite

Every ``.py``, ``.rst`` and ``.md`` file under each PATH is scanned.  The
dry run prints a unified diff of each file that would change; both modes
print warnings about code left for review.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import re
from pathlib import Path
from typing import Optional

#: Old module -> new module holding its kernels and integrands.
KERNEL_MODULES = {
    "warp_navier_stokes": "warp_flow_ns",
    "warp_fluid_structure": "warp_hyperelastic_wall",
    "visualize_flow_fields": "visualize_flow_fields_ns",
}

#: Old module -> new module named in prose about the module itself.
FILE_MODULES = {
    "warp_navier_stokes": "warp_flow_ns",
    "warp_fluid_structure": "warp_fluid_structure_ns",
    "visualize_flow_fields": "visualize_flow_fields_ns",
}

#: (old module, old name) -> (class exported by monai_physio, new expression).
SYMBOLS: dict[tuple[str, str], tuple[str, str]] = {
    ("warp_navier_stokes", "WarpNavierStokes"): ("WarpFlowNS", "WarpFlowNS"),
    ("warp_navier_stokes", "Windkessel"): ("Windkessel", "Windkessel"),
    ("warp_navier_stokes", "inlet_flow"): (
        "ProcessFlowBoundaries",
        "ProcessFlowBoundaries.inlet_flow",
    ),
    ("warp_navier_stokes", "find_cudss_library"): (
        "WarpCuDssFactor",
        "WarpCuDssFactor.find_library",
    ),
    ("warp_navier_stokes", "CuDssFactor"): ("WarpCuDssFactor", "WarpCuDssFactor"),
    ("warp_navier_stokes", "tetrahedron_edges"): (
        "ProcessVolumetricMesh",
        "ProcessVolumetricMesh.tetrahedron_edges",
    ),
    ("warp_navier_stokes", "triangle_nodes"): (
        "ProcessVolumetricMesh",
        "ProcessVolumetricMesh.triangle_nodes",
    ),
    **{
        ("warp_navier_stokes", name): ("WarpFlowNS", f"WarpFlowNS.{name}")
        for name in ("LENGTH", "SPEED", "PRECISIONS", "CELL_CHUNK")
    },
    ("warp_fluid_structure", "WarpFluidStructure"): (
        "WarpFluidStructureNS",
        "WarpFluidStructureNS",
    ),
    ("warp_fluid_structure", "WarpHyperelasticWall"): (
        "WarpHyperelasticWall",
        "WarpHyperelasticWall",
    ),
    **{
        ("warp_fluid_structure", name): (
            "WarpFluidStructureNS",
            f"WarpFluidStructureNS.{name}",
        )
        for name in ("laplacian", "quasi_newton_update")
    },
    **{
        ("warp_fluid_structure", name): (
            "WarpHyperelasticWall",
            f"WarpHyperelasticWall.{name}",
        )
        for name in ("TRIANGLE_MASS", "to_scipy")
    },
    ("visualize_flow_fields", "VisualizeFlowFields"): (
        "VisualizeFlowFieldsNS",
        "VisualizeFlowFieldsNS",
    ),
    ("visualize_flow_fields", "VTK_TET_EDGES"): (
        "VisualizeFlowFieldsNS",
        "VisualizeFlowFieldsNS.VTK_TET_EDGES",
    ),
    ("visualize_flow_fields", "MMHG"): (
        "ProcessFlowBoundaries",
        "ProcessFlowBoundaries.MMHG_PA",
    ),
}

#: Dotted paths of functions that became methods, for the text pass.
METHOD_PATHS = {
    "monai_physio.visualize_flow_fields.create_app": (
        "monai_physio.VisualizeFlowFieldsBase.create_app"
    ),
}

#: Renamed classes of the ``monai_physio`` namespace.
CLASS_RENAMES = {
    "WarpNavierStokes": "WarpFlowNS",
    "WarpFluidStructure": "WarpFluidStructureNS",
    "VisualizeFlowFields": "VisualizeFlowFieldsNS",
    "CuDssFactor": "WarpCuDssFactor",
}

_SUFFIXES = {".py", ".rst", ".md"}


def _new_symbol(module: str, name: str) -> tuple[str, str, Optional[str]]:
    """Return (class to import, new expression, kernel module) of an old name.

    The kernel module is set, and the class empty, for a name that keeps its
    name in a new module.
    """
    if (module, name) in SYMBOLS:
        home, expression = SYMBOLS[(module, name)]
        return home, expression, None
    return "", name, KERNEL_MODULES[module]


class _Converter(ast.NodeVisitor):
    """Collect the text edits that convert one parsed Python file."""

    def __init__(self, source: bytes) -> None:
        self.source = source
        starts = [0]
        for line in source.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        self.line_starts = starts
        self.edits: list[tuple[int, int, str]] = []
        self.warnings: list[str] = []
        # Local name -> new expression of a name bound by an old import.
        self.bare: dict[str, str] = {}
        # Local names bound to create_app of visualize_flow_fields.
        self.create_app: set[str] = set()
        # Local module alias -> old module.
        self.modules: dict[str, str] = {}
        # Module imports to replace once their uses are known.
        self.module_imports: list[tuple[ast.stmt, str, str]] = []
        # Module binding -> classes and kernels read through it.
        self.homes_used: dict[str, set[str]] = {}
        self.kernels_used: dict[str, set[str]] = {}

    # ----- positions ------------------------------------------------------------
    def _span(self, node: ast.AST) -> tuple[int, int]:
        # Statements, expressions and keywords all carry their positions.
        lineno: int = getattr(node, "lineno")  # noqa: B009
        end_lineno: int = getattr(node, "end_lineno")  # noqa: B009
        col_offset: int = getattr(node, "col_offset")  # noqa: B009
        end_col_offset: int = getattr(node, "end_col_offset")  # noqa: B009
        return (
            self.line_starts[lineno - 1] + col_offset,
            self.line_starts[end_lineno - 1] + end_col_offset,
        )

    def _text(self, node: ast.AST) -> str:
        start, end = self._span(node)
        return self.source[start:end].decode("utf-8")

    def _replace(self, node: ast.AST, text: str) -> None:
        self.edits.append((*self._span(node), text))

    def _replace_statement(self, node: ast.stmt, lines: list[str]) -> None:
        """Replace a statement by *lines*, each a statement of its own.

        The text before the statement on its line is its indent, or, after
        ``;`` or a compound statement's ``:``, other code; then the lines are
        joined with ``;``.
        """
        start = self.line_starts[node.lineno - 1]
        prefix = self.source[start : start + node.col_offset].decode("utf-8")
        if not lines:
            text = "pass" if prefix else ""
        elif prefix.strip():
            text = "; ".join(lines)
        else:
            text = f"\n{prefix}".join(lines)
        self._replace(node, text)

    # ----- imports --------------------------------------------------------------
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or not node.module:
            return
        prefix = "monai_physio."
        if node.module.startswith(prefix):
            module = node.module[len(prefix) :]
            if module in KERNEL_MODULES:
                self._import_from_old(node, module)
        elif node.module == "monai_physio":
            self._import_from_package(node)

    def _import_from_old(self, node: ast.ImportFrom, module: str) -> None:
        homes: list[str] = []
        kernels: list[str] = []
        for alias in node.names:
            local = alias.asname or alias.name
            if module == "visualize_flow_fields" and alias.name == "create_app":
                self.create_app.add(local)
                continue
            home, expression, kernel_module = _new_symbol(module, alias.name)
            if kernel_module is not None:
                kernels.append(
                    alias.name if alias.asname is None else f"{alias.name} as {local}"
                )
            elif "." in expression:
                homes.append(home)
                self.bare[local] = expression
            elif alias.asname is not None:
                homes.append(f"{home} as {local}")
            else:
                homes.append(home)
                if local != expression:
                    self.bare[local] = expression
        lines = []
        if homes:
            names = ", ".join(dict.fromkeys(homes))
            lines.append(f"from monai_physio import {names}")
        if kernels:
            new = KERNEL_MODULES[module]
            lines.append(f"from monai_physio.{new} import {', '.join(kernels)}")
        self._replace_statement(node, lines)

    def _import_from_package(self, node: ast.ImportFrom) -> None:
        modules = [alias for alias in node.names if alias.name in KERNEL_MODULES]
        if modules:
            if len(node.names) > 1:
                self.warnings.append(
                    f"line {node.lineno}: import the old blood-flow modules in a "
                    "statement of their own and run again"
                )
                return
            local = modules[0].asname or modules[0].name
            self.modules[local] = modules[0].name
            self.module_imports.append((node, local, modules[0].name))
            return
        names = []
        changed = False
        for alias in node.names:
            new = CLASS_RENAMES.get(alias.name, alias.name)
            changed |= new != alias.name
            if alias.asname is None:
                names.append(new)
                if new != alias.name:
                    self.bare[alias.name] = new
            else:
                names.append(f"{new} as {alias.asname}")
        if changed:
            self._replace(node, f"from monai_physio import {', '.join(names)}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            parts = alias.name.split(".")
            if not (
                len(parts) == 2
                and parts[0] == "monai_physio"
                and parts[1] in KERNEL_MODULES
            ):
                continue
            if len(node.names) > 1:
                self.warnings.append(
                    f"line {node.lineno}: import {alias.name} in a statement of "
                    "its own and run again"
                )
                return
            if alias.asname:
                self.modules[alias.asname] = parts[1]
            self.module_imports.append((node, alias.asname or alias.name, parts[1]))

    # ----- uses -----------------------------------------------------------------
    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        # Node positions inside f-strings are unreliable before Python 3.12.
        if any(
            isinstance(child, ast.Name) and child.id in self.bare
            for child in ast.walk(node)
        ):
            self.warnings.append(
                f"line {node.lineno}: an f-string reads a moved name; edit it"
            )

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.bare and isinstance(node.ctx, ast.Load):
            self._replace(node, self.bare[node.id])
        elif node.id in self.modules:
            self.warnings.append(
                f"line {node.lineno}: module {node.id} is used other than by "
                "reading its attributes; edit it"
            )
        elif node.id in self.create_app:
            self.warnings.append(
                f"line {node.lineno}: {node.id} is used other than as "
                f"{node.id}(viewer, ...); edit it"
            )

    def _module_of(self, node: ast.Attribute) -> tuple[Optional[str], str]:
        """Return the old module an attribute is read from and its binding.

        The binding is the module's local alias, or its dotted path.
        """
        value = node.value
        if isinstance(value, ast.Name) and value.id in self.modules:
            return self.modules[value.id], value.id
        if (
            isinstance(value, ast.Attribute)
            and isinstance(value.value, ast.Name)
            and value.value.id == "monai_physio"
            and value.attr in KERNEL_MODULES
        ):
            return value.attr, f"monai_physio.{value.attr}"
        return None, ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "monai_physio"
            and node.attr in KERNEL_MODULES
        ):
            self.warnings.append(
                f"line {node.lineno}: module monai_physio.{node.attr} is used "
                "other than by reading its attributes; edit it"
            )
            return
        module, binding = self._module_of(node)
        if module is None:
            self.generic_visit(node)
            return
        if not isinstance(node.ctx, ast.Load):
            self.warnings.append(
                f"line {node.lineno}: {binding}.{node.attr} is assigned or "
                "deleted; edit it"
            )
            return
        if module == "visualize_flow_fields" and node.attr == "create_app":
            self.warnings.append(
                f"line {node.lineno}: create_app is used without a viewer; edit it"
            )
            return
        dotted = binding.startswith("monai_physio.")
        home, expression, kernel_module = _new_symbol(module, node.attr)
        if kernel_module is not None:
            self.kernels_used.setdefault(binding, set()).add(node.attr)
            if dotted:
                self._replace(node, f"monai_physio.{kernel_module}.{node.attr}")
            return
        self.homes_used.setdefault(binding, set()).add(home)
        self._replace(node, f"monai_physio.{expression}" if dotted else expression)

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        named = isinstance(function, ast.Name) and function.id in self.create_app
        through_module = (
            isinstance(function, ast.Attribute)
            and function.attr == "create_app"
            and self._module_of(function)[0] == "visualize_flow_fields"
        )
        if (named or through_module) and node.args:
            arguments = [self._text(a) for a in node.args[1:]]
            arguments += [self._text(k) for k in node.keywords]
            viewer = self._text(node.args[0])
            self._replace(node, f"{viewer}.create_app({', '.join(arguments)})")
            return
        if named or through_module:
            self.warnings.append(
                f"line {node.lineno}: create_app is called without a "
                "positional viewer; edit it"
            )
            for keyword in node.keywords:
                self.visit(keyword)
            return
        self.generic_visit(node)

    # ----- result ---------------------------------------------------------------
    def finish(self) -> None:
        """Replace the module imports, now that their uses are known."""
        for node, local, module in self.module_imports:
            lines = []
            homes = sorted(self.homes_used.get(local, ()))
            if homes:
                lines.append(f"from monai_physio import {', '.join(homes)}")
            by_path = local == f"monai_physio.{module}"
            new = KERNEL_MODULES[module]
            if self.kernels_used.get(local):
                lines.append(
                    f"import monai_physio.{new}"
                    if by_path
                    else f"import monai_physio.{new} as {local}"
                )
            elif by_path:
                lines.append("import monai_physio")
            self._replace_statement(node, lines)


def _convert_python(text: str) -> tuple[str, list[str]]:
    """Return the converted Python source and warnings."""
    source = text.encode("utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return text, [f"does not parse ({error.msg}); only its text was converted"]
    converter = _Converter(source)
    converter.visit(tree)
    converter.finish()
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
    for name in sorted(bound & (set(converter.bare) | converter.create_app)):
        converter.warnings.append(
            f"{name} is also bound in this file (variable, parameter, function "
            "or class); its uses were rewritten, so check them"
        )
    result = bytearray()
    position = 0
    for start, end, replacement in sorted(set(converter.edits)):
        if start < position:
            continue  # inside an edit already made
        result += source[position:start] + replacement.encode("utf-8")
        position = end
    result += source[position:]
    return result.decode("utf-8"), converter.warnings


def _convert_text(text: str) -> str:
    """Rewrite dotted paths and class names left in the text."""
    for old, new in METHOD_PATHS.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    for (module, name), (_, expression) in SYMBOLS.items():
        text = re.sub(
            rf"\bmonai_physio\.{module}\.{name}\b", f"monai_physio.{expression}", text
        )
    for module, new in KERNEL_MODULES.items():
        text = re.sub(
            rf"\bmonai_physio\.{module}\.(?=[a-z_])", f"monai_physio.{new}.", text
        )
    for module, new in FILE_MODULES.items():
        text = re.sub(rf"\bmonai_physio\.{module}\b", f"monai_physio.{new}", text)
    for old, new in CLASS_RENAMES.items():
        text = re.sub(rf"\b{old}\b", new, text)
    return text


def convert_with_warnings(text: str, python: bool = True) -> tuple[str, list[str]]:
    """Return the converted *text* and warnings about code left for review.

    Args:
        text: Source of one file.
        python: Convert Python code through its syntax tree as well.
    """
    warnings: list[str] = []
    if python:
        text, warnings = _convert_python(text)
    return _convert_text(text), warnings


def convert(text: str, python: bool = True) -> str:
    """Return *text* with the blood-flow API of 2026.11.2 converted."""
    return convert_with_warnings(text, python)[0]


def main() -> None:
    """Convert or preview every file under the given paths."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true", help="rewrite the files")
    arguments = parser.parse_args()
    for root in arguments.paths:
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in files:
            if path.suffix not in _SUFFIXES or not path.is_file():
                continue
            original = path.read_text(encoding="utf-8")
            converted, warnings = convert_with_warnings(
                original, python=path.suffix == ".py"
            )
            for warning in warnings:
                print(f"warning: {path}: {warning}")
            if converted == original:
                continue
            if arguments.apply:
                path.write_text(converted, encoding="utf-8")
                print(f"converted: {path}")
            else:
                print(
                    "".join(
                        difflib.unified_diff(
                            original.splitlines(keepends=True),
                            converted.splitlines(keepends=True),
                            str(path),
                            str(path),
                        )
                    )
                )


if __name__ == "__main__":
    main()
