"""Public import smoke tests."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest


def test_public_api_exports_are_importable() -> None:
    """Every name in monai_physio.__all__ resolves from the package."""
    package = importlib.import_module("monai_physio")

    public_names = getattr(package, "__all__", None)
    assert isinstance(public_names, Sequence), (
        "monai_physio.__all__ should be a sequence of public export names"
    )
    assert public_names, "monai_physio.__all__ should not be empty"

    for name in public_names:
        assert hasattr(package, name), f"Missing public export: {name}"


@pytest.mark.parametrize("name", ["monai_physio", "monai_physio.view"])
def test_the_lists_of_a_lazy_package_agree(name: str) -> None:
    """The names that type checkers see are those found at run time and in __all__."""
    package = importlib.import_module(name)
    assert package.__file__ is not None
    tree = ast.parse(Path(package.__file__).read_text(encoding="utf-8"))
    (block,) = [
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
    ]
    seen = {
        alias.name: node.module
        for node in block.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert seen == package._MODULE_OF
    # monai_physio.view imports these at once.
    at_once = {"launch", "launch_command", "prepare"}
    assert set(package.__all__) - set(seen) <= at_once
    assert set(seen) <= set(package.__all__)
    assert set(package.__all__) <= set(dir(package))


def _run(code: str) -> str:
    """Output of a program run by a new Python that imports what this one does."""
    code = f"import sys; sys.path[:] = {sys.path!r}; {code}"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def test_importing_the_package_loads_no_large_library() -> None:
    heavy = ["ants", "itk", "monai", "newton", "pyvista", "scipy", "torch", "vtk"]
    heavy += ["vtkmodules", "warp"]
    code = f"import monai_physio; print([m for m in {heavy} if m in sys.modules])"
    assert _run(code) == "[]"


def test_modules_are_attributes_of_the_package() -> None:
    code = "import monai_physio as m; print(m.usd_schema.__name__, m.view.__name__)"
    assert _run(code) == "monai_physio.usd_schema monai_physio.view"


def test_an_unknown_name_is_an_attribute_error() -> None:
    package = importlib.import_module("monai_physio")
    with pytest.raises(AttributeError, match="no attribute 'NoSuchClass'"):
        package.NoSuchClass  # noqa: B018
    assert not hasattr(package, "_no_such_module")


def test_the_launch_function_stays_when_its_module_is_imported() -> None:
    code = (
        "import monai_physio.view, monai_physio.view.launch; "
        "from monai_physio.view import launch; "
        "print(launch is monai_physio.view.launch, launch.__name__, callable(launch))"
    )
    assert _run(code) == "True launch True"
