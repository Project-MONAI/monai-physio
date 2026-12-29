"""Load the parts of a package when they are first used.

Importing all of MONAI Physio takes many seconds, most of them for torch, ITK and
VTK, and most programs need only a part. So ``monai_physio`` and
``monai_physio.view`` list which module defines each of their public names, and
answer the first use of a name (PEP 562) with :func:`lazy_attribute`.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from importlib import import_module
from importlib.util import find_spec
from typing import Any


def lazy_attribute(package: str, module_of: Mapping[str, str], name: str) -> Any:
    """Import and return an attribute that a package does not have yet.

    The attribute is kept in the package, so this is called once for each.

    Args:
        package: Name of the package.
        module_of: Public name -> module of the package that defines it.
        name: A public name, or a module of the package.

    Raises:
        AttributeError: If the name is neither.
    """
    if name in module_of:
        value = getattr(import_module(f"{package}.{module_of[name]}"), name)
    elif not name.startswith("_") and find_spec(f"{package}.{name}") is not None:
        value = import_module(f"{package}.{name}")
    else:
        raise AttributeError(f"module {package!r} has no attribute {name!r}")
    setattr(sys.modules[package], name, value)
    return value
