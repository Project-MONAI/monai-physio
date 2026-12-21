"""Pure-PyTorch stand-in for the one ``torch_scatter`` call PhysicsNeMo makes.

PhysicsNeMo's MeshGraphNet aggregates edge features with
``torch_scatter.scatter(efeat, dst, dim=0, dim_size=N, reduce="sum"|"mean")``.
``torch-scatter`` is a compiled extension with no prebuilt wheel for CUDA 13, and
monai-physio does not build wheels, so :func:`install_torch_scatter_compat`
provides that function from ``torch.index_add`` instead.

PhysicsNeMo decides whether ``torch_scatter`` is available with
``importlib.metadata`` (it must report a distribution named ``torch-scatter``)
and then ``import torch_scatter``. A bare ``sys.modules`` entry therefore does
not suffice. The installer registers both: the module, and a
``importlib.metadata`` finder on ``sys.meta_path`` that reports the distribution
from memory. This is in-process only, writes nothing to ``site-packages`` and is
undone by :func:`uninstall_torch_scatter_compat`.

A real, importable ``torch_scatter`` is always preferred and left untouched.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import types
from collections.abc import Iterable
from importlib import metadata
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_MODULE_NAME = "torch_scatter"
_DIST_NAME = "torch-scatter"
# A local-version label marks the distribution as this stand-in, not a real wheel.
_DIST_VERSION = "0+monai_physio.compat"


def scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    dim_size: int | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    """Reduce ``src`` rows into ``dim_size`` segments chosen by ``index``.

    Matches ``torch_scatter.scatter`` for a 1-D ``index`` and
    ``reduce`` in ``"sum"``, ``"add"`` or ``"mean"`` on floating-point ``src``:
    ``out[i] = reduce(src[index == i])`` along ``dim``; segments no index
    selects are zero. Differentiable w.r.t. ``src`` and runs on ``src``'s device.

    Args:
        src: Values to reduce.
        index: 1-D integer tensor with one segment id per slice of ``src`` along
            ``dim``.
        dim: Dimension of ``src`` to reduce.
        dim_size: Number of output segments. Defaults to ``index.max() + 1``
            (0 for an empty ``index``), which synchronizes a CUDA device.
        reduce: ``"sum"`` (or its alias ``"add"``) or ``"mean"``.

    Returns:
        A tensor shaped like ``src`` with ``dim`` resized to ``dim_size``.

    Raises:
        ValueError: ``reduce`` is unsupported, ``index`` is not 1-D, or its
            length differs from ``src.size(dim)``.
    """
    import torch

    if reduce not in ("sum", "add", "mean"):
        raise ValueError(f"reduce must be 'sum', 'add' or 'mean', got {reduce!r}")
    if index.dim() != 1:
        raise ValueError(f"index must be 1-D, got {index.dim()} dimensions")
    dim = dim % src.dim()
    if index.numel() != src.size(dim):
        raise ValueError(
            f"index has {index.numel()} entries but src.size({dim}) is {src.size(dim)}"
        )
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0

    shape = list(src.shape)
    shape[dim] = dim_size
    total = src.new_zeros(shape).index_add(dim, index, src)
    if reduce != "mean":
        return total

    counts = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
    counts = counts.index_add(0, index, torch.ones_like(index, dtype=src.dtype))
    view = [1] * src.dim()
    view[dim] = dim_size
    return total / counts.clamp(min=1).view(view)


class _CompatDistribution(metadata.Distribution):
    """An in-memory ``torch-scatter`` distribution with no files."""

    def read_text(self, filename: str) -> str | None:
        if filename == "METADATA":
            return (
                f"Metadata-Version: 2.1\nName: {_DIST_NAME}\nVersion: {_DIST_VERSION}\n"
            )
        return None

    def locate_file(self, path: str | os.PathLike[str]) -> Path:
        return Path(path)


class _CompatFinder(MetaPathFinder):
    """Report the stand-in distribution to ``importlib.metadata``.

    It never finds modules; ``importlib.metadata`` only calls
    ``find_distributions`` on ``sys.meta_path`` entries that define it.
    """

    def find_spec(self, *_args: object, **_kwargs: object) -> None:
        return None

    def find_distributions(
        self, context: metadata.DistributionFinder.Context | None = None
    ) -> Iterable[metadata.Distribution]:
        name = None if context is None else context.name
        if name is None or re.sub(r"[-_.]+", "-", name).lower() == _DIST_NAME:
            yield _CompatDistribution()


def _is_compat_installed() -> bool:
    module = sys.modules.get(_MODULE_NAME)
    return bool(getattr(module, "__monai_physio_compat__", False))


def install_torch_scatter_compat() -> bool:
    """Make ``import torch_scatter`` work without the compiled extension.

    A real ``torch_scatter`` that imports is used as is. Otherwise (not
    installed, or built for a different torch so that import fails) the
    pure-PyTorch :func:`scatter` is registered as ``torch_scatter`` together
    with the ``torch-scatter`` distribution metadata PhysicsNeMo checks. Call
    before importing ``physicsnemo``, which reads both at import time.

    Returns:
        ``True`` when the stand-in is active, ``False`` when a real
        ``torch_scatter`` is.
    """
    if _is_compat_installed():
        return True
    try:
        importlib.import_module(_MODULE_NAME)
    except (ImportError, OSError):
        pass
    else:
        return False

    module = types.ModuleType(_MODULE_NAME)
    module.__doc__ = "Pure-PyTorch stand-in installed by monai_physio."
    module.__version__ = _DIST_VERSION  # type: ignore[attr-defined]
    module.__monai_physio_compat__ = True  # type: ignore[attr-defined]
    module.scatter = scatter  # type: ignore[attr-defined]
    sys.modules[_MODULE_NAME] = module
    sys.meta_path.append(_CompatFinder())
    return True


def uninstall_torch_scatter_compat() -> None:
    """Remove the stand-in installed by :func:`install_torch_scatter_compat`."""
    if _is_compat_installed():
        del sys.modules[_MODULE_NAME]
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _CompatFinder)]
