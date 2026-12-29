"""Read the files of the viewer's packages before they are imported.

After a restart nothing is in the file cache of the operating system, and a virus
scanner checks each file when it is first opened. An import loads a thousand small
files one after another, which then takes many seconds. :func:`read_ahead` reads
them several at a time, so that an import finds them in memory. It does so in a
process of its own, as threads of the viewer would hold up its imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from importlib.util import find_spec
from typing import Optional

#: Folders of a package that importing it does not need.
_SKIPPED = ("tests", "examples")
_THREADS = 16


@contextmanager
def read_ahead(
    packages: Sequence[str],
) -> Iterator[Optional[subprocess.Popen[bytes]]]:
    """Read the files of some packages during a ``with`` block.

    Args:
        packages: Names of top-level packages, first needed first; one that is not
            installed is left out.

    Yields:
        The process that reads them, which ends by itself or with the block; ``None``
        if it cannot be started, as everything works without it, only slower.
    """
    folders = [
        folder
        for spec in map(find_spec, packages)
        if spec is not None
        for folder in spec.submodule_search_locations or []
    ]
    reader = None
    # A program that embeds Python may not know its executable.
    if sys.executable:
        with suppress(OSError):
            reader = subprocess.Popen(
                [sys.executable, __file__, *folders],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    try:
        yield reader
    finally:
        if reader is not None:
            reader.terminate()
            reader.wait()


def _files(folders: Sequence[str]) -> Iterator[str]:
    for folder in folders:
        for parent, children, names in os.walk(folder):
            children[:] = [name for name in children if name not in _SKIPPED]
            yield from (os.path.join(parent, name) for name in names)


def _read(path: str) -> None:
    with open(path, "rb", buffering=0) as file:
        while file.read(1 << 20):
            pass


if __name__ == "__main__":
    with ThreadPoolExecutor(_THREADS) as pool:
        for path in _files(sys.argv[1:]):
            pool.submit(_read, path)
