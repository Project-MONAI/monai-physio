"""A USD file that a viewer shows, and reloads when the file is rewritten.

USD maps an open binary file into memory, and on Windows a mapped file cannot
be overwritten. So the viewer opens a private copy, which leaves the file free
for the program that wrote it to write it again, and :class:`ProcessUSDSource`
reports when it has.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional, Union

from pxr import Sdf, Usd

from ..monai_physio_base import MONAIPhysioBase
from .visualize_base import VisualizeBase
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_usd import VisualizeUSD


class ProcessUSDSource(MONAIPhysioBase):
    """Make the visualizers of a USD file, and notice when the file changes."""

    #: Seconds between looks at the file; a changed file is reloaded once it
    #: is the same at two looks in a row, so a file being written is left alone.
    POLL_S = 0.5

    def __init__(self, path: Union[str, Path]) -> None:
        """Name the file.

        Args:
            path: A ``.usd``, ``.usda`` or ``.usdc`` file.
        """
        super().__init__(class_name=self.__class__.__name__)
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.path = Path(path)
        self._folder = tempfile.TemporaryDirectory(
            prefix="monai_physio_view_", ignore_cleanup_errors=True
        )
        self._copies = 0
        self._loaded: Optional[tuple[int, int]] = None
        self._seen: Optional[tuple[int, int]] = None
        self._looked_s = 0.0

    def _stamp(self) -> Optional[tuple[int, int]]:
        """Modification time and size of the file, or ``None`` while it is absent."""
        try:
            status = self.path.stat()
        except OSError:
            return None
        return status.st_mtime_ns, status.st_size

    def _snapshot(self) -> Path:
        """Copy the file to a folder of this object and return the copy.

        A file with sublayers, references or payloads is returned itself,
        because those are relative to where it is; it stays open in place.
        """
        layer = Sdf.Layer.FindOrOpen(str(self.path))
        if layer is None:
            raise ValueError(f"Cannot open USD stage: {self.path}")
        if layer.GetCompositionAssetDependencies():
            # USD keeps the layers of the shown stage open: read them again,
            # whatever their modification times say.
            Sdf.Layer.ReloadLayers(set(Usd.Stage.Open(layer).GetUsedLayers()), True)
            return self.path
        del layer
        # Copies that no visualizer has open any more; a failure leaves them
        # for close().
        for old in Path(self._folder.name).iterdir():
            shutil.rmtree(old, ignore_errors=True)
        self._copies += 1
        folder = Path(self._folder.name) / str(self._copies)
        folder.mkdir()
        return Path(shutil.copy2(self.path, folder / self.path.name))

    def layers(self, *, loop: bool = True) -> list[VisualizeBase]:
        """Open the file as it is now.

        Returns:
            A :class:`VisualizeUSD` of its surfaces, then a
            :class:`VisualizeFlowUSD` for each tetrahedral mesh with a velocity.
        """
        # Before copying, so that a change during the copy is noticed.
        stamp = self._seen = self._stamp()
        copy = self._snapshot()
        layers: list[VisualizeBase] = [VisualizeUSD(copy, loop=loop)]
        for prim_path in VisualizeFlowUSD.flow_prims(copy):
            layers.append(VisualizeFlowUSD(copy, prim_path, loop=loop))
        # Only now, so that a file that could not be read is tried again.
        self._loaded = stamp
        return layers

    def changed(self) -> bool:
        """Whether the file was rewritten since :meth:`layers` and is complete.

        The file is looked at every ``POLL_S`` seconds at most.
        """
        now = time.perf_counter()
        if now - self._looked_s < self.POLL_S:
            return False
        self._looked_s = now
        stamp = self._stamp()
        settled = stamp is not None and stamp == self._seen
        self._seen = stamp
        return settled and stamp != self._loaded

    def close(self) -> None:
        """Delete the copies; call after the visualizers are discarded."""
        self._folder.cleanup()
