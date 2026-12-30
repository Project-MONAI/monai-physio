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
from typing import Any, Optional, Union

import numpy as np
from pxr import Sdf, Usd, UsdUtils

from ..monai_physio_base import MONAIPhysioBase
from ..usd_schema import read_attributes
from .visualize_base import Camera, VisualizeBase
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_image_usd import VisualizeImageUSD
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
        #: How the file asks to be shown first, by the names of ``PhysioViewAPI``;
        #: read by :meth:`layers`.
        self.first_view: dict[str, Any] = {}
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

        A file with sublayers, references or payloads is copied with the
        files it refers to, so the stage that is shown never changes.
        """
        layer = Sdf.Layer.FindOrOpen(str(self.path))
        if layer is None:
            raise ValueError(f"Cannot open USD stage: {self.path}")
        composed = bool(layer.GetCompositionAssetDependencies())
        del layer
        # Copies that no visualizer has open any more; a failure leaves them
        # for close().
        for old in Path(self._folder.name).iterdir():
            shutil.rmtree(old, ignore_errors=True)
        self._copies += 1
        folder = Path(self._folder.name) / str(self._copies)
        if not composed:
            folder.mkdir()
            return Path(shutil.copy2(self.path, folder / self.path.name))
        if not UsdUtils.LocalizeAsset(Sdf.AssetPath(str(self.path)), str(folder)):
            raise ValueError(f"Cannot copy USD stage: {self.path}")
        return folder / self.path.name

    def layers(self, *, loop: bool = True) -> list[VisualizeBase]:
        """Open the file as it is now.

        Returns:
            A :class:`VisualizeUSD` of its surfaces, if it has any, a
            :class:`VisualizeFlowUSD` for each tetrahedral mesh or grid with a
            velocity or displacement and a :class:`VisualizeImageUSD` for each image.
            A field that cannot be shown is left out, with a warning.

        Raises:
            ValueError: If the file has none of these.
        """
        # Before copying, so that a change during the copy is noticed.
        stamp = self._seen = self._stamp()
        copy = self._snapshot()
        stage = Usd.Stage.Open(str(copy))
        images = VisualizeImageUSD.image_prims(copy)
        flows: list[VisualizeFlowUSD] = []
        for prim_path in VisualizeFlowUSD.flow_prims(copy):
            try:
                flows.append(VisualizeFlowUSD(copy, prim_path, loop=loop))
            except ValueError as error:
                self.log_warning("Not shown: %s", error)
        layers: list[VisualizeBase] = []
        if VisualizeUSD.drawn_prims(stage) or not (images or flows):
            layers.append(VisualizeUSD(copy, loop=loop))
        elif flows and not images:
            # Nothing else in the file offers a view.
            lower, upper = zip(*(flow.bounds() for flow in flows))
            flows[0].cameras["front"] = Camera.framing(
                np.min(lower, axis=0), np.max(upper, axis=0)
            )
        layers += flows
        for prim_path in images:
            layers.append(VisualizeImageUSD(copy, prim_path, loop=loop))
        world = stage.GetDefaultPrim() or stage.GetPrimAtPath("/World")
        self.first_view = read_attributes(world, "PhysioViewAPI") if world else {}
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
