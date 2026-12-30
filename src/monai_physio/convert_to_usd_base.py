"""What the converters that add one named prim to a USD file share.

:class:`ConvertImageToUSD` adds medical images and :class:`ConvertFieldsToUSD`
velocity and displacement fields, to a new file or to one that holds other things.
"""

from __future__ import annotations

import os
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Optional, Union

import itk
import numpy as np
from numpy.typing import NDArray
from pxr import Sdf, Usd, UsdGeom

from .convert_vtk_to_usd import valid_prim_name
from .monai_physio_base import MONAIPhysioBase
from .usd_schema import SCHEMA_VERSION, read_attributes, write_attributes


class ConvertToUSDBase(MONAIPhysioBase):
    """Write ``/World/<GROUP>/<name>`` into a USD file.

    Subclasses implement :meth:`check` and :meth:`_write`.
    """

    #: Name of the scope under ``/World`` that holds what the class writes.
    GROUP: ClassVar[str]
    #: LPS millimetres to the Y-up metres of the USD files.
    _LPS_MM_TO_USD: ClassVar[NDArray[np.float64]] = np.array(
        [[1e-3, 0, 0, 0], [0, 0, 1e-3, 0], [0, -1e-3, 0, 0], [0, 0, 0, 1]]
    )

    def __init__(self, name: str, log_level: int | str) -> None:
        """Name the prim.

        Args:
            name: Name in the scene.
            log_level: Logging level.

        Raises:
            ValueError: If the name has no character that USD allows.
        """
        super().__init__(class_name=self.__class__.__name__, log_level=log_level)
        self.name = valid_prim_name(name)
        if not self.name:
            raise ValueError(f"{name!r} has no character that a USD name can have")

    def check(self) -> None:
        """Raise an error if the inputs cannot be written, before anything is."""
        raise NotImplementedError

    def _write(self, stage: Usd.Stage) -> Usd.Prim:
        """Write the checked inputs into a stage and save it."""
        raise NotImplementedError

    @classmethod
    def _index_to_usd(cls, image: itk.Image) -> NDArray[np.float64]:
        """The matrix from voxel indices ``(i, j, k, 1)`` to the USD frame."""
        grid = np.eye(4)
        grid[:3, :3] = itk.array_from_matrix(image.GetDirection()) @ np.diag(
            np.asarray(image.GetSpacing())
        )
        # The first stored voxel, which in an extracted region is not at index 0.
        start = image.GetBufferedRegion().GetIndex()
        grid[:3, 3] = np.asarray(image.TransformIndexToPhysicalPoint(start))
        return np.asarray(cls._LPS_MM_TO_USD @ grid)

    def add_to_usd(self, usd_file: Union[str, Path]) -> str:
        """Add the prim to a USD file, which is created if it does not exist.

        One of the same name in the file is replaced. The file is then written
        anew, so that nothing of the replaced one stays in it, and takes the place
        of the old one when it is complete.

        Returns:
            The path of the file.
        """
        path = str(usd_file)
        self.check()
        if Path(path).exists():
            without = self._without(path)
            if without is None:
                self._write(Usd.Stage.Open(path))
                return path
            try:
                self._write(Usd.Stage.Open(without))
            except BaseException as error:
                # The frames of the error keep the stage, and so the file, open.
                traceback.clear_frames(error.__traceback__)
                os.remove(without)
                raise
            os.replace(without, path)
            return path
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        # One time code per second, unless the caller sets another rate.
        stage.SetTimeCodesPerSecond(1.0)
        self._write(stage)
        return path

    def _without(self, path: str) -> Optional[str]:
        """Write a copy of a file without its prim of this name, if it has one."""
        # Not the layer that others in this process may have open.
        layer = Sdf.Layer.OpenAsAnonymous(path)
        group = layer.GetPrimAtPath(f"/World/{self.GROUP}")
        if not group or self.name not in group.nameChildren:
            return None
        del group.nameChildren[self.name]
        # A saved layer keeps the space of what was removed; an exported one does not.
        copy = f"{path}.tmp{Path(path).suffix}"
        layer.Export(copy)
        return copy

    def write(self, stage: Usd.Stage) -> Usd.Prim:
        """Add the prim to a stage as ``/World/<GROUP>/<name>`` and save it.

        It replaces one of the same name, whose data stay in the file, unused;
        :meth:`add_to_usd` removes them.

        Returns:
            The prim.
        """
        self.check()
        return self._write(stage)

    def _clear_place(self, stage: Usd.Stage) -> str:
        """Prepare a stage for the prim, without one of this name.

        Returns:
            The path of the prim.
        """
        if (
            UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.y
            or UsdGeom.GetStageMetersPerUnit(stage) != 1.0
        ):
            raise ValueError("The stage must be in metres with Y up")
        world = stage.DefinePrim("/World", "Xform")
        if "schema_version" not in read_attributes(world, "PhysioSceneAPI"):
            write_attributes(
                world, "PhysioSceneAPI", {"schema_version": SCHEMA_VERSION}
            )
        stage.DefinePrim(f"/World/{self.GROUP}", "Scope")
        path = f"/World/{self.GROUP}/{self.name}"
        stage.RemovePrim(path)
        return path

    @staticmethod
    def _extend_time_range(stage: Usd.Stage, codes: Sequence[float]) -> None:
        """Make the time range of a stage include these time codes."""
        spanned: list[Any] = list(codes)
        if stage.HasAuthoredTimeCodeRange():
            spanned += [stage.GetStartTimeCode(), stage.GetEndTimeCode()]
        stage.SetStartTimeCode(min(spanned))
        stage.SetEndTimeCode(max(spanned))
