"""Write 3D and 4D medical images into OpenUSD files.

OpenUSD has no prim for a medical image, so :class:`ConvertImageToUSD` writes one
as an ``Xform`` that carries the attributes of
:mod:`monai_physio.usd_schema`: the voxels, unchanged and whole, their place in
the patient, a list of acquisition details named after the DICOM keywords, and
the slices and intensity window shown first. ``monai-physio-view`` shows them;
see :class:`monai_physio.view.VisualizeImageUSD`.
"""

from __future__ import annotations

import logging
import os
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Optional, Union

import itk
import numpy as np
from numpy.typing import NDArray
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from .convert_vtk_to_usd import sanitize_primvar_name
from .monai_physio_base import MONAIPhysioBase
from .usd_schema import SCHEMA_VERSION, SCHEMAS, read_attributes, write_attributes


class ConvertImageToUSD(MONAIPhysioBase):
    """Write one 3D image, or one 4D image given as its phases, into a USD file.

    The voxels are stored losslessly. Binary USD files compress arrays of whole
    numbers themselves, to about half the size of 16-bit voxels for a CT. Whole
    numbers must fit 32 bits with a sign.

    Only the acquisition details of :attr:`DICOM_TAGS` are ever copied from an
    image. They leave out names, identifiers, dates and UIDs. The series
    description is free text that a site may have put anything in, and voxels can
    show a face, so a file is **not** anonymous.

    Example:
        >>> convert = ConvertImageToUSD("chest_ct", ["chest.mha"])
        >>> convert.set_quantity("attenuation", "[hnsf'U]")
        >>> convert.set_display(planes=("coronal",), window=(40.0, 400.0))
        >>> convert.add_to_usd("aorta_flow.usd")
    """

    #: DICOM tag -> attribute of ``PhysioDicomAPI`` it is copied to.
    DICOM_TAGS: ClassVar[Mapping[str, str]] = {
        "0008|0060": "modality",
        "0008|103e": "series_description",
        "0018|0015": "body_part_examined",
        "0018|5100": "patient_position",
        "0008|0070": "manufacturer",
        "0008|1090": "manufacturer_model_name",
        "0018|0050": "slice_thickness_mm",
        "0018|0088": "spacing_between_slices_mm",
        "0018|0060": "kvp_kv",
        "0018|1151": "xray_tube_current_ma",
        "0018|1150": "exposure_time_ms",
        "0018|1210": "convolution_kernel",
        "0018|1120": "gantry_detector_tilt_deg",
        "0018|1100": "reconstruction_diameter_mm",
        "0018|0087": "magnetic_field_strength_t",
        "0018|0080": "repetition_time_ms",
        "0018|0081": "echo_time_ms",
        "0018|1314": "flip_angle_deg",
        "0018|1060": "trigger_time_ms",
        "0020|9241": "nominal_percentage_of_cardiac_phase",
        "0028|1050": "window_center",
        "0028|1051": "window_width",
    }
    #: Details that differ between the phases of a gated image.
    _PHASE_DETAILS = ("trigger_time_ms", "nominal_percentage_of_cardiac_phase")
    #: Orientations of the slices that a viewer shows.
    PLANES = ("axial", "coronal", "sagittal")
    #: LPS millimetres to the Y-up metres of the USD files.
    _LPS_MM_TO_USD: ClassVar[NDArray[np.float64]] = np.array(
        [[1e-3, 0, 0, 0], [0, 0, 1e-3, 0], [0, -1e-3, 0, 0], [0, 0, 0, 1]]
    )

    def __init__(
        self,
        name: str,
        images: Sequence[Union[itk.Image, str, Path]],
        times_s: Optional[Sequence[float]] = None,
        log_level: int | str = logging.INFO,
    ) -> None:
        """Name the image and its phases.

        Args:
            name: Name of the image in the scene.
            images: One scalar 3D image, or image file, per phase; a 3D image is
                one phase, which is shown at all times. The phases share one
                grid. A file is read when it is written, so the phases need not
                fit in memory together.
            times_s: Time of each phase on the clock of the USD file; needed for
                more than one phase. See :meth:`phase_times`.
            log_level: Logging level.
        """
        super().__init__(class_name=self.__class__.__name__, log_level=log_level)
        if not images:
            raise ValueError("At least one image is required")
        if times_s is None and len(images) > 1:
            raise ValueError("A 4D image needs the time of each phase")
        if times_s is not None and len(times_s) != len(images):
            raise ValueError(f"{len(images)} images but {len(times_s)} times")
        if times_s is not None and len(set(times_s)) != len(times_s):
            raise ValueError("The phases need different times")
        self.name = sanitize_primvar_name(name)
        self.images = list(images)
        self.times_s = None if times_s is None else [float(t) for t in times_s]
        self.phase_percent: Optional[list[float]] = None
        self.source_times_s: Optional[list[float]] = None
        self.quantity: dict[str, Any] = {"role": "intensity"}
        self.details: dict[str, Any] = {}
        self.display: dict[str, Any] = {}

    @staticmethod
    def phase_times(
        phase_percent: Sequence[float],
        cycle_period_s: float,
        phase_at_zero_percent: float = 0.0,
    ) -> list[float]:
        """Return when each phase of a gated image is shown.

        The phases of a cardiac image are fitted to the beat of a simulation in
        the same file by giving the beat's period and starting phase.

        Args:
            phase_percent: Position of each phase in the cycle.
            cycle_period_s: Duration of the cycle on the clock of the USD file.
            phase_at_zero_percent: Position in the cycle at time 0.
        """
        phases = (np.asarray(phase_percent) - phase_at_zero_percent) % 100.0
        return [float(t) for t in phases / 100.0 * cycle_period_s]

    def set_phases(
        self,
        phase_percent: Optional[Sequence[float]] = None,
        source_times_s: Optional[Sequence[float]] = None,
    ) -> None:
        """Record the position of each phase in its cycle, and its original time.

        Args:
            phase_percent: Position of each phase in the cycle.
            source_times_s: Time of each phase in the acquisition, when
                ``times_s`` differ from it.
        """
        for values in (phase_percent, source_times_s):
            if values is not None and len(values) != len(self.images):
                raise ValueError(f"{len(self.images)} phases but {len(values)} values")
        self.phase_percent = None if phase_percent is None else list(phase_percent)
        self.source_times_s = None if source_times_s is None else list(source_times_s)

    def set_quantity(self, quantity: str, unit: str, role: str = "intensity") -> None:
        """Say what the voxels measure.

        Args:
            quantity: For example ``"attenuation"``.
            unit: UCUM code; ``"[hnsf'U]"`` is Hounsfield units.
            role: ``"intensity"`` or ``"labelmap"``.
        """
        if role not in ("intensity", "labelmap"):
            raise ValueError("role must be intensity or labelmap")
        self.quantity = {"quantity": quantity, "unit": unit, "role": role}

    def set_dicom_details(self, details: Mapping[str, Any]) -> None:
        """Give acquisition details, which take precedence over those of the image.

        Args:
            details: Values by the names of ``PhysioDicomAPI`` in
                :data:`monai_physio.usd_schema.SCHEMAS`; others are refused.
        """
        unknown = set(details).difference(SCHEMAS["PhysioDicomAPI"])
        if unknown:
            raise ValueError(f"Not a recorded detail: {', '.join(sorted(unknown))}")
        self.details = dict(details)

    def set_display(
        self,
        planes: Sequence[str] = ("coronal",),
        positions_mm: Optional[Mapping[str, float]] = None,
        window: Optional[tuple[float, float]] = None,
    ) -> None:
        """Choose the slices and the intensity window that are shown first.

        Args:
            planes: Slices shown, of :attr:`PLANES`; none hides the image.
            positions_mm: Position of slices by plane, as the LPS coordinate
                [mm] across them; the center of the image when omitted.
            window: Center and width, in the unit of the voxels. When omitted,
                those of the DICOM details, else the viewer chooses.
        """
        positions = dict(positions_mm or {})
        unknown = {*planes, *positions}.difference(self.PLANES)
        if unknown:
            raise ValueError(f"Not one of {self.PLANES}: {', '.join(sorted(unknown))}")
        self.display = {"planes": Vt.TokenArray(list(planes))}
        self.display.update({f"{p}_mm": float(at) for p, at in positions.items()})
        if window is not None:
            if window[1] <= 0:
                raise ValueError("The width of the window must be positive")
            self.display["window_center"] = float(window[0])
            self.display["window_width"] = float(window[1])

    @classmethod
    def read_dicom_details(cls, dicom_file: Union[str, Path]) -> dict[str, Any]:
        """Return the recorded details of one DICOM file, for a converted image."""
        reader = itk.GDCMImageIO.New(FileName=str(dicom_file))
        reader.ReadImageInformation()
        return cls._image_details(reader)

    @classmethod
    def _image_details(cls, image: Any) -> dict[str, Any]:
        """The recorded details in the metadata of an ITK image or reader."""
        metadata = image.GetMetaDataDictionary()
        # ITK passes bytes that are not UTF-8 on as surrogates. Other character sets
        # than Latin-1 lose their letters, since USD holds only valid text.
        character_set = "0008|0005"
        is_latin_1 = metadata.HasKey(character_set) and str(
            metadata[character_set]
        ).strip().endswith("IR 100")
        details: dict[str, Any] = {}
        for tag, name in cls.DICOM_TAGS.items():
            if not metadata.HasKey(tag):
                continue
            # The first of several values, as a file may offer several windows.
            text = str(metadata[tag]).split("\\")[0].strip(" \0")
            encoded = text.encode("utf-8", "surrogateescape")
            try:
                text = encoded.decode("utf-8")
            except UnicodeDecodeError:
                text = encoded.decode("latin-1" if is_latin_1 else "utf-8", "replace")
            if not text:
                continue
            if SCHEMAS["PhysioDicomAPI"][name] == Sdf.ValueTypeNames.Double:
                try:
                    details[name] = float(text)
                except ValueError:
                    continue
            else:
                details[name] = text
        return details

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
        """Add the image to a USD file, which is created if it does not exist.

        An image of the same name in the file is replaced. The file is then written
        anew, so that nothing of the replaced image stays in it, and takes the place
        of the old one when it is complete.

        Returns:
            The path of the file.
        """
        path = str(usd_file)
        self._check_phases()
        if Path(path).exists():
            without = self._without_image(path)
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

    def _without_image(self, path: str) -> Optional[str]:
        """Write a copy of a file without its image of this name, if it has one."""
        # Not the layer that others in this process may have open.
        layer = Sdf.Layer.OpenAsAnonymous(path)
        images = layer.GetPrimAtPath("/World/Images")
        if not images or self.name not in images.nameChildren:
            return None
        del images.nameChildren[self.name]
        # A saved layer keeps the space of what was removed; an exported one does not.
        copy = f"{path}.tmp{Path(path).suffix}"
        layer.Export(copy)
        return copy

    @staticmethod
    def _read(source: Union[itk.Image, str, Path]) -> Any:
        """Return an image, read from its file if need be."""
        return itk.imread(str(source)) if isinstance(source, (str, Path)) else source

    def _check_phases(self) -> None:
        """Read every phase once, so that a wrong one is found before writing.

        Raises:
            ValueError: If a phase is not a scalar 3D image of a supported type, or
                the phases differ in grid or type.
        """
        first: Optional[tuple[Any, Any, NDArray[np.float64]]] = None
        for source in self.images:
            image = self._read(source)
            voxels = itk.array_view_from_image(image)
            if voxels.ndim != 3:
                raise ValueError("Each phase must be a scalar 3D image")
            kind = voxels.dtype
            if kind.kind != "f" and not np.can_cast(kind, np.int32):
                raise ValueError(f"Voxels of type {kind} do not fit 32-bit")
            grid = self._index_to_usd(image)
            if first is None:
                first = voxels.shape, kind, grid
            elif voxels.shape != first[0] or not np.allclose(grid, first[2]):
                raise ValueError("The phases of the image have different grids")
            elif kind != first[1]:
                raise ValueError("The phases of the image have different types")

    def write(self, stage: Usd.Stage) -> Usd.Prim:
        """Add the image to a stage as ``/World/Images/<name>`` and save it.

        It replaces an image of the same name, whose voxels stay in the file,
        unused; :meth:`add_to_usd` removes them.

        Returns:
            The prim of the image.
        """
        self._check_phases()
        return self._write(stage)

    def _write(self, stage: Usd.Stage) -> Usd.Prim:
        """Write the checked phases."""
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
        stage.DefinePrim("/World/Images", "Scope")
        path = f"/World/Images/{self.name}"
        stage.RemovePrim(path)
        xform = UsdGeom.Xform.Define(stage, path)
        prim = xform.GetPrim()
        rate = stage.GetTimeCodesPerSecond()
        # The image is where the patient is, wherever the scene moves its children.
        to_parent = (
            UsdGeom.XformCache(Usd.TimeCode.EarliestTime())
            .GetParentToWorldTransform(prim)
            .GetInverse()
        )
        for index, source in enumerate(self.images):
            image = self._read(source)
            voxels = itk.array_view_from_image(image)
            if index == 0:
                # USD multiplies row vectors, so its matrix is the transpose.
                grid = self._index_to_usd(image)
                xform.AddTransformOp().Set(Gf.Matrix4d(grid.T.tolist()) * to_parent)
                self._write_constant(prim, image, voxels)
            time = None if self.times_s is None else self.times_s[index] * rate
            self._write_phase(prim, index, voxels, time)
            details = {**self._image_details(image), **self.details}
            gating = {k: details[k] for k in self._PHASE_DETAILS if k in details}
            if gating:
                write_attributes(prim, "PhysioDicomAPI", gating, time=time)
            # Phase by phase, so that only one is in memory.
            stage.Save()
        if self.times_s is not None:
            codes = [time_s * rate for time_s in self.times_s]
            if stage.HasAuthoredTimeCodeRange():
                codes += [stage.GetStartTimeCode(), stage.GetEndTimeCode()]
            stage.SetStartTimeCode(min(codes))
            stage.SetEndTimeCode(max(codes))
            stage.Save()
        self.log_info("Wrote %d phase(s) of %s", len(self.images), self.name)
        return prim

    def _write_constant(self, prim: Usd.Prim, image: Any, voxels: Any) -> None:
        """Write what is the same for every phase."""
        size = voxels.shape
        write_attributes(
            prim,
            "PhysioImageAPI",
            {
                **self.quantity,
                "dimensions": Gf.Vec3i(size[2], size[1], size[0]),
                "voxel_type": str(voxels.dtype),
            },
        )
        details = {**self._image_details(image), **self.details}
        constant = {k: v for k, v in details.items() if k not in self._PHASE_DETAILS}
        if constant:
            write_attributes(prim, "PhysioDicomAPI", constant)
        display: dict[str, Any] = {
            name: details[name]
            for name in ("window_center", "window_width")
            if details.get("window_width", 0.0) > 0 and name in details
        }
        display.update(self.display)
        if display:
            write_attributes(prim, "PhysioImageDisplayAPI", display)

    def _write_phase(
        self, prim: Usd.Prim, index: int, voxels: Any, time: Optional[float]
    ) -> None:
        """Write the voxels of a phase, and its place in the cycle."""
        values: dict[str, Any] = {}
        flat = np.ascontiguousarray(voxels).ravel()
        if flat.dtype == np.float64:
            values["voxels_double"] = Vt.DoubleArray.FromNumpy(flat)
        elif flat.dtype.kind == "f":
            values["voxels_float"] = Vt.FloatArray.FromNumpy(flat.astype(np.float32))
        else:
            values["voxels"] = Vt.IntArray.FromNumpy(flat.astype(np.int32))
        if self.phase_percent is not None:
            values["phase_percent"] = float(self.phase_percent[index])
        if self.source_times_s is not None:
            values["source_time_s"] = float(self.source_times_s[index])
        write_attributes(prim, "PhysioImageAPI", values, time=time)
