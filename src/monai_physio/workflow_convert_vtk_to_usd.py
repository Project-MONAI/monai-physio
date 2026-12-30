"""
VTK to USD conversion workflow and batch runner.

Implements the pipeline from the Convert_VTK_To_USD experiment notebooks:
take one or more meshes, optionally split by connectivity or cell type,
convert to USD, then apply a chosen appearance (solid color, anatomic material,
or colormap from a primvar with auto or specified intensity range).
Velocity and displacement fields on images and tetrahedra are kept as fields.
"""

import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import compress, pairwise
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
import pyvista as pv
import vtk

from .convert_fields_to_usd import ConvertFieldsToUSD
from .convert_vtk_to_usd import ConvertVTKToUSD, valid_prim_name
from .monai_physio_base import MONAIPhysioBase
from .process_usd import ProcessUSD
from .process_usd_anatomy import ProcessUSDAnatomy
from .segment_anatomy_base import SegmentAnatomyBase

AppearanceKind = Literal["solid", "anatomy", "colormap"]


class WorkflowConvertVTKToUSD(MONAIPhysioBase):
    """
    Workflow to convert one or more meshes to USD with configurable
    splitting and appearance (solid color, anatomic material, or colormap).

    A velocity or displacement on an image, or on a mesh of tetrahedra, is also
    written as a field, from which a viewer draws arrows, streamlines or
    particles; see :meth:`set_export_fields`.
    """

    def __init__(
        self,
        segmenter: Optional[SegmentAnatomyBase] = None,
        log_level: int | str = logging.INFO,
    ) -> None:
        """
        Initialize the VTK-to-USD workflow.

        The meshes, project name and output directory are given to
        :meth:`process`; splitting and appearance have ``set_*`` methods.

        Args:
            segmenter: Segmenter whose taxonomy groups the labels of
                :meth:`set_label_names` (or of the meshes' per-cell label
                array) by anatomy type. Also selects each structure's material
                when the appearance is "anatomy", through
                :meth:`ProcessUSDAnatomy.enhance_meshes`, which falls back to the
                containing group for a structure with no material of its own.
            log_level: Logging level.
        """
        super().__init__(class_name=self.__class__.__name__, log_level=log_level)
        self.segmenter = segmenter

        # Settings; each has a set_* method.
        self.separate_by_connectivity = True
        self.separate_by_cell_type = False
        self.frames_per_second = 60.0
        self.extract_surface = True
        self.static_merge = False
        self.export_fields = True
        self.field: Optional[tuple[str, str, float]] = None
        self.appearance: AppearanceKind = "solid"
        self.solid_color: tuple[float, float, float] = (0.8, 0.8, 0.8)
        self.anatomy_type: Optional[str] = None
        self.label_names: Optional[dict[int, str]] = None
        self.colormap_primvar: Optional[str] = None
        self.colormap_name = "viridis"
        self.colormap_intensity_range: Optional[tuple[float, float]] = None

        # Inputs of the current process() call.
        self.input_meshes: list[Union[pv.DataSet, vtk.vtkDataSet]] = []
        self.usd_project_name = ""
        self._usd_extension = ".usd"
        self.output_directory = Path()
        self.time_codes: Optional[list[float]] = None
        self.object_names: Optional[list[str]] = None

    def set_separate_by_connectivity(self, separate_by_connectivity: bool) -> None:
        """Split each mesh into separate objects by connectivity.

        Cannot be combined with :meth:`set_separate_by_cell_type`.

        Args:
            separate_by_connectivity: Whether to split. Default: True
        """
        self.separate_by_connectivity = separate_by_connectivity

    def set_separate_by_cell_type(self, separate_by_cell_type: bool) -> None:
        """Split each mesh by cell type (triangle, quad, ...).

        Cannot be combined with :meth:`set_separate_by_connectivity`.

        Args:
            separate_by_cell_type: Whether to split. Default: False
        """
        self.separate_by_cell_type = separate_by_cell_type

    def set_frames_per_second(self, frames_per_second: float) -> None:
        """Set the playback rate of time-varying data.

        Args:
            frames_per_second: Frames per second. Default: 60.0

        Raises:
            ValueError: If it is not positive.
        """
        if not frames_per_second > 0:
            raise ValueError(f"frames_per_second must be > 0, got {frames_per_second}")
        self.frames_per_second = frames_per_second

    def set_extract_surface(self, extract_surface: bool) -> None:
        """Extract the surface of volumetric meshes before conversion.

        Args:
            extract_surface: Whether to extract it. Default: True
        """
        self.extract_surface = extract_surface

    def set_static_merge(self, static_merge: bool) -> None:
        """Treat the meshes as separate static objects rather than a time series.

        Each mesh is then written as its own object with no time samples (see
        :class:`ConvertVTKToUSD`).

        Args:
            static_merge: Whether to. Default: False
        """
        self.static_merge = static_merge

    def set_export_fields(self, export_fields: bool) -> None:
        """Write velocity and displacement fields as fields.

        This concerns images (``ImageData``) and meshes of tetrahedra only, with
        point arrays that are named as :attr:`ConvertFieldsToUSD.QUANTITIES` says,
        such as ``velocity_m_s`` or ``displacement_mm``, or as :meth:`set_field`
        does. The field becomes ``/World/Fields/{usd_project_name}``, or one per
        mesh in a static merge. The surface of tetrahedra is converted as without
        this option, but not that of an image with a field, which is only a box.

        Args:
            export_fields: Whether to. Default: True
        """
        self.export_fields = export_fields

    def set_field(self, array: str, quantity: str, factor: float = 1.0) -> None:
        """Name the point array of vectors that is a velocity or displacement.

        Args:
            array: Name of the array, which can be any.
            quantity: "velocity" or "displacement".
            factor: What the values are multiplied by to get m/s or m.

        Raises:
            ValueError: If the quantity is not one of the two, or the factor is not
                positive.
        """
        if quantity not in ("velocity", "displacement"):
            raise ValueError(
                f"quantity must be 'velocity' or 'displacement', got {quantity}"
            )
        if not factor > 0:
            raise ValueError(f"factor must be > 0, got {factor}")
        self.field = (array, quantity, factor)

    def set_appearance(self, appearance: AppearanceKind) -> None:
        """Choose how the meshes are colored: "solid", "anatomy" or "colormap".

        Args:
            appearance: Appearance kind. Default: "solid"

        Raises:
            ValueError: If it is not one of the three.
        """
        if appearance not in ("solid", "anatomy", "colormap"):
            raise ValueError(
                f"appearance must be 'solid', 'anatomy' or 'colormap', got {appearance}"
            )
        self.appearance = appearance

    def set_solid_color(self, solid_color: tuple[float, float, float]) -> None:
        """Set the RGB color, in [0, 1], of the "solid" appearance.

        Args:
            solid_color: RGB triple. Default: (0.8, 0.8, 0.8)
        """
        self.solid_color = solid_color

    def set_anatomy_type(self, anatomy_type: Optional[str]) -> None:
        """Choose one anatomy material for every mesh of the "anatomy" appearance.

        None (default) instead resolves a material per mesh prim from that
        prim's name, so a stage whose objects are named after the structures
        they hold gets per-structure materials (e.g. ventricle_left vs.
        myocardium). A name matching no material falls back to the object's
        ``field_data['AnatomyGroup']`` (so "rib_left_3" still reaches the bone
        material) and then to the "other" material.

        Args:
            anatomy_type: Material name (e.g. heart, lung, bone, soft_tissue).
        """
        self.anatomy_type = anatomy_type

    def set_label_names(self, label_names: Optional[Mapping[int, str]]) -> None:
        """Split every mesh on its per-cell ``SegmentationLabelIds`` array.

        Every structure then becomes its own prim at
        ``/World/{usd_project_name}/{group}/{structure}``: time-varying across
        frames, or static from a single mesh. This is the only way structure
        identity survives a time series; without it, parts are named by
        connectivity-component order, which is positional per frame. None
        (default) reads the ids off the meshes themselves when they carry the
        per-cell array, and names them from the segmenter's taxonomy - so a mesh
        merged by :meth:`ProcessSurfaceMesh.combine_surfaces` splits by
        structure without further settings. A static merge accepts only one
        labeled mesh: several would collide on one prim path per label.

        Args:
            label_names: Mapping of label id to structure name, or None.
        """
        self.label_names = dict(label_names) if label_names is not None else None

    def set_colormap_primvar(self, colormap_primvar: Optional[str]) -> None:
        """Choose the primvar the "colormap" appearance colors by.

        Args:
            colormap_primvar: Primvar name (e.g. physio:stress_c0). None
                (default) picks a candidate automatically when possible.
        """
        self.colormap_primvar = colormap_primvar

    def set_colormap_name(self, colormap_name: str) -> None:
        """Choose the Matplotlib colormap of the "colormap" appearance.

        Args:
            colormap_name: Colormap name. Default: "viridis"
        """
        self.colormap_name = colormap_name

    def set_colormap_intensity_range(
        self, colormap_intensity_range: Optional[tuple[float, float]]
    ) -> None:
        """Fix the (vmin, vmax) of the "colormap" appearance.

        Args:
            colormap_intensity_range: Range, or None (default) for the data's.
        """
        self.colormap_intensity_range = colormap_intensity_range

    @staticmethod
    def _as_pyvista(
        mesh: Union[pv.DataSet, vtk.vtkDataSet],
    ) -> Optional[pv.DataSet]:
        """Return *mesh* as a PyVista dataset, or ``None`` if it is not one."""
        if not isinstance(mesh, pv.DataSet) and isinstance(mesh, vtk.vtkDataSet):
            mesh = pv.wrap(mesh)
        return mesh if isinstance(mesh, pv.DataSet) else None

    def _resolve_label_names(self) -> Optional[dict[int, str]]:
        """Return the label ids to split every input mesh on, or ``None``.

        An explicit ``label_names`` is used as given. Otherwise the meshes are
        searched for the per-cell label array that
        :meth:`ProcessSurfaceMesh.combine_surfaces` writes on a merge. That
        array is preferred wherever it exists because it survives merging, which the
        per-object ``field_data`` naming does not - so a combined surface file
        splits back into its structures instead of collapsing onto one prim.

        Ids are named from *segmenter*'s taxonomy first, then from the
        ``field_data`` of any input holding exactly one structure, and finally
        as ``label_{id}``. Ids that no source can name are not worth splitting
        on, so a set where none resolve falls back to per-object naming.

        Returns:
            The id → name mapping, or ``None`` when no mesh carries the array
            or none of its ids can be named, in which case prims are named per
            object as before.
        """
        if self.label_names is not None:
            return self.label_names

        label_ids: set[int] = set()
        field_names: dict[int, str] = {}
        for mesh in self.input_meshes:
            pv_mesh = self._as_pyvista(mesh)
            if pv_mesh is None:
                continue
            if "SegmentationLabelIds" in pv_mesh.cell_data:
                label_ids.update(
                    int(value)
                    for value in np.unique(pv_mesh.cell_data["SegmentationLabelIds"])
                )
            ids = pv_mesh.field_data.get("SegmentationLabelIds")
            names = pv_mesh.field_data.get("SegmentationLabelNames")
            if ids is not None and names is not None and len(ids) == len(names) == 1:
                field_names[int(ids[0])] = str(names[0])

        # 0 tags the cells combine_surfaces could not attribute to one
        # structure, so it names nothing.
        label_ids.discard(0)
        if not label_ids:
            return None

        taxonomy_names = (
            self.segmenter.taxonomy.all_labels() if self.segmenter is not None else {}
        )
        named = {
            label_id: taxonomy_names.get(label_id) or field_names.get(label_id)
            for label_id in sorted(label_ids)
        }
        if not any(named.values()):
            # Ids nobody can name would only produce "label_37" prims, which
            # carry less meaning than the object names they would replace.
            self.log_debug(
                "Per-cell labels %s match no name; naming per object instead",
                sorted(label_ids),
            )
            return None
        resolved = {
            label_id: name or f"label_{label_id}" for label_id, name in named.items()
        }
        self.log_info(
            "Splitting on the per-cell label array: %s", ", ".join(resolved.values())
        )
        return resolved

    def _read_object_annotations(self) -> list[tuple[Optional[str], Optional[str]]]:
        """Return ``(structure name, anatomy group)`` per input mesh.

        Both come from the annotation :class:`WorkflowConvertImageToVTK` writes
        onto each surface: the name from ``field_data['SegmentationLabelNames']``
        when it holds exactly one entry, the group from
        ``field_data['AnatomyGroup']``. Either is ``None`` when absent.
        """
        annotations: list[tuple[Optional[str], Optional[str]]] = []
        for mesh in self.input_meshes:
            pv_mesh = self._as_pyvista(mesh)
            if pv_mesh is None:
                annotations.append((None, None))
                continue
            mesh = pv_mesh
            label_names = mesh.field_data.get("SegmentationLabelNames")
            groups = mesh.field_data.get("AnatomyGroup")
            name = (
                str(label_names[0])
                if label_names is not None and len(label_names) == 1
                else None
            )
            group = str(groups[0]) if groups is not None and len(groups) else None
            annotations.append((name, group))
        return annotations

    def _anatomy_candidates(
        self, mesh_path: str, object_groups: Mapping[str, str]
    ) -> list[str]:
        """Return the anatomy names to try for *mesh_path*, best match first.

        With ``anatomy_type`` set, that one name is the only candidate. Without
        it, the prim's own name is tried first, then the anatomy group of the
        object it came from - so ``"rib_left_3"``, which matches no material of
        its own, still lands on the bone material through its group.
        """
        if self.anatomy_type is not None:
            return [self.anatomy_type]
        # Connectivity/cell-type splitting appends "_objectN" to the object
        # name; strip it to recover the name object_groups is keyed by.
        leaf = mesh_path.rsplit("/", 1)[-1]
        object_name = re.sub(r"_object\d+$", "", leaf)
        group = object_groups.get(object_name)
        return [object_name] if group is None else [object_name, group]

    def _make_field(
        self,
        name: str,
        meshes: Sequence[Union[pv.DataSet, vtk.vtkDataSet]],
        times_s: Optional[Sequence[float]] = None,
    ) -> Optional[ConvertFieldsToUSD]:
        """Prepare the field of an object, if it has one that can be written.

        Args:
            name: Name of the field in the scene.
            meshes: The object at each time.
            times_s: Time of each mesh, if there is more than one.

        Raises:
            ValueError: If the array of :meth:`set_field` cannot be written. Other
                arrays only cause a warning.
        """
        array = None if self.field is None else self.field[0]
        given = [mesh for mesh in map(self._as_pyvista, meshes) if mesh is not None]
        able = [mesh for mesh in given if ConvertFieldsToUSD.can_hold_field(mesh)]
        chosen = array is not None and any(array in mesh.point_data for mesh in able)
        if not chosen and not any(map(ConvertFieldsToUSD.has_field, able)):
            return None
        try:
            field = ConvertFieldsToUSD(name, meshes, times_s, log_level=self.log_level)
            if chosen and self.field is not None:
                array, quantity, factor = self.field
                field.set_field(quantity, factor, array)
            field.check()
        except (TypeError, ValueError) as error:
            if chosen:
                raise
            self.log_warning("Writing no field for %s: %s", name, error)
            return None
        return field

    def _names_of_objects(self) -> list[str]:
        """The name of each mesh of a static merge, as its prims get it."""
        if self.object_names is not None:
            return self.object_names
        project = valid_prim_name(self.usd_project_name)
        return [
            name or f"{project}_{index}"
            for index, (name, _) in enumerate(self._read_object_annotations())
        ]

    def _make_fields(
        self, names: Sequence[str], times_s: Optional[Sequence[float]]
    ) -> list[Optional[ConvertFieldsToUSD]]:
        """Return the field that each input mesh is written to, if any.

        Args:
            names: Name of each mesh of a static merge, or of the one object that
                the meshes of a time series are.
            times_s: Time of each mesh of a time series of several.

        Raises:
            ValueError: If no mesh has the array of :meth:`set_field`, or two
                fields would have one name.
        """
        if not self.export_fields:
            return [None] * len(self.input_meshes)
        if self.field is not None:
            array = self.field[0]
            meshes = [self._as_pyvista(mesh) for mesh in self.input_meshes]
            if not any(
                mesh is not None
                and array in mesh.point_data
                and ConvertFieldsToUSD.has_field(mesh, array)
                for mesh in meshes
            ):
                raise ValueError(
                    f"No image or mesh of tetrahedra has the vectors {array}"
                )
        if not self.static_merge:
            field = self._make_field(names[0], self.input_meshes, times_s)
            return [field] * len(self.input_meshes)
        fields = [
            self._make_field(name, [mesh])
            for name, mesh in zip(names, self.input_meshes)
        ]
        counts = Counter(field.name for field in fields if field is not None)
        shared = [name for name, count in counts.items() if count > 1]
        if shared:
            raise ValueError(f"Several fields would be named {', '.join(shared)}")
        return fields

    def process(
        self,
        input_meshes: Sequence[Union[pv.DataSet, vtk.vtkDataSet]],
        usd_project_name: str,
        output_directory: Union[str, Path],
        *,
        time_codes: Optional[list[float]] = None,
        object_names: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """
        Run the full workflow: convert meshes to USD, then apply the chosen appearance.

        Args:
            input_meshes: One or more PyVista/VTK meshes. A single mesh, or a
                static merge, produces a static scene; multiple meshes without
                a static merge are treated as ordered time-series frames, in
                list order.
            usd_project_name: Project name; used as the root USD prim name
                (/World/{usd_project_name}) and the output filename. A
                trailing USD extension (.usd, .usda, .usdc) is stripped from
                the prim name but preserved for the output filename; if
                omitted, ".usd" is used.
            output_directory: Directory where the output USD file is written.
            time_codes: Explicit time codes aligned to input_meshes, used for a
                time series. If None, uses sequential integers [0, 1, 2, ...].
            object_names: Prim names aligned to input_meshes, used for a static
                merge. None (default) derives them from each mesh's
                ``field_data['SegmentationLabelNames']`` when that holds
                exactly one name (as written by
                :class:`WorkflowConvertImageToVTK`), and falls back to
                ``{usd_project_name}_{index}`` otherwise.

        Returns:
            Dict with the results of the workflow:
                - "usd_file" (str): Path to the created USD file.

        Raises:
            ValueError: If input_meshes is empty, if splitting by connectivity
                and by cell type are both set, if the array of :meth:`set_field`
                cannot be written as a field, if a static merge with fields is
                called ``Fields``, or if the time codes decrease.
        """
        if self.separate_by_connectivity and self.separate_by_cell_type:
            raise ValueError(
                "separate_by_connectivity and separate_by_cell_type cannot both be True"
            )
        self.input_meshes = list(input_meshes)
        suffix = Path(usd_project_name).suffix
        if suffix.lower() in {".usd", ".usda", ".usdc"}:
            self.usd_project_name = usd_project_name[: -len(suffix)]
            self._usd_extension = suffix
        else:
            self.usd_project_name = usd_project_name
            self._usd_extension = ".usd"
        self.output_directory = Path(output_directory)
        self.time_codes = time_codes
        self.object_names = list(object_names) if object_names is not None else None

        self.log_section("VTK to USD conversion workflow")

        if not self.input_meshes:
            raise ValueError("input_meshes must not be empty")

        n_frames = len(self.input_meshes)
        if self.static_merge:
            time_codes = None
        elif self.time_codes is None:
            time_codes = [float(i) for i in range(n_frames)]
        else:
            time_codes = self.time_codes
            if any(later < earlier for earlier, later in pairwise(time_codes)):
                raise ValueError("time_codes must be in non-decreasing order")

        self.output_directory.mkdir(parents=True, exist_ok=True)
        output_usd = (
            self.output_directory / f"{self.usd_project_name}{self._usd_extension}"
        )

        times_s = None
        if time_codes is not None and n_frames > 1:
            times_s = [code / self.frames_per_second for code in time_codes]
        names = [self.usd_project_name]
        if self.static_merge:
            names = self._names_of_objects()
            if len(names) != n_frames:
                raise ValueError(
                    f"object_names length ({len(names)}) must match input_meshes "
                    f"length ({n_frames})"
                )
        # Before anything is written, so that a field that cannot be is known.
        fields = self._make_fields(names, times_s)
        taken = ConvertFieldsToUSD.GROUP
        if (
            self.static_merge
            and any(fields)
            and valid_prim_name(self.usd_project_name) == taken
        ):
            raise ValueError(
                f"A static merge with fields cannot be called {taken}: they are "
                f"written to /World/{taken}. Choose another name, or export no fields"
            )
        # The surface of an image is a box, which shows nothing of a field in it.
        has_surface = [
            field is None or not isinstance(self._as_pyvista(mesh), pv.ImageData)
            for mesh, field in zip(self.input_meshes, fields)
        ]
        surface_time_codes = time_codes
        if not all(has_surface):
            self.input_meshes = list(compress(self.input_meshes, has_surface))
            if self.static_merge:
                self.object_names = list(compress(names, has_surface))
            elif time_codes is not None:
                surface_time_codes = list(compress(time_codes, has_surface))

        self.log_info("Input: %d mesh(es)", n_frames)
        if self.static_merge:
            self.log_info(
                "static_merge=True; outputting static scene (no time samples)"
            )
        self.log_info("Output: %s", output_usd)
        # Progress: conversion 0-0.9, appearance 0.9-0.98, saving the rest.
        self._start_progress(f"converting {n_frames} mesh(es) to USD")

        separate_by: Literal["none", "connectivity", "cell_type"] = (
            "connectivity"
            if self.separate_by_connectivity
            else "cell_type"
            if self.separate_by_cell_type
            else "none"
        )

        # Per-cell labels, when the meshes carry them, name the prims instead:
        # one per structure, in both the static and the time-series layout.
        label_names = self._resolve_label_names()
        name_objects = self.static_merge and label_names is None

        # Object names only name prims in the static-merge layout; a time
        # series writes one prim per part across all frames instead.
        annotations = self._read_object_annotations()
        object_names = None
        if name_objects:
            object_names = self.object_names
            if object_names is None and any(name for name, _ in annotations):
                object_names = [
                    name or f"{self.usd_project_name}_{index}"
                    for index, (name, _) in enumerate(annotations)
                ]
            if object_names is not None:
                self.log_info("Naming objects: %s", ", ".join(object_names))

        # Anatomy group per object name, used as the fallback when the name
        # itself matches no material (e.g. "rib_left_3" -> the bone group).
        # Keyed by the prim names ConvertVTKToUSD will actually emit, which fall
        # back to "<project>_<index>" when no object_names were derived.
        object_groups: dict[str, str] = {}
        if name_objects:
            group_keys = object_names or [
                f"{self.usd_project_name}_{index}" for index in range(len(annotations))
            ]
            for object_name, (_, group) in zip(group_keys, annotations):
                if group is not None:
                    object_groups[object_name] = group

        converter = ConvertVTKToUSD(
            data_basename=self.usd_project_name,
            input_polydata=self.input_meshes,
            mask_ids=label_names,
            segmenter=self.segmenter,
            convert_to_surface=self.extract_surface,
            separate_by=separate_by,
            frames_per_second=self.frames_per_second,
            solid_color=self.solid_color,
            static_merge=self.static_merge,
            time_codes=surface_time_codes,
            object_names=object_names,
            log_level=self.log_level,
        )
        stage = converter.convert(str(output_usd))
        written = dict.fromkeys(field for field in fields if field is not None)
        if written and times_s is not None:
            # Not set by the converter if there is no surface.
            stage.SetTimeCodesPerSecond(self.frames_per_second)
        for field in written:
            field.write(stage)

        # Post-process: apply chosen appearance to all meshes under
        # /World/{root_prim_name}. ConvertVTKToUSD sanitizes usd_project_name
        # into a valid USD identifier (e.g. "-" -> "_") for the actual prim
        # path it writes, so that sanitized name -- not usd_project_name
        # itself -- is what the lookup below must use.
        root_prim_name = converter.data_basename
        usd_tools = ProcessUSD(log_level=self.log_level)
        mesh_paths = usd_tools.list_mesh_paths_under(
            stage, parent_path=f"/World/{root_prim_name}"
        )
        if not mesh_paths:
            if self.input_meshes:
                self.log_warning("No mesh prims found under /World/%s", root_prim_name)
            self._report_progress(1.0, "USD conversion complete")
            return {"usd_file": str(output_usd)}

        # Static merge has no time samples; pass None so only default time is used
        appearance_time_codes = None if self.static_merge else time_codes

        self.log_info(
            "Applying appearance '%s' to %d mesh(es)", self.appearance, len(mesh_paths)
        )

        def report_appearance(index: int, mesh_path: str) -> None:
            self._report_progress(
                0.9 + 0.08 * index / len(mesh_paths),
                f"{self.appearance} appearance: {mesh_path}",
            )

        if self.appearance == "solid":
            for index, mesh_path in enumerate(mesh_paths):
                report_appearance(index, mesh_path)
                usd_tools.set_solid_display_color(
                    stage,
                    mesh_path,
                    self.solid_color,
                    time_codes=appearance_time_codes,
                    bind_vertex_color_material=True,
                )

        elif (
            self.appearance == "anatomy"
            and label_names is not None
            and self.segmenter is not None
        ):
            # The label layout names each prim after its structure, and the
            # segmenter's taxonomy supplies the group to fall back on when the
            # structure has no material of its own.
            ProcessUSDAnatomy(stage, log_level=self.log_level).enhance_meshes(
                self.segmenter
            )

        elif self.appearance == "anatomy":
            anatomy_tools = ProcessUSDAnatomy(stage, log_level=self.log_level)
            for index, mesh_path in enumerate(mesh_paths):
                report_appearance(index, mesh_path)
                anatomy_tools.apply_anatomy_material_to_mesh(
                    mesh_path,
                    anatomy_tools.select_anatomy_type(
                        self._anatomy_candidates(mesh_path, object_groups)
                    ),
                )

        elif self.appearance == "colormap":
            primvar = self.colormap_primvar
            for index, mesh_path in enumerate(mesh_paths):
                report_appearance(index, mesh_path)
                if primvar is None:
                    primvars = usd_tools.list_mesh_primvars(stage, mesh_path)
                    primvar = usd_tools.pick_color_primvar(primvars)
                if primvar is None:
                    self.log_warning(
                        "No color primvar found for %s; skip colormap", mesh_path
                    )
                    primvar = self.colormap_primvar
                    continue
                self.log_info(
                    "Applying colormap to %s from primvar %s", mesh_path, primvar
                )
                usd_tools.apply_colormap_from_primvar(
                    stage,
                    mesh_path,
                    primvar,
                    cmap=self.colormap_name,
                    intensity_range=self.colormap_intensity_range,
                    write_default_at_t0=True,
                    bind_vertex_color_material=True,
                )
                if self.colormap_primvar is None:
                    primvar = None  # next mesh: auto-pick again

        self._report_progress(0.98, "saving USD stage")
        usd_tools.save_stage(stage)
        self.log_info("Workflow complete: %s", output_usd)
        self._report_progress(1.0, "USD conversion complete")
        return {"usd_file": str(output_usd)}
