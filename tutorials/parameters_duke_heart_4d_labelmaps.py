"""Shared parameters for the Duke-Heart-4DLabelmaps tutorials.

Mirrors :mod:`parameters_kcl_heart_4d_meshes` for the ``duke_heart`` tutorials, which
read segmented labelmaps rather than CT and therefore need their own label ids
and their own held-out case.  The registration values match the KCL heart ones
on purpose: Tutorial 2 finetunes uniGradICON on distance maps whose appearance
is fixed by ``mask_dilation_mm`` and ``distancemap_squared_max``, and Tutorial 7
infers with those weights, so the two must agree.

The shape-model files the tutorials read and write live here too, so that
Tutorial 6 writes the model where Tutorial 7 looks for it.  Every path hangs off
one of the three roots :class:`parameters_base.ParametersBase` resolves, so
pointing an environment variable at another disk moves them all together.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import itk
import numpy as np
import pyvista as pv
from parameters_base import ParametersBase

from monai_physio import (
    ProcessSurfaceMesh,
    RegisterImagesBase,
    RegisterImagesGreedy,
    RegisterModelsDistanceMaps,
    SegmentAnatomyBase,
    SegmentHeartSimplewareTrimmedBranches,
    WorkflowConvertImageToVTK,
)


@dataclass(frozen=True)
class ParametersDukeHeart4DLabelmaps(ParametersBase):
    """Settings shared by the Duke heart tutorials.

    Attributes:
        icp_transform_type: Alignment applied to a surface before the shape
            model corresponds or fits it, one of ``"Rigid"``, ``"Similarity"``
            or ``"Affine"``.  Model building and model fitting must use the
            same value: whatever the ICP absorbs is variation the eigenmodes
            never see, so a mismatch makes the fit ask the modes to explain
            shape that has already been removed.
        mask_dilation_mm: Dilation of the binary registration masks, in
            millimeters.
        distancemap_squared_max: Saturation radius of every heart distance map,
            in squared millimeters.  Fixes their intensity distribution, so the
            finetuning tutorial and every tutorial that registers these distance
            maps must use this one value.
        surface_spacing_mm: Isotropic pitch of the grid every heart surface is
            contoured on.  Finer than the slice pitch of this data, which is
            what lets a boundary land between two slices instead of terracing at
            one of them.
        surface_smoothing_iterations: Taubin smoothing iterations applied to
            those surfaces.
        mesh_element_size_mm: Edge length of the isotropic voxels a labelmap is
            resampled to before it is meshed into tetrahedra, which is the
            resulting element size.  Below the thinnest wall of the heart, so
            that the myocardium survives the coarsening.
        model_points: Points kept per surface when building the shape model.
            The contours carry thirty times this, which a model built from a few
            dozen patients cannot support and every PCA mode would have to
            carry as one vector of ``3 * model_points``.
        number_of_pca_components: PCA components retained when building the
            heart statistical model, and used when fitting it to a patient.
        number_of_pca_components_test: Same, under ``ProcessTests.running_as_test``.
        mgn_epochs_test: Epochs Tutorial 9 trains for under
            ``ProcessTests.running_as_test``.  Enough for the network to learn
            the motion roughly, so the tutorials that infer with it have a
            prediction worth comparing to a baseline.
        segmenter_class: Segmenter that produced these labelmaps, so the
            tutorials name their labels the way it does.
        registration_class: Registration method every Duke heart tutorial
            instantiates, so the phase-to-phase transforms they produce and
            compare share one definition of "registered".
        anatomy_group: Anatomy group name that segmenter registers for the heart.
        interior_object_ids: Labels left out of the whole-heart structure, and
            therefore never measured to by a distance map.  The four chambers
            (1-4) cover the cavities rather than their walls, so measuring to
            them measures the inside of the heart; the great vessels and
            coronaries (7-10) vary too much in extent between patients to be
            part of a shape model.  What remains is the myocardium (5) and the
            heart wall (6).
        whole_heart_name: Name of the structure the labels outside
            ``interior_object_ids`` form, and of the surface files Tutorial 4
            writes for it.
        frame_registration_spacing_mm: Pitch of the grid a case's frame
            distance maps are rasterized on.  Coarser than
            ``surface_spacing_mm``: it carries a distance field, not a
            boundary.
        hold_out_case: Case held out of every fit: Tutorial 6 builds the shape
            model without it and Tutorial 7 fits that model to it, so the fit
            measures generalization rather than reconstruction.  Tutorial 2
            scores its registrations on the same case.
    """

    icp_transform_type: str = "Similarity"

    mask_dilation_mm: float = 10.0
    distancemap_squared_max: float = (1.25 * 10.0) ** 2

    surface_spacing_mm: float = 0.5
    surface_smoothing_iterations: int = 20
    mesh_element_size_mm: float = 1.5

    model_points: int = 20000
    number_of_pca_components: int = 10
    number_of_pca_components_test: int = 3

    mgn_epochs_test: int = 50

    segmenter_class: type[SegmentAnatomyBase] = SegmentHeartSimplewareTrimmedBranches
    registration_class: type[RegisterImagesBase] = RegisterImagesGreedy
    anatomy_group: str = "heart"
    interior_object_ids: list[int] = field(
        default_factory=lambda: [1, 2, 3, 4, 7, 8, 9, 10]
    )
    whole_heart_name: str = "heart_minus_interior_chambers"

    frame_registration_spacing_mm: float = 1.0

    hold_out_case: str = "pm0027"

    def input_directory(self, test_mode: bool) -> Path:
        """Return the population Tutorial 6 builds the model from.

        These are the surfaces Tutorial 4 wrote, so each mode reads whichever
        directory its own mode wrote.
        """
        return (
            self.output_directory(test_mode)
            / "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps"
        )

    def hold_out_directory(self, test_mode: bool) -> Path:
        """Return the labelmaps Tutorials 2 and 7 read the held-out case from."""
        return self.data_directory(test_mode) / "Duke-Heart-4DLabelmaps"

    def mean_surface_starting_case(self, test_mode: bool) -> Path:
        """Return the case whose surface starts the mean-surface atlas iteration.

        Never ``hold_out_case``, and present in both the full and the test data.
        """
        return self.hold_out_directory(test_mode) / "pm0004"

    def pca_model_file(self, test_mode: bool) -> Path:
        """Return the shape model Tutorial 6 writes and 7, 8 and 9 read."""
        return (
            self.output_directory(test_mode)
            / "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps"
            / "pca_model.json"
        )

    def pca_mean_surface_file(self, test_mode: bool) -> Path:
        """Return that model's mean surface, written and read the same way."""
        return (
            self.output_directory(test_mode)
            / "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps"
            / "pca_mean_surface.vtp"
        )

    def mgn_weights_directory(self, test_mode: bool) -> Path:
        """Return the MeshGraphNet Tutorial 9 trains and Tutorial 10 infers with.

        Holds the normalization statistics and PCA assets alongside the
        checkpoint, which is what makes the directory self-contained. It sits
        under the weights root rather than the output root because a trained
        network outlives the run that produced it.
        """
        return self.weights_directory(test_mode) / "physicsnemo_mgn_duke_heart_motion"

    def pca_components(self, test_mode: bool) -> int:
        """Return the PCA component count for this run mode."""
        return (
            self.number_of_pca_components_test
            if test_mode
            else self.number_of_pca_components
        )

    def segmenter(
        self, test_mode: bool, log_level: int | str = logging.INFO
    ) -> SegmentAnatomyBase:
        """Return the shared heart segmenter, in fast mode only for tests.

        Fast mode segments on a coarser grid, which leaves voxel steps in
        the extracted surfaces, so full runs use the full-resolution model.

        Args:
            test_mode: Whether to enable the segmenter's fast mode.
        """
        segmenter = self.segmenter_class(log_level=log_level)
        segmenter.set_fast_mode(test_mode)
        return segmenter

    def registrar(
        self, test_mode: bool, log_level: int | str = logging.INFO
    ) -> RegisterImagesBase:
        """Return the shared heart registrar, tuned for this run mode."""
        registrar = cast(
            RegisterImagesGreedy, self.registration_class(log_level=log_level)
        )
        registrar.set_number_of_iterations([1, 0] if test_mode else [30, 15, 7, 3])
        registrar.set_metric("CC")
        return registrar

    def distancemap_icon_weights_file(self, test_mode: bool) -> Path:
        """Return the distance-map ICON weights Tutorial 2 (Duke Heart) trains."""
        return (
            self.weights_directory(test_mode)
            / "icon_duke_heart_distancemap"
            / "icon_duke_heart_distancemap_model"
            / "checkpoints"
            / "network_weights_final.trch"
        )

    def surface_groups(self, labelmap: itk.Image) -> dict[str, list[int]]:
        """Return the whole-heart structure of *labelmap* as a surface group.

        For ``WorkflowConvertImageToVTK.process(groups=...)``: the labels present
        in *labelmap* outside ``interior_object_ids``, extracted as one surface.
        """
        labels = itk.GetArrayViewFromImage(labelmap)
        return {
            self.whole_heart_name: [
                int(value)
                for value in np.unique(labels)
                if value != 0 and int(value) not in self.interior_object_ids
            ]
        }

    def whole_heart_surface(
        self, labelmap_file: Path, test_mode: bool, log_level: int | str = logging.INFO
    ) -> pv.PolyData:
        """Return the whole-heart surface of one ``*_labelmap.nii.gz`` frame.

        Tutorial 4 (Duke Heart) writes this surface, so its file is read when
        present; otherwise the surface is extracted the way Tutorial 4 does.
        """
        stem = labelmap_file.name.split(".", 1)[0].removesuffix("_labelmap")
        surface_file = (
            self.input_directory(test_mode) / f"{stem}_{self.whole_heart_name}.vtp"
        )
        if surface_file.exists():
            return cast(pv.PolyData, pv.read(str(surface_file)))
        labelmap = itk.imread(str(labelmap_file))
        workflow = WorkflowConvertImageToVTK(
            self.segmenter(test_mode, log_level), log_level=log_level
        )
        workflow.set_isotropic_spacing_mm(self.surface_spacing_mm)
        workflow.set_smoothing_iterations(self.surface_smoothing_iterations)
        result = workflow.process(
            labelmap_image=labelmap,
            groups=self.surface_groups(labelmap),
        )
        return cast(pv.PolyData, result["surfaces"][self.whole_heart_name])

    def frame_registration_grid(self, reference_surface: pv.DataSet) -> itk.Image:
        """Return the grid a case's frames are registered on.

        Built once around the reference frame's heart and reused by every
        frame, so the whole case is registered in a common space; its buffer
        holds the frames the heart moves into.
        """
        return ProcessSurfaceMesh.create_reference_image(
            mesh=reference_surface,
            spatial_resolution=self.frame_registration_spacing_mm,
            buffer_factor=0.25,
            ptype=itk.F,
        )

    def frames_to_register(
        self,
        frame_files: list[Path],
        reference_file: Path,
        test_mode: bool,
        scored: bool,
    ) -> list[Path]:
        """Return the gated frames a case is registered to.

        Every frame costs a contour, two distance maps and a registration, so a
        test run keeps every other frame; the reference frame, which every fit
        starts from, is always kept.  A *scored* case keeps every frame, as its
        ground truth needs a fit for each one.
        """
        if not test_mode or scored:
            return frame_files
        return [
            path
            for index, path in enumerate(frame_files)
            if index % 2 == 0 or path == reference_file
        ]

    def register_to_frame(
        self,
        model: pv.DataSet,
        frame_surface: pv.PolyData,
        registration_grid: itk.Image,
        test_mode: bool,
        log_level: int | str = logging.INFO,
    ) -> pv.DataSet:
        """Warp *model* onto one frame's whole-heart surface.

        Greedy affine, then ICON, on the two distance maps; the finetuned
        Tutorial 2 weights are used when they exist.  The transform is applied
        point-wise, so *model* keeps its topology, tetrahedra included.
        """
        registrar = RegisterModelsDistanceMaps(
            fixed_model=frame_surface,
            reference_image=registration_grid,
            log_level=log_level,
        )
        registrar.set_distance_squared_max(self.distancemap_squared_max)
        registrar.set_mask_dilation_mm(self.mask_dilation_mm)
        registrar.set_transform_type("Deformable")
        weights_file = self.distancemap_icon_weights_file(test_mode)
        if weights_file.exists():
            registrar.set_icon_weights_path(str(weights_file))
        if test_mode:
            # A test run registers many frames, so the affine stage is kept as
            # light as the other test-mode registrars.
            registrar.registrar_greedy.set_number_of_iterations([1, 0])
        return cast(
            pv.DataSet,
            registrar.register(cast(pv.PolyData, model))["registered_model"],
        )


#: The single instance every Duke heart tutorial imports.
DUKE_HEART_4D_LABELMAPS = ParametersDukeHeart4DLabelmaps()
