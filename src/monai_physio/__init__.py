"""
MONAI Physio - Methods, workflows, tutorials, and CLI for creating
personalized physiological digital twins.

Starting from a 3D medical image of a subject, this package extracts anatomic
models and then uses AI surrogates to estimate the subject's physiological
processes, initially cardiac and respiratory motion and expanding to
electrophysiology, blood flow, and organ perfusion. It provides methods for
forming those AI surrogates and for finetuning the segmentation and
registration AI methods that power them, with statistical shape models used
to capture subject-specific characteristics and establish correspondence
across subjects.

Main Components:
    - WorkflowConvertImageToUSD: 4D CT image to USD workflow
    - Segmentation classes: Multiple AI-based chest segmentation implementations
    - Registration tools: Deep learning-based image registration
    - Transform utilities: Tools for image and contour transformations
    - USD tools: Utilities for Omniverse integration
    - MONAIPhysioBase: Base class with standardized logging and debug settings
"""

from typing import TYPE_CHECKING, Any

from ._lazy_imports import lazy_attribute

__version__ = "2026.12.0"

# Each part is loaded at its first use; type checkers and editors read these imports.
if TYPE_CHECKING:
    # Data processing utilities
    from .anatomy_taxonomy import (
        TISSUES,
        AnatomyGroup,
        AnatomyTaxonomy,
        Tissue,
        TissueProperty,
    )
    from .convert_fields_to_usd import ConvertFieldsToUSD
    from .convert_image_4d_to_3d import ConvertImage4DTo3D
    from .convert_image_to_usd import ConvertImageToUSD
    from .convert_vtk_to_usd import ConvertVTKToUSD
    from .download_data import DownloadData
    from .evaluate_movement_base import EvaluateMovementBase, MovementGroundTruth
    from .evaluate_movement_duke_heart import EvaluateMovementDukeHeart
    from .evaluate_movement_lung import EvaluateMovementLung
    from .infer_physicsnemo_base import InferPhysicsNeMoBase
    from .infer_physicsnemo_mgn import InferPhysicsNeMoMGN
    from .infer_physicsnemo_mlp import InferPhysicsNeMoMLP

    # Base classes
    from .monai_physio_base import MONAIPhysioBase, ProgressCallback

    # Utility classes
    from .process_flow_boundaries import ProcessFlowBoundaries, Windkessel
    from .process_images import ProcessImages
    from .process_labelmaps import ProcessLabelmaps
    from .process_landmarks import ProcessLandmarks
    from .process_mesh_kernels import ProcessMeshKernels
    from .process_physicsnemo import (
        DistributedContext,
        ProcessPhysicsNeMo,
        distributed_context,
    )
    from .process_surface_mesh import ProcessSurfaceMesh
    from .process_tests import ProcessTests
    from .process_transforms import ProcessTransforms
    from .process_usd import ProcessUSD
    from .process_usd_anatomy import ProcessUSDAnatomy
    from .process_volumetric_mesh import ProcessVolumetricMesh
    from .register_images_ants import RegisterImagesANTS

    # Registration classes
    from .register_images_base import RegisterImagesBase
    from .register_images_chain import RegisterImagesChain
    from .register_images_fireants import RegisterImagesFireants
    from .register_images_greedy import RegisterImagesGreedy
    from .register_images_greedy_icon import RegisterImagesGreedyICON
    from .register_images_icon import RegisterImagesICON
    from .register_models_base import RegisterModelsBase
    from .register_models_distance_maps import RegisterModelsDistanceMaps
    from .register_models_icp import RegisterModelsICP
    from .register_models_icp_itk import RegisterModelsICPITK
    from .register_models_pca import RegisterModelsPCA
    from .register_time_series_images import RegisterTimeSeriesImages
    from .report_evaluate_movement import ReportEvaluateMovement

    # Segmentation classes
    from .segment_anatomy_base import SegmentAnatomyBase
    from .segment_chest_total_segmentator import SegmentChestTotalSegmentator
    from .segment_chest_total_segmentator_with_contrast import (
        SegmentChestTotalSegmentatorWithContrast,
    )
    from .segment_heart_simpleware import SegmentHeartSimpleware
    from .segment_heart_simpleware_trimmed_branches import (
        SegmentHeartSimplewareTrimmedBranches,
    )
    from .segment_nv_segment_ct import SegmentNVSegmentCT
    from .segment_nv_segment_ct_mri import SegmentNVSegmentCTMRI
    from .train_physicsnemo_base import TrainPhysicsNeMoBase
    from .train_physicsnemo_mgn import TrainPhysicsNeMoMGN
    from .train_physicsnemo_mlp import TrainPhysicsNeMoMLP
    from .train_physicsnemo_physics_informed_motion import (
        TrainPhysicsNeMoPhysicsInformedMotion,
    )
    from .warp_cudss_factor import WarpCuDssFactor
    from .warp_flow_base import WarpFlowBase
    from .warp_flow_lb import WarpFlowLB
    from .warp_flow_ns import WarpFlowNS
    from .warp_fluid_structure_lb import WarpFluidStructureLB
    from .warp_fluid_structure_ns import WarpFluidStructureNS
    from .warp_hyperelastic_wall import WarpHyperelasticWall
    from .workflow_convert_image_to_usd import WorkflowConvertImageToUSD

    # Core workflow processor
    from .workflow_convert_image_to_vtk import WorkflowConvertImageToVTK
    from .workflow_convert_vtk_to_usd import WorkflowConvertVTKToUSD
    from .workflow_create_mean_surface import WorkflowCreateMeanSurface
    from .workflow_create_statistical_model import WorkflowCreateStatisticalModel
    from .workflow_evaluate_movement import WorkflowEvaluateMovement
    from .workflow_finetune_icon_registration import WorkflowFinetuneICONRegistration
    from .workflow_fit_statistical_model_to_patient import (
        WorkflowFitStatisticalModelToPatient,
    )
    from .workflow_infer_movement import WorkflowInferMovement
    from .workflow_infer_physicsnemo import WorkflowInferPhysicsNeMo
    from .workflow_reconstruct_4d import WorkflowReconstruct4D
    from .workflow_train_physicsnemo import WorkflowTrainPhysicsNeMo

#: Public name -> module that defines it, as in the imports above.
_MODULE_OF = {
    "TISSUES": "anatomy_taxonomy",
    "AnatomyGroup": "anatomy_taxonomy",
    "AnatomyTaxonomy": "anatomy_taxonomy",
    "ConvertFieldsToUSD": "convert_fields_to_usd",
    "ConvertImage4DTo3D": "convert_image_4d_to_3d",
    "ConvertImageToUSD": "convert_image_to_usd",
    "ConvertVTKToUSD": "convert_vtk_to_usd",
    "DistributedContext": "process_physicsnemo",
    "DownloadData": "download_data",
    "EvaluateMovementBase": "evaluate_movement_base",
    "EvaluateMovementDukeHeart": "evaluate_movement_duke_heart",
    "EvaluateMovementLung": "evaluate_movement_lung",
    "InferPhysicsNeMoBase": "infer_physicsnemo_base",
    "InferPhysicsNeMoMGN": "infer_physicsnemo_mgn",
    "InferPhysicsNeMoMLP": "infer_physicsnemo_mlp",
    "MONAIPhysioBase": "monai_physio_base",
    "MovementGroundTruth": "evaluate_movement_base",
    "ProcessFlowBoundaries": "process_flow_boundaries",
    "ProcessImages": "process_images",
    "ProcessLabelmaps": "process_labelmaps",
    "ProcessLandmarks": "process_landmarks",
    "ProcessMeshKernels": "process_mesh_kernels",
    "ProcessPhysicsNeMo": "process_physicsnemo",
    "ProcessSurfaceMesh": "process_surface_mesh",
    "ProcessTests": "process_tests",
    "ProcessTransforms": "process_transforms",
    "ProcessUSD": "process_usd",
    "ProcessUSDAnatomy": "process_usd_anatomy",
    "ProcessVolumetricMesh": "process_volumetric_mesh",
    "ProgressCallback": "monai_physio_base",
    "RegisterImagesANTS": "register_images_ants",
    "RegisterImagesBase": "register_images_base",
    "RegisterImagesChain": "register_images_chain",
    "RegisterImagesFireants": "register_images_fireants",
    "RegisterImagesGreedy": "register_images_greedy",
    "RegisterImagesGreedyICON": "register_images_greedy_icon",
    "RegisterImagesICON": "register_images_icon",
    "RegisterModelsBase": "register_models_base",
    "RegisterModelsDistanceMaps": "register_models_distance_maps",
    "RegisterModelsICP": "register_models_icp",
    "RegisterModelsICPITK": "register_models_icp_itk",
    "RegisterModelsPCA": "register_models_pca",
    "RegisterTimeSeriesImages": "register_time_series_images",
    "ReportEvaluateMovement": "report_evaluate_movement",
    "SegmentAnatomyBase": "segment_anatomy_base",
    "SegmentChestTotalSegmentator": "segment_chest_total_segmentator",
    "SegmentChestTotalSegmentatorWithContrast": "segment_chest_total_segmentator_with_contrast",
    "SegmentHeartSimpleware": "segment_heart_simpleware",
    "SegmentHeartSimplewareTrimmedBranches": "segment_heart_simpleware_trimmed_branches",
    "SegmentNVSegmentCT": "segment_nv_segment_ct",
    "SegmentNVSegmentCTMRI": "segment_nv_segment_ct_mri",
    "Tissue": "anatomy_taxonomy",
    "TissueProperty": "anatomy_taxonomy",
    "TrainPhysicsNeMoBase": "train_physicsnemo_base",
    "TrainPhysicsNeMoMGN": "train_physicsnemo_mgn",
    "TrainPhysicsNeMoMLP": "train_physicsnemo_mlp",
    "TrainPhysicsNeMoPhysicsInformedMotion": "train_physicsnemo_physics_informed_motion",
    "WarpCuDssFactor": "warp_cudss_factor",
    "WarpFlowBase": "warp_flow_base",
    "WarpFlowLB": "warp_flow_lb",
    "WarpFlowNS": "warp_flow_ns",
    "WarpFluidStructureLB": "warp_fluid_structure_lb",
    "WarpFluidStructureNS": "warp_fluid_structure_ns",
    "WarpHyperelasticWall": "warp_hyperelastic_wall",
    "Windkessel": "process_flow_boundaries",
    "WorkflowConvertImageToUSD": "workflow_convert_image_to_usd",
    "WorkflowConvertImageToVTK": "workflow_convert_image_to_vtk",
    "WorkflowConvertVTKToUSD": "workflow_convert_vtk_to_usd",
    "WorkflowCreateMeanSurface": "workflow_create_mean_surface",
    "WorkflowCreateStatisticalModel": "workflow_create_statistical_model",
    "WorkflowEvaluateMovement": "workflow_evaluate_movement",
    "WorkflowFinetuneICONRegistration": "workflow_finetune_icon_registration",
    "WorkflowFitStatisticalModelToPatient": "workflow_fit_statistical_model_to_patient",
    "WorkflowInferMovement": "workflow_infer_movement",
    "WorkflowInferPhysicsNeMo": "workflow_infer_physicsnemo",
    "WorkflowReconstruct4D": "workflow_reconstruct_4d",
    "WorkflowTrainPhysicsNeMo": "workflow_train_physicsnemo",
    "distributed_context": "process_physicsnemo",
}

__all__ = [
    "TISSUES",
    "AnatomyGroup",
    "AnatomyTaxonomy",
    "ConvertFieldsToUSD",
    "ConvertImage4DTo3D",
    "ConvertImageToUSD",
    "ConvertVTKToUSD",
    "DistributedContext",
    "DownloadData",
    "EvaluateMovementBase",
    "EvaluateMovementDukeHeart",
    "EvaluateMovementLung",
    "InferPhysicsNeMoBase",
    "InferPhysicsNeMoMGN",
    "InferPhysicsNeMoMLP",
    "MONAIPhysioBase",
    "MovementGroundTruth",
    "ProcessFlowBoundaries",
    "ProcessImages",
    "ProcessLabelmaps",
    "ProcessLandmarks",
    "ProcessMeshKernels",
    "ProcessPhysicsNeMo",
    "ProcessSurfaceMesh",
    "ProcessTests",
    "ProcessTransforms",
    "ProcessUSD",
    "ProcessUSDAnatomy",
    "ProcessVolumetricMesh",
    "ProgressCallback",
    "RegisterImagesANTS",
    "RegisterImagesBase",
    "RegisterImagesChain",
    "RegisterImagesFireants",
    "RegisterImagesGreedy",
    "RegisterImagesGreedyICON",
    "RegisterImagesICON",
    "RegisterModelsBase",
    "RegisterModelsDistanceMaps",
    "RegisterModelsICP",
    "RegisterModelsICPITK",
    "RegisterModelsPCA",
    "RegisterTimeSeriesImages",
    "ReportEvaluateMovement",
    "SegmentAnatomyBase",
    "SegmentChestTotalSegmentator",
    "SegmentChestTotalSegmentatorWithContrast",
    "SegmentHeartSimpleware",
    "SegmentHeartSimplewareTrimmedBranches",
    "SegmentNVSegmentCT",
    "SegmentNVSegmentCTMRI",
    "Tissue",
    "TissueProperty",
    "TrainPhysicsNeMoBase",
    "TrainPhysicsNeMoMGN",
    "TrainPhysicsNeMoMLP",
    "TrainPhysicsNeMoPhysicsInformedMotion",
    "WarpCuDssFactor",
    "WarpFlowBase",
    "WarpFlowLB",
    "WarpFlowNS",
    "WarpFluidStructureLB",
    "WarpFluidStructureNS",
    "WarpHyperelasticWall",
    "Windkessel",
    "WorkflowConvertImageToUSD",
    "WorkflowConvertImageToVTK",
    "WorkflowConvertVTKToUSD",
    "WorkflowCreateMeanSurface",
    "WorkflowCreateStatisticalModel",
    "WorkflowEvaluateMovement",
    "WorkflowFinetuneICONRegistration",
    "WorkflowFitStatisticalModelToPatient",
    "WorkflowInferMovement",
    "WorkflowInferPhysicsNeMo",
    "WorkflowReconstruct4D",
    "WorkflowTrainPhysicsNeMo",
    "distributed_context",
]

# Out of sight of type checkers, which would take any name for a public one.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        return lazy_attribute(__name__, _MODULE_OF, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
