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

__version__ = "2026.11.2"

import importlib.metadata as _importlib_metadata
import importlib.util as _importlib_util
import warnings as _warnings

if _importlib_util.find_spec("cupy") is None:
    _warnings.warn(
        "CuPy is not installed - GPU-accelerated mesh operations will fall "
        "back to NumPy and run significantly slower. Every workflow still "
        "runs. Re-install with uv to get CuPy and CUDA-enabled PyTorch in one "
        "step (pip alone will not select the correct CUDA wheel):\n"
        '  uv pip install "monai-physio[cuda12]" --torch-backend=cu128 '
        "-f https://data.pyg.org/whl/torch-2.11.0+cu128.html",
        UserWarning,
        stacklevel=2,
    )

try:
    _installer = _importlib_metadata.distribution("monai-physio").read_text("INSTALLER")
except _importlib_metadata.PackageNotFoundError:
    _installer = None
if _installer is not None and _installer.strip() == "pip":
    _warnings.warn(
        "monai-physio was installed with pip, which selects the PyTorch CUDA "
        "wheel manually and needs a separate PyTorch install step (see the "
        "installation guide). uv does it in one command:\n"
        '  uv pip install "monai-physio[cuda12]" --torch-backend=cu128 '
        "-f https://data.pyg.org/whl/torch-2.11.0+cu128.html",
        UserWarning,
        stacklevel=2,
    )

# Data processing utilities
from .anatomy_taxonomy import AnatomyGroup, AnatomyTaxonomy
from .convert_image_4d_to_3d import ConvertImage4DTo3D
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
    ProcessPhysicsNemo,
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
from .visualize_flow_fields_base import VisualizeFlowFieldsBase
from .visualize_flow_fields_ns import VisualizeFlowFieldsNS
from .warp_cudss_factor import WarpCuDssFactor
from .warp_flow_base import WarpFlowBase
from .warp_flow_ns import WarpFlowNS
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
from .workflow_reconstruct_highres_4d_ct import WorkflowReconstructHighres4DCT
from .workflow_train_physicsnemo import WorkflowTrainPhysicsNeMo

__all__ = [
    "AnatomyGroup",
    "AnatomyTaxonomy",
    "ConvertImage4DTo3D",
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
    "ProcessPhysicsNemo",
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
    "TrainPhysicsNeMoBase",
    "TrainPhysicsNeMoMGN",
    "TrainPhysicsNeMoMLP",
    "TrainPhysicsNeMoPhysicsInformedMotion",
    "VisualizeFlowFieldsBase",
    "VisualizeFlowFieldsNS",
    "WarpCuDssFactor",
    "WarpFlowBase",
    "WarpFlowNS",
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
    "WorkflowReconstructHighres4DCT",
    "WorkflowTrainPhysicsNeMo",
    "distributed_context",
]
