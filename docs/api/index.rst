====================
API Reference
====================

Complete API documentation for MONAI Physio modules.

This section provides detailed documentation for all MONAI Physio classes, functions, and modules organized by functionality.

.. toctree::
   :maxdepth: 2
   :caption: Core Modules

   base
   workflows
   segmentation/index
   registration/index
   model_registration/index
   physicsnemo/index
   usd/index
   blood_flow
   view
   utilities/index
   cli/index

Quick Navigation
================

By Category
-----------

**Core Classes**
   * :class:`~monai_physio.MONAIPhysioBase` - Base class for all components

**Workflows**
   * :class:`~monai_physio.WorkflowConvertImageToUSD` - CT time series to animated USD
   * :class:`~monai_physio.WorkflowConvertImageToVTK` - Segmentation to VTK surfaces
   * :class:`~monai_physio.WorkflowConvertVTKToUSD` - Meshes to USD
   * :class:`~monai_physio.WorkflowReconstruct4D` - 4D reconstruction
   * :class:`~monai_physio.WorkflowFinetuneICONRegistration` - Finetune ICON on your cohort
   * :class:`~monai_physio.WorkflowCreateMeanSurface` - Unbiased mean surface / atlas
   * :class:`~monai_physio.WorkflowCreateStatisticalModel` - Create PCA statistical shape model
   * :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` - Fit the model to a patient

**AI Surrogates (PhysicsNeMo)**
   * :class:`~monai_physio.WorkflowTrainPhysicsNeMo` - Train a mesh-stage model
   * :class:`~monai_physio.WorkflowInferPhysicsNeMo` - Predict per-point targets
   * :class:`~monai_physio.WorkflowInferMovement` - Turn predictions back into geometry
   * :class:`~monai_physio.WorkflowEvaluateMovement` - Score predictions against the acquired frames
   * :class:`~monai_physio.TrainPhysicsNeMoPhysicsInformedMotion` - Train against a neo-Hookean strain energy as well as displacement

**Segmentation**
   * :class:`~monai_physio.SegmentAnatomyBase` - Base segmentation class
   * :class:`~monai_physio.SegmentChestTotalSegmentator` - TotalSegmentator
   * :class:`~monai_physio.SegmentChestTotalSegmentatorWithContrast` - TotalSegmentator for contrast-enhanced CT
   * :class:`~monai_physio.SegmentHeartSimpleware` - Simpleware cardiac segmentation
   * :class:`~monai_physio.SegmentHeartSimplewareTrimmedBranches` - Simpleware with trimmed great vessels
   * :class:`~monai_physio.SegmentNVSegmentCTMRI` - NV-Segment-CTMR, CT *and* MRI
   * :class:`~monai_physio.SegmentNVSegmentCT` - NV-Segment-CT, CT only

**Image Registration**
   * :class:`~monai_physio.RegisterImagesBase` - Base registration class
   * :class:`~monai_physio.RegisterImagesANTS` - ANTs registration
   * :class:`~monai_physio.RegisterImagesGreedy` - Greedy classical deformable registration
   * :class:`~monai_physio.RegisterImagesICON` - Icon deep learning registration
   * :class:`~monai_physio.RegisterImagesChain` - Run registrations back to back
   * :class:`~monai_physio.RegisterImagesGreedyICON` - Greedy then ICON, as a preset chain
   * :class:`~monai_physio.RegisterTimeSeriesImages` - 4D time series registration

**Model Registration**
   * :class:`~monai_physio.RegisterModelsICP` - Iterative Closest Point
   * :class:`~monai_physio.RegisterModelsICPITK` - ICP with ITK
   * :class:`~monai_physio.RegisterModelsDistanceMaps` - Distance map-based
   * :class:`~monai_physio.RegisterModelsPCA` - PCA-based registration

**Blood Flow (Warp)**
   * :class:`~monai_physio.ProcessFlowBoundaries` - Smoothed periodic inlet flow and the mmHg unit
   * :class:`~monai_physio.Windkessel` - Three-element (RCR) outlet model
   * :class:`~monai_physio.WarpFlowBase` - Interface of the Warp flow solvers
   * :class:`~monai_physio.WarpFlowNS` - GPU incompressible Navier-Stokes (NS) on tetrahedra
   * :class:`~monai_physio.WarpCuDssFactor` - GPU sparse direct factorization with cuDSS
   * :class:`~monai_physio.WarpHyperelasticWall` - Prestressed Neo-Hookean vessel wall
   * :class:`~monai_physio.WarpFluidStructureNS` - Two-way fluid-structure coupling
   * :class:`~monai_physio.view.RecordUSD` - Screenshots and movies of a flow USD file
   * ``monai_physio.aorta`` (needs the ``[aorta]`` extra):
     :class:`~monai_physio.aorta.AortaProcessGeometry`,
     :class:`~monai_physio.aorta.AortaFlowParameters`,
     :class:`~monai_physio.aorta.AortaProcessFlow`,
     :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowBase`,
     :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow1DNS`,
     :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DBase`,
     :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DNS`,
     :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSINS`,
     :class:`~monai_physio.aorta.AortaVisualizeFlow` and
     :class:`~monai_physio.aorta.AortaVisualizeFlowNS` - aortic blood
     flow from an aorta labelmap

**USD Tools**
   * :mod:`~monai_physio.process_usd` - USD file utilities
   * :mod:`~monai_physio.process_usd_anatomy` - Anatomical structure tools
   * :class:`~monai_physio.ConvertVTKToUSD` - VTK to USD conversion
   * :class:`~monai_physio.ConvertImageToUSD` - 3D and 4D medical images in USD files
   * :class:`~monai_physio.ConvertFieldsToUSD` - Velocity and displacement fields in
     USD files

Module Index
============

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
