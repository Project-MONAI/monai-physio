.. _simulation_ecosystem:

=============================================
Simulation Ecosystem and Open Data
=============================================

MONAI Physio is meant to be a common platform for personalized physiological
simulation, not a single simulator. Physiology is simulated, imaged and learned
with many complementary methods, built by different communities, and no one of
them covers every organ, scale or question. MONAI Physio welcomes
contributions from all of them: to use existing simulation technologies,
develop new simulation methods, generate training datasets, train AI models,
personalize simulations and evaluate predictions.

.. note::

   The projects named below are examples of complementary approaches. Unless
   a section says otherwise, none is a dependency of MONAI Physio, none is
   integrated, and none implies a collaboration or endorsement.
   Interoperability with several of them is a roadmap objective
   (`#238 <https://github.com/Project-MONAI/monai-physio/issues/238>`_).
   The repository's own methods are the statistical shape models, AI motion
   surrogates and GPU flow solvers described in
   :doc:`personalized_simulation`.

Learning physiology from simulations
====================================

Different simulation approaches provide different information and rest on
different modeling assumptions. Methods in one row of the table do not have
the same capabilities, and the table is a starting point, not a catalog.

.. list-table::
   :widths: 22 38 40
   :header-rows: 1

   * - Simulation approach
     - Representative technologies
     - Potential contribution
   * - Computational anatomical phantoms
     - `XCAT <https://cvit.duke.edu/resources>`_ and related dynamic
       phantoms (available by request or license)
     - Anatomical variability, motion and synthetic imaging with known
       ground truth
   * - Integrated cardiac modeling
     - `CardioForger <https://github.com/Ahus-AIM/CardioForger>`_,
       `PyAnsys-Heart <https://github.com/ansys/pyansys-heart>`_
       (archived by its maintainers in 2026; built on the commercial LS-DYNA
       solver),
       `CardioMechanics <https://github.com/KIT-IBT/CardioMechanics>`_
     - Cardiac anatomy, activation, mechanics, circulation and function
   * - Cardiac electrophysiology
     - `openCARP <https://opencarp.org>`_ (academic public license),
       CardioMechanics
     - Electrical propagation and activation patterns
   * - Cardiac mechanics on general finite-element platforms
     - `fenicsx-pulse <https://github.com/finsberg/fenicsx-pulse>`_ and
       `fenicsx-ldrb <https://github.com/finsberg/fenicsx-ldrb>`_
       (FEniCSx), `FEBio <https://febio.org>`_
     - Myocardial mechanics, fiber architecture and constitutive models
   * - Tissue and device mechanics
     - `FEBio <https://febio.org>`_,
       `FEBio-Warp <https://github.com/JolleyLab/FEBio-Warp-Python>`_
       (early stage), `SOFA <https://www.sofa-framework.org>`_
     - Tissue deformation, contact and device interaction
   * - Cardiovascular and respiratory flow
     - `SimVascular <https://github.com/SimVascular/SimVascular>`_ and
       `svMultiPhysics <https://github.com/SimVascular/svMultiPhysics>`_,
       `CRIMSON <https://www.crimson.software>`_,
       `OpenFOAM <https://www.openfoam.org>`_
     - Hemodynamics, pressure, flow and wall mechanics
   * - Accelerated numerical simulation
     - `NVIDIA Warp <https://github.com/NVIDIA/warp>`_,
       `Newton <https://github.com/newton-physics/newton>`_,
       `XLB <https://github.com/Autodesk/XLB>`_ (lattice Boltzmann)
     - GPU-accelerated and, where supported, differentiable simulation
   * - Medical image formation
     - Ultrasound: `k-Wave <http://www.k-wave.org>`_,
       `Field II <http://field-ii.dk>`_,
       `SIMUS and MUST <https://www.biomecardio.com/MUST/>`_.
       CT: `ASTRA <https://astra-toolbox.com>`_,
       `TIGRE <https://github.com/CERN/TIGRE>`_.
       Nuclear: `OpenGATE <https://github.com/OpenGATE>`_.
       MRI: `MRzero <https://github.com/MRsources/MRzero-Core>`_,
       `JEMRIS <https://github.com/jemris/jemris>`_.
       Multimodal: CardioForger.
     - Simulated observations and acquisition variability. Which of them
       provide gradients is a research question, not an assumption.
   * - Physiological AI
     - `PhysicsNeMo <https://github.com/NVIDIA/physicsnemo>`_,
       `MONAI <https://github.com/Project-MONAI/MONAI>`_, `PyTorch <https://pytorch.org>`_;
       neural operators, graph networks, physics-informed networks and
       generative models
     - Learned inference, surrogates and physics-informed training

Using several simulators together lets researchers:

* expand physiological and anatomical diversity;
* generate reference quantities that cannot be measured in patients;
* combine complementary levels of fidelity;
* investigate how uncertainty arises from modeling assumptions;
* develop AI models that transfer between simulators;
* evaluate models on a simulation method they were not trained on; and
* find where simulation and clinical measurements disagree.

The last two matter because a simulated reference is conditional on the
assumptions of the model that produced it. Comparing frameworks reveals
systematic biases that a single simulator cannot. See :doc:`training` for how
training across simulators is proposed to work, including leave-one-simulator-out
evaluation, and `#165
<https://github.com/Project-MONAI/monai-physio/issues/165>`_ for validation
against independent simulators.

Exchanging results
------------------

To use data from several simulators, MONAI Physio proposes common, documented
representations of anatomy and tissue classes, meshes, grids and implicit
representations, coordinate systems and units, material and physiological
parameters, boundary and initial conditions, temporal sampling, deformation,
velocity and pressure fields, electrical activation and signals, imaging
acquisition geometry, simulated images with their reference quantities, and
solver configuration, provenance and uncertainty. The aim is modular adapters
and file-based exchange, so that data produced by a simulator can be used
without installing it (`#238
<https://github.com/Project-MONAI/monai-physio/issues/238>`_). The proposed
:doc:`USDMedical schema <developer/usd_medical_schema>` (`#223
<https://github.com/Project-MONAI/monai-physio/issues/223>`_) is one such
representation, under community review. It is not meant to be the only format:
large numerical arrays and training data can stay in formats better suited to
them, and be referenced.

Reproducibility, licensing and provenance
-----------------------------------------

Simulators, anatomies and generated data carry different terms. Among the
projects above are permissive licenses, copyleft licenses (GPL, LGPL and AGPL),
academic-use licenses, commercial or request-only access, and data with
non-commercial or no-training restrictions. A license that permits running a
simulator does not necessarily permit redistributing its outputs, using its
meshes to train models, or bundling its code. MONAI Physio does not
incorporate third-party code, meshes or data unless their license allows it,
and does not assume that generated data can be redistributed under the license
of MONAI Physio or of a dataset. Datasets should record the anatomy source and
license, simulator and version, parameters, random seeds and rendering
settings, so that they can be regenerated and their terms traced.

Open-H-4DPhysio
===============

`Open-H-4DPhysio <https://github.com/open-h/open-h-4dphysio>`_ is a
complementary open-data initiative for physiological AI research, sponsored
by NVIDIA, that is collecting cardiac and respiratory motion data, including
real patient and simulated cases, with 4D CT, MRI and ultrasound prioritized.
Its tooling defines a submission layout specification, and its data is
planned for release on Hugging Face under the `OpenMDW <https://openmdw.ai/>`_
license. Its repository states that the intended uses include training and
validating physics-informed and generative AI models, detecting imaging
biomarkers that inform patient-specific physics parameters, and simulating
signals and motion artifacts.

Such a resource can provide real time-resolved imaging, derived anatomical
models, motion and deformation fields, simulated physiological datasets and
multimodal observations for training and for independent validation, and it
invites contributions of both clinical datasets and simulation methods from
different groups. MONAI Physio aims to provide methods for loading,
processing, analyzing, modeling and learning from such resources.
Consistent data conventions across simulation frameworks make that practical.

MONAI Physio does not yet contain code that reads Open-H-4DPhysio data.
Compatibility with its conventions is part of the proposed training
infrastructure (`#236
<https://github.com/Project-MONAI/monai-physio/issues/236>`_). Not every
contributed dataset is available yet, and the redistribution and training
rights of different contributions need not be the same; consult the terms of
each dataset.

Technologies and their scientific roles
=======================================

.. list-table::
   :widths: 22 44 34
   :header-rows: 1

   * - Technology
     - Scientific role
     - Status in MONAI Physio
   * - `MONAI <https://github.com/Project-MONAI/MONAI>`_
     - Medical image analysis, data processing and AI workflows
     - Dependency (segmentation and image processing)
   * - `PyTorch <https://pytorch.org>`_
     - Training, inference and automatic differentiation
     - Dependency (installed by the user to match the GPU)
   * - NVIDIA CUDA
     - Accelerated scientific computation
     - Required (NVIDIA GPU)
   * - `NVIDIA Warp <https://github.com/NVIDIA/warp>`_
     - GPU-accelerated numerical methods; kernels can be made differentiable
       (`differentiability guide
       <https://nvidia.github.io/warp/stable/user_guide/differentiability.html>`_)
     - Dependency: the blood-flow solvers. The repository does not yet use
       its differentiation capabilities (`#235
       <https://github.com/Project-MONAI/monai-physio/issues/235>`_)
   * - `NVIDIA PhysicsNeMo <https://github.com/NVIDIA/physicsnemo>`_
     - Physics-informed AI, neural operators and surrogate modeling
     - Dependency: the motion surrogates (MeshGraphNet)
   * - `NVIDIA Newton <https://github.com/newton-physics/newton>`_
     - GPU physics simulation and interactive simulation research (a Linux
       Foundation project built on Warp)
     - Optional: the ``monai-physio-view`` viewer
   * - `NVIDIA cuDSS <https://developer.nvidia.com/cudss>`_
     - Accelerated sparse direct solvers (proprietary library)
     - Optional: the flow solvers
   * - `OpenUSD <https://openusd.org>`_ and USDMedical
     - Exchange of anatomy, simulation state, measurements and results
     - OpenUSD: dependency. USDMedical: proposal under community review
   * - `NVIDIA Omniverse <https://www.nvidia.com/en-us/omniverse/>`_
     - Interactive visualization and exploration of digital twins (NVIDIA
       license; not open source)
     - Optional: viewing the USD scenes (:doc:`viewing_usd`)
   * - `3D Slicer <https://slicer.org>`_
     - Medical imaging workflows and research applications
     - Separate extensions: :doc:`slicer_extension`
   * - `Open-H-4DPhysio <https://github.com/open-h/open-h-4dphysio>`_
     - Complementary data and validation resources
     - External initiative; no code dependency

MONAI Physio is open to other technologies as well. Roles above describe how
the repository uses a technology today, or why it is relevant, not a
requirement to use it.
