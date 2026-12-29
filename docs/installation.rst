============
Installation
============

This guide covers the installation of MONAI Physio and its dependencies.

Prerequisites
=============

System Requirements
-------------------

* **Python**: 3.11, 3.12, or 3.13
* **GPU**: NVIDIA GPU of compute capability 7.5 (Turing) or newer, with a
  driver for CUDA 13.2 or newer, required.
  Surface extraction, segmentation, and the AI surrogates run on the GPU;
  there is no CPU-only mode.
* **RAM**: 16GB minimum (32GB+ recommended for large datasets)
* **Storage**: 10GB+ for package and model weights
* **Visualization**: NVIDIA Omniverse (optional, for USD visualization)

Software Dependencies
---------------------

Installed with MONAI Physio:

* **Medical Imaging**: ITK, MONAI, nibabel, PyVista
* **AI/ML**: transformers, MONAI (PyTorch itself is installed first; see below)
* **AI surrogates**: PhysicsNeMo (``nvidia-physicsnemo``), torch-geometric
* **Fluid simulation**: NVIDIA Warp (``warp-lang``)
* **Registration**: icon-registration, unigradicon
* **Visualization**: USD-core, PyVista
* **Segmentation**: TotalSegmentator

Installing
==========

Create and activate a virtual environment first (``python -m venv .venv``,
then ``source .venv/bin/activate`` on Linux or ``.venv\Scripts\activate`` on
Windows). Then install, in this order:

**1. PyTorch for your GPU.** Pick the command for your platform and CUDA
version from the `PyTorch selector <https://pytorch.org/get-started/locally/>`_.
MONAI Physio is built and tested against CUDA 13.2, for example:

.. code-block:: bash

   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

MONAI Physio uses whichever PyTorch is installed; installing it first is what
gives you a CUDA build (``pip install monai-physio`` alone takes PyTorch from
PyPI, which is CPU-only on Windows).

**2. cuDSS - for fluid simulation** (:class:`~monai_physio.WarpFlowNS`,
:class:`~monai_physio.WarpFluidStructureNS` and Tutorials 20 and 21). Install
the wheel for the CUDA major version of your PyTorch (``torch.version.cuda``):

.. code-block:: bash

   pip install nvidia-cudss-cu13    # or nvidia-cudss-cu12 for a CUDA 12 PyTorch

The CUDA 13 wheel needs NVIDIA driver R580 or newer. MONAI Physio looks for
cuDSS in the installed wheels and then on the system library search path. To
use a cuDSS installed elsewhere, such as by NVIDIA's standalone installer, set
the ``CUDSS_LIBRARY`` environment variable to its shared library file
(``cudss64_<n>.dll`` on Windows, ``libcudss.so.<n>`` on Linux). To check
which library MONAI Physio will load:

.. code-block:: bash

   python -c "from monai_physio import WarpCuDssFactor; print(WarpCuDssFactor.find_library())"

**3. MONAI Physio:**

.. code-block:: bash

   pip install monai-physio

Skip step 2 if you do not need fluid simulation; the rest of MONAI Physio
runs without it, and the features that need it say so when called.

The AI surrogates (Tutorials 9 to 15, 17 and 18) need nothing beyond these
steps. PhysicsNeMo's MeshGraphNet calls ``torch_scatter``, a compiled extension
with no wheel for CUDA 13; MONAI Physio supplies the one function MeshGraphNet
uses as a pure-PyTorch implementation, so no ``torch-scatter`` install or build
is needed. A real, loadable ``torch-scatter`` already in the environment is
used instead.
``uv pip`` can be used in place of ``pip`` in every step.

Optional extras
---------------

* ``[aorta]`` - the aortic blood-flow subpackage ``monai_physio.aorta``
  (Tutorials 19 to 21): ``scikit-image`` for the aorta centerline plus the
  ``[netgen]`` extra for the lumen and wall meshes. ``import monai_physio``
  does not import the subpackage; import its classes from
  ``monai_physio.aorta``. Install with ``pip install "monai-physio[aorta]"``;
  Tutorials 20 and 21 also need cuDSS (step 2). It cannot install on Linux
  aarch64, where ``netgen-mesher`` publishes no wheel.
* ``[netgen]`` - ``netgen-mesher`` (LGPL-2.1), needed only by
  :meth:`~monai_physio.ProcessVolumetricMesh.extract_label_tetrahedra_netgen` for
  unstructured tetrahedral meshes. Wheels cover Windows x64, Linux x86_64, and
  macOS; there is none for Linux aarch64. Install with
  ``pip install "monai-physio[netgen]"``.
* ``[view]`` - the Newton viewer ``monai-physio-view`` and
  ``monai_physio.view.viewer_newton.ViewerNewton`` (``newton``, ``pyglet``,
  ``imgui-bundle``), for a quick look at time-sampled USD with OpenGL
  (``monai-physio-view``)
  and the screenshots and movies of USD files with
  :class:`~monai_physio.view.RecordUSD` (Tutorials 19-23).
  ``import monai_physio`` does not import ``monai_physio.view``. See
  :doc:`viewing_usd`. Install with ``pip install "monai-physio[view]"``.
* ``[view-rtx]`` - adds the ray-traced renderer of
  ``monai-physio-view --rtx``: the
  pre-release, NVIDIA-licensed ``ovrtx`` and ``ovstage`` packages. It needs an
  RTX-capable NVIDIA GPU (GeForce RTX 3070 class or newer) and a recent
  driver; its first run compiles shaders for up to several minutes, which
  ``monai-physio-view --rtx --prepare`` does beforehand. See the
  `ovrtx driver requirements
  <https://nvidia-omniverse.github.io/ovrtx/0.7.0/driver_requirements.html>`_.
* ``[dev]`` - development, test and documentation tooling plus ``[aorta]``
  (and through it ``[netgen]``) and ``[view]``, for source installs; see below.

Installing from Source
-----------------------

**Step 1: Clone the repository**

.. code-block:: bash

   git clone https://github.com/Project-MONAI/monai-physio.git
   cd monai-physio

**Step 2: Create virtual environment**

.. tabs::

   .. tab:: Linux/macOS

      .. code-block:: bash

         python -m venv venv
         source venv/bin/activate

   .. tab:: Windows

      .. code-block:: bash

         python -m venv venv
         venv\Scripts\activate

**Step 3: Install PyTorch and cuDSS** as in steps 1 and 2 of
`Installing`_ above. The full test suite uses both.

**Step 4: Install MONAI Physio**

A source install implies running tests and building docs, so use the ``dev``
extra:

.. code-block:: bash

   pip install -e ".[dev]"

``dev`` includes ``[aorta]`` and ``[netgen]``, so it cannot install on Linux
aarch64, where ``netgen-mesher`` publishes no wheel. There, run
``pip install -e .`` and install the tools listed under *Development Tools*
below that you need; the netgen and aorta tests skip without ``netgen-mesher``.

Development Tools
==================

The ``dev`` extra - which also pulls in the ``aorta`` and ``netgen`` extras so
the netgen meshing and aorta tests can run - provides:

* **ruff** (linting and formatting)
* **mypy** (type checking)
* **pytest, pytest-cov, pytest-xdist** (testing)
* **pre-commit** (git hooks for automatic checks)
* **sphinx** and extensions (documentation)

ICON registration and fine-tuning
================================

Registration and fine-tuning use the published packages
``icon-registration>=1.1.9`` and ``unigradicon>=1.0.6``. The
``unigradicon.finetuning.finetune`` module is included in uniGradICON 1.0.6;
no branch checkout or local package patch is required. Both packages are
installed by the standard MONAI Physio commands above.

To update an environment that previously used the fine-tuning branch:

.. code-block:: bash

   pip install --upgrade "icon-registration>=1.1.9" "unigradicon>=1.0.6"
   python -m unigradicon.finetuning.finetune --help

Remove an old uniGradICON source directory from ``PYTHONPATH`` if it shadows
the installed package. Leave ``WorkflowFinetuneICONRegistration``'s
``unigradicon_src_path`` unset for the published package; that optional argument
remains available for intentional source development. Existing workflow calls
and checkpoint paths are unchanged.

Verify Installation
===================

After installation, verify that MONAI Physio is correctly installed:

.. code-block:: python

   import monai_physio
   from monai_physio import WorkflowConvertImageToUSD

   print(f"MONAI Physio version: {monai_physio.__version__}")
   print(WorkflowConvertImageToUSD.__name__)

Expected output:

.. code-block:: text

   MONAI Physio version: {{ mphysio_project_version }}
   WorkflowConvertImageToUSD

Command-Line Tools
==================

MONAI Physio installs eleven command-line tools, each prefixed
``monai-physio-``. There is no bare ``monai_physio`` command; check the install
with any one of them:

.. code-block:: bash

   # Check CLI is available
   monai-physio-download-data --help
   monai-physio-convert-image-to-usd --help

See :doc:`cli_scripts/overview` for the full list.

GPU Setup
=========

CUDA Installation
-----------------

The PyTorch, cuDSS and Warp wheels bring their own CUDA runtime libraries;
only the NVIDIA driver is needed to run MONAI Physio. The CUDA Toolkit is not
required. To install it anyway, download it from
`NVIDIA's website <https://developer.nvidia.com/cuda-downloads>`_, then
verify:

.. code-block:: bash

   nvcc --version
   nvidia-smi

Optional External Software
--------------------------

One segmentation and meshing backend is not a Python dependency and cannot be
installed with pip:

* **Synopsys Simpleware Medical** - required by
  :class:`~monai_physio.SegmentHeartSimpleware` and
  :class:`~monai_physio.SegmentHeartSimplewareTrimmedBranches` (ASCardio
  module), and therefore by Tutorial 13, which uses Simpleware to segment the
  heart; and by
  :meth:`~monai_physio.ProcessVolumetricMesh.extract_label_tetrahedra_simpleware`
  (+FE Free module) for tetrahedral meshing. It needs a local installation
  licensed for whichever of those modules is used; see
  :doc:`api/segmentation/simpleware` and
  :doc:`api/utilities/process_volumetric_mesh`. The default executable path is
  ``C:/Program Files/Synopsys/Simpleware Medical/Y-2026.03/ConsoleSimplewareMedical.exe``;
  override it with ``set_simpleware_executable_path()`` on either class.
  Everything else in the toolkit runs without it, and the
  ``requires_simpleware`` tests skip cleanly when it is absent.

PyTorch with CUDA
-----------------

To verify that the installed PyTorch is a CUDA build that runs on your GPU:

.. code-block:: python

   import torch
   print(f"PyTorch version: {torch.__version__}")
   print(f"CUDA available: {torch.cuda.is_available()}")
   print(f"CUDA version: {torch.version.cuda}")
   print(torch.ones(1, device="cuda") + 1)  # fails if the build lacks kernels for this GPU

Troubleshooting
===============

Common Issues
-------------

**Issue: CUDA out of memory**

Solution: Reduce batch sizes or process smaller images. Most MONAI Physio functions work with limited GPU memory.

**Issue: Import errors for ITK or VTK**

Solution: These packages sometimes require system dependencies. On Ubuntu:

.. code-block:: bash

   sudo apt-get update
   sudo apt-get install libgl1-mesa-glx libglib2.0-0

**Issue: TotalSegmentator download fails**

Solution: TotalSegmentator downloads models on first use. Ensure you have:

* Stable internet connection
* Sufficient disk space (~2GB for models)
* Write permissions in the cache directory

**Issue: USD files not rendering in Omniverse**

Solution:

1. Ensure NVIDIA Omniverse is installed
2. Set the viewport renderer to RTX and switch to the scene's
   ``/World/Camera``; see :doc:`viewing_usd`
3. Verify file paths are accessible to Omniverse

Getting Help
------------

If you encounter issues:

1. Check the :doc:`troubleshooting` guide
2. Search `GitHub Issues <https://github.com/Project-MONAI/monai-physio/issues/views/MDQ6VmlldzQ2MDQ2>`_
3. Open a new issue with:

   * Python version
   * CUDA version
   * Error messages
   * Minimal code to reproduce

Next Steps
==========

* Continue to :doc:`quickstart` for your first MONAI Physio workflow
* Explore :doc:`tutorials` for runnable, workflow-by-workflow examples
* Read :doc:`cli_scripts/overview` for detailed command-line workflows
