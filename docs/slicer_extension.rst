===================
3D Slicer Extension
===================

Select MONAI Physio capabilities are available in `3D Slicer
<https://www.slicer.org/>`_ through the **MONAIPhysio** extension, so they can be
used from a graphical interface, without writing Python. The extension is
developed in its own repository, `monai-physio-slicer
<https://github.com/Project-MONAI/monai-physio-slicer>`_, and calls the same
``monai-physio`` package this documentation describes.

.. important::

   The extension is experimental. Like MONAI Physio itself, it is a research
   and visualization tool, not a medical device, and must not be used for
   diagnosis, treatment planning, or clinical decision-making.

Modules
=======

The extension adds these modules to Slicer's **Simulation** category:

**MONAI Physio USD Export**
   Writes Slicer surface models, or tetrahedral or hexahedral meshes made from
   them, to an OpenUSD file for Omniverse, with Slicer's display colors or
   MONAI Physio's anatomy materials. Related: Tutorial 5.

   .. figure:: assets/2026.12.07-SlicerExportToOV.gif
      :alt: Lung and heart motion in 3D Slicer beside the exported USD in Omniverse
      :width: 480px

      Motion simulated in Slicer, and its exported USD playing in Omniverse.

**MONAI-Physio Simulation**
   Predicts one breath, one heartbeat, or both together from a single chest CT.
   The moving surfaces, and optionally the warped 4D CT, load as Slicer
   sequences, with an animated USD file for Omniverse. Related: Tutorials 00
   and 13.

   .. figure:: assets/2026.12.07-MONAIPhysioSlicer-5s.gif
      :alt: Simulated heart and lung motion on a chest CT in 3D Slicer
      :width: 480px

      Combined heart and lung motion simulated from one chest CT.

**MONAI-Physio Aortic Flow**
   Simulates blood flow in the aorta of a chest CT, driven by its simulated
   heartbeat: 1D, 3D with a rigid wall, or 3D with a moving wall. The results
   load as Slicer sequences. Related: Tutorials 19 to 21.

   .. figure:: assets/2026.12.18-SlicerAortaFlow-1080p.gif
      :alt: Simulated aortic blood flow and heart motion in 3D Slicer
      :width: 480px

      Aortic flow driven by the simulated heartbeat.

The aortic flow module is currently only in the extension for the Slicer
Preview Release. The extension for Slicer 5.10 and 5.12 has the other two.

The rest of MONAI Physio, such as building shape models, finetuning
registration, and training and evaluating surrogates, is available from Python
and the command line; see :doc:`tutorials` and :doc:`cli_scripts/overview`.

Install
=======

1. In Slicer 5.10 or newer, open the **Extensions Manager**, install
   **MONAIPhysio**, and restart Slicer.
2. Open one of the modules above from the **Simulation** category.
3. Click **Set up MONAI-Physio in Slicer...**, or, in the aortic flow module,
   **Set up MONAI-Physio for Flow Simulation**. After asking for confirmation,
   it installs PyTorch and ``monai-physio`` into Slicer's own Python, a download
   of several GB. Restart Slicer if asked to.

There is no need to follow :doc:`installation` first: Slicer does not use the
``monai-physio`` of another Python environment.

The simulations need an NVIDIA GPU with 16 GB of memory or more, and moving-wall
aortic flow needs 32 GB. Exporting surfaces to USD needs no GPU. Some of the
segmentation models that the simulations download are licensed for
non-commercial use only. The `extension's README
<https://github.com/Project-MONAI/monai-physio-slicer#readme>`_ gives the full
requirements, downloads, licenses and step-by-step instructions for each module.

Getting Help
============

Report problems with the extension's modules or setup in the `monai-physio-slicer
issues <https://github.com/Project-MONAI/monai-physio-slicer/issues>`_. To view
the exported USD files, see :doc:`viewing_usd`.
