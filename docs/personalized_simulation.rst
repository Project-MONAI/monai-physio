.. _personalized_simulation:

===================================================
Personalized Physiological Simulation
===================================================

**Personalized physiological simulation from medical images** is the central
mission of MONAI Physio: an open-source platform for developing personalized
physiological digital twins from medical imaging, physiological AI and
accelerated numerical simulation.

A routine CT scan shows an individual's anatomy in detail, but not how that
anatomy moves, how blood moves through it, or how stiff and active its tissue
is. Those quantities govern physiology, and most of them cannot be measured
directly during routine care. MONAI Physio combines what can be learned from
populations and simulations with what can be observed in one patient, to
estimate those quantities and to predict how that person's physiology
behaves and responds.

.. note::

   MONAI Physio is a research toolkit. It is not validated for clinical use.
   This page separates what the repository does today from what is proposed.
   Proposed work is tracked in the :doc:`roadmap` and is not available yet.

Three scientific themes
=======================

**Learn physiology.** Learn relationships between anatomy, motion, function
and physiological parameters from real and simulated populations. Today:
statistical shape models and AI surrogates that predict cardiac and
respiratory motion from anatomy (Tutorials 6 to 18). See
:doc:`training`.

**Personalize physiology.** Estimate and refine physiological models using one
individual's anatomy, images and physiological observations. Today: fitting
shape models to a patient and predicting that patient's motion from a single
scan (Tutorials 7, 12 and 13). Refining a simulation by comparing predicted
with observed images and signals is a roadmap objective
(`#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_).

**Predict physiology.** Investigate how physiological systems respond to
changing conditions, disease, medical devices and alternative interventions.
Today: GPU blood-flow simulation in the aorta, with and without a moving wall
(Tutorials 19 to 24). Prediction for interventions and devices, and
quantifying the accuracy and uncertainty of such predictions, are roadmap
objectives (`#165 <https://github.com/Project-MONAI/monai-physio/issues/165>`_,
`#221 <https://github.com/Project-MONAI/monai-physio/issues/221>`_).

Questions MONAI Physio is built to answer
=========================================

.. list-table::
   :widths: 45 55
   :header-rows: 1

   * - Question
     - Where it stands
   * - How does this patient's heart or lung move?
     - Available: Tutorials 00, 12 and 13 predict cardiac and respiratory
       motion from a static scan.
   * - What physiological information can be estimated from a routine CT?
     - Partly available: motion and organ shape (Tutorials 7 and 13). Which
       other quantities are recoverable is the subject of
       `#237 <https://github.com/Project-MONAI/monai-physio/issues/237>`_.
   * - How can sparse ultrasound observations improve a personalized motion
       model?
     - Proposed: `#237 <https://github.com/Project-MONAI/monai-physio/issues/237>`_,
       `#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_.
   * - Can tissue properties be estimated from observed deformation?
     - Proposed: `#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_.
       Tutorials 16 to 18 use a fixed tissue model to relate motion to stress.
   * - Can medical images inform patient-specific blood-flow simulations?
     - Partly available: Tutorials 19 to 24 simulate flow in an aorta
       segmented from a CT, driven by the heart's ejection and the patient's
       blood pressure. Calibrating flow against measured velocities is
       proposed.
   * - How much does a second imaging modality add?
     - Proposed: `#165 <https://github.com/Project-MONAI/monai-physio/issues/165>`_,
       `#237 <https://github.com/Project-MONAI/monai-physio/issues/237>`_.
   * - How can simulations help train AI when clinical reference measurements
       are unavailable?
     - Partly available: Tutorials 17 and 18 add physics to training.
       Generating and using simulated datasets is proposed:
       `#236 <https://github.com/Project-MONAI/monai-physio/issues/236>`_.
   * - How can researchers evaluate the effects of disease and alternative
       interventions?
     - Proposed: `#220 <https://github.com/Project-MONAI/monai-physio/issues/220>`_,
       `#221 <https://github.com/Project-MONAI/monai-physio/issues/221>`_.
   * - How accurately does a simulation reproduce an individual's observed
       physiology?
     - Partly available: Tutorials 11 and 15 score motion against images.
       Validation against patient observations, with uncertainty, is
       `#165 <https://github.com/Project-MONAI/monai-physio/issues/165>`_.

The personalized simulation workflow
====================================

Personalization is a loop. Population-level training provides the starting
point, and the patient's own observations refine it.

**Observe.** Acquire patient-specific anatomy and observations: CT, MRI,
ultrasound, ECG, respiratory traces and other measurements.

**Represent.** Build anatomical models, meshes, vascular networks and other
representations of the anatomy.

**Estimate.** Use trained AI models, statistical approaches and numerical
methods to estimate motion, tissue properties, physiological parameters, and
initial and boundary conditions.

**Simulate.** Predict physiological behavior with numerical simulation,
learned surrogate models or hybrids of the two.

**Compare and refine.** Compare simulated anatomy, function, images and
signals with the patient's observations, and adjust selected simulation
parameters to improve agreement.

**Explore and predict.** Investigate alternative conditions, interventions,
medical devices and disease progression.

.. code-block:: text

   Real patient data          Independent simulations
          |                            |
          +------------+---------------+
                       |
              AI model training                 (training time)
                       |
               Population models
                       |
   - - - - - - - - - - | - - - - - - - - - - - - - - - - - - - - - -
                       |                        (inference time)
   Patient observations|
          |            |
          +------------+
                       |
            Initial personalization  <------------------+
                       |                                |
            Physiological simulation                    |
                       |                                |
         Image and signal formation                     |
                       |                                |
         Compare with observations                      |
                       |                                |
                 Good enough? -- no -- Parameter refinement
                       |
                      yes
                       |
              Updated simulation
                       |
          Prediction and exploration

Where each stage stands in the repository:

.. list-table::
   :widths: 18 52 30
   :header-rows: 1

   * - Stage
     - Today
     - Proposed
   * - Observe, Represent
     - Segmentation, registration, statistical shape models, meshes, USD
       export (Tutorials 1 to 8).
     - Ultrasound, ECG and respiratory-trace inputs.
   * - Estimate
     - AI surrogates for motion (Tutorials 9 to 13, 17, 18).
     - Estimating tissue and flow parameters
       (`#237 <https://github.com/Project-MONAI/monai-physio/issues/237>`_).
   * - Simulate
     - Warp blood-flow solvers (Tutorials 19 to 24).
     - Flow surrogates
       (`#164 <https://github.com/Project-MONAI/monai-physio/issues/164>`_);
       other simulators
       (`#238 <https://github.com/Project-MONAI/monai-physio/issues/238>`_).
   * - Compare and refine
     - Scoring predicted motion against acquired frames (Tutorial 11).
     - Differentiable image formation and parameter estimation
       (`#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_).
   * - Explore and predict
     - Viewing results in OpenUSD, Omniverse and 3D Slicer.
     - Disease, intervention and device prediction
       (`#220 <https://github.com/Project-MONAI/monai-physio/issues/220>`_,
       `#221 <https://github.com/Project-MONAI/monai-physio/issues/221>`_).

Differentiable physiological simulation and patient-specific parameter estimation
==================================================================================

Routine clinical images provide detailed anatomy and selected observations of
function. Many quantities that govern physiological behavior, such as tissue
stiffness, contractility, activation and boundary conditions, are not
measured. MONAI Physio aims to combine information learned from populations
with observations from an individual patient to estimate and refine them.
Three capabilities work together, and having one does not give the others.

**Differentiable physiological simulation.** Compute how changes in geometry,
material properties, activation, boundary conditions and other physiological
parameters change the simulated function.

**Differentiable image and signal formation.** Compute how simulated anatomy
and function give rise to measurements: ultrasound images, Doppler
measurements, CT projections, MRI observations and physiological signals.
Differentiable *visualization* alone is not this.

**Patient-specific optimization.** Use the difference between predicted and
observed measurements to refine the underlying physiological model, while
accounting for uncertainty, physiological constraints and measurement error.

Simulators need not be differentiable. Where gradients are unavailable,
personalization can use numerical optimization, a differentiable surrogate of
the simulator, approximate gradients or other methods, and a surrogate's
gradients are checked against the simulator they approximate.

The objective
-------------

Let :math:`\theta` be the patient-specific physiological parameters,
:math:`S` a physiological simulation or learned surrogate, :math:`A` the
medical image or signal formation, :math:`\phi` the acquisition parameters,
:math:`y` the observed patient measurements and :math:`R` the physiological
constraints and prior knowledge. A representative personalization objective is

.. math::

   \theta^{*} = \arg\min_{\theta}\;
   \mathcal{L}\bigl(A(S(\theta),\,\phi),\; y\bigr) + \lambda\,R(\theta)

In plain language: the simulation predicts the physiology. The observation
model predicts what the scanner or sensor would measure. Optimization adjusts
the selected physiological parameters until the predicted measurements agree
with the patient's, while the prior :math:`R` keeps the parameters physiologically
plausible.

Acquisition parameters :math:`\phi` (probe position, scanner settings, tissue
appearance) are kept separate from physiological parameters :math:`\theta`.
If they are not, an optimizer can make images agree by changing appearance and
leave the physiology wrong. Separate bounds, priors and independent
calibration for :math:`\phi` guard against this.

Limits
------

Differentiable methods make optimization efficient. They do not make the
parameters identifiable. Different parameter values can produce nearly the
same observations; noise, sparse sampling and registration error enlarge that
ambiguity; and some parameters are insensitive to the available data. Results
should therefore report uncertainty and say which parameters the observations
do not determine. A simulated reference is also conditional on the assumptions
of the model that produced it.

Research examples
-----------------

.. list-table::
   :widths: 70 30
   :header-rows: 1

   * - Example
     - Status
   * - Refine cardiac motion estimated from a CT using sparse ultrasound
       observations
     - Roadmap
       (`#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_,
       `#237 <https://github.com/Project-MONAI/monai-physio/issues/237>`_)
   * - Estimate tissue mechanical properties from measured deformation
     - Roadmap (`#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_)
   * - Calibrate a vascular simulation against Doppler or phase-contrast MRI
       measurements
     - Roadmap (`#235 <https://github.com/Project-MONAI/monai-physio/issues/235>`_).
       The simulation and the calibration to blood pressure exist
       (Tutorials 19 to 24).
   * - Personalize respiratory motion using dynamic imaging and respiratory
       traces
     - Roadmap (`#225 <https://github.com/Project-MONAI/monai-physio/issues/225>`_,
       `#237 <https://github.com/Project-MONAI/monai-physio/issues/237>`_).
       Respiratory motion from one scan exists (Tutorials 12 and 13).
   * - Estimate activation or contractility abnormalities from observed motion
     - Roadmap (`#220 <https://github.com/Project-MONAI/monai-physio/issues/220>`_)

None of these has an implementation in the repository yet. The repository does
not currently contain differentiable image formation or gradient-based
patient parameter estimation.

Related pages
=============

* :doc:`training` for how models are trained to start the workflow.
* :doc:`simulation_ecosystem` for the simulation, image-formation and AI
  methods that can contribute, and for Open-H-4DPhysio.
* :doc:`developer/usd_medical_schema` for the proposed exchange format.
* :doc:`roadmap` for the objectives above.
