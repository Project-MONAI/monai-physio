.. _training_ai_models:

==============================================================
Training AI Models for Personalized Physiological Simulation
==============================================================

Training is where a population's knowledge enters :doc:`personalized_simulation`.
Models learn from real and simulated populations how anatomy, motion, function
and physiological parameters relate. A trained model then gives an individual
patient a starting estimate, which patient-specific optimization refines.

This page states what can be trained today and what is proposed. Proposed
work is tracked in the :doc:`roadmap` and is not available yet; no commands,
APIs or model weights are implied for it.

Today, MONAI Physio trains motion surrogates (a MeshGraphNet from PhysicsNeMo,
with optional physics-informed losses) on shape-model meshes of cardiac and
respiratory 4D data, and fine-tunes registration networks. See
:doc:`cookbook/train_and_infer_on_your_own_data`, Tutorials 2, 9, 15 and 17,
and :doc:`cli_scripts/train_physicsnemo`.

Training concepts
=================

Population-level training
-------------------------

Learn physiological relationships from real and simulated populations.
Available: surrogates trained on 4D patient cohorts, evaluated by
leave-one-out cross-validation (Tutorials 9, 11 and 15). The number of
independent subjects is the number that matters for generalization.

Simulation-based supervision
----------------------------

Train on physiological quantities produced by numerical simulation that are
difficult or impossible to measure in patients, such as pressure and
wall stress. Proposed:
`#236 <https://github.com/Project-MONAI/monai-physio/issues/236>`_ (data
generation and training from simulations) and
`#164 <https://github.com/Project-MONAI/monai-physio/issues/164>`_ (flow
surrogates trained on flow simulations). The aortic flow solvers of Tutorials
19 to 24 are the repository's own source of simulated flow.

Synthetic-to-real adaptation
----------------------------

Use simulation for pretraining, and real observations for adaptation,
fine-tuning and evaluation. Proposed (`#236
<https://github.com/Project-MONAI/monai-physio/issues/236>`_). The standard
comparisons proposed there are real data only, synthetic data only, synthetic
pretraining then real fine-tuning, joint training, and training followed by
patient-specific refinement.

Physics-informed learning
-------------------------

Incorporate physical relationships, boundary conditions, conservation laws and
physiological constraints into training. Available for myocardial mechanics:
Tutorials 16 to 18 add a strain-energy term to the displacement loss and
compare against an ablation without it. Extending this to flow and to other
constraints is proposed (`#164
<https://github.com/Project-MONAI/monai-physio/issues/164>`_).

Multimodal learning
-------------------

Learn from combinations of static anatomy, dynamic imaging and physiological
signals, including incomplete observations. Proposed (`#237
<https://github.com/Project-MONAI/monai-physio/issues/237>`_, `#225
<https://github.com/Project-MONAI/monai-physio/issues/225>`_).

Differentiable image formation and self-supervised learning
-----------------------------------------------------------

Train models by comparing simulated observations with acquired patient images
and signals. This requires differentiable image and signal formation, which
the repository does not yet contain. Proposed (`#235
<https://github.com/Project-MONAI/monai-physio/issues/235>`_).

AI surrogate modeling
---------------------

Build efficient approximations of numerical simulations and investigate where
they apply across anatomies and physiological conditions. Available for
motion (Tutorials 9 to 13). Proposed for flow (`#164
<https://github.com/Project-MONAI/monai-physio/issues/164>`_).

Individual-level personalization
--------------------------------

Use a trained population model as the initial estimate for patient-specific
optimization, and keep what the model contributed separate from what the
patient's observations contributed. Proposed (`#235
<https://github.com/Project-MONAI/monai-physio/issues/235>`_, `#237
<https://github.com/Project-MONAI/monai-physio/issues/237>`_).

Training across multiple simulation frameworks
==============================================

Models that learn from one simulator can learn that simulator's numerical
artifacts and modeling assumptions instead of physiology. Proposed work
therefore trains on heterogeneous data from more than one simulator, anatomical
population, numerical solver and level of fidelity, with randomized simulation
parameters, realistic physiological parameter distributions and imaging
variability. Where practical it includes leave-one-simulator-out
experiments: train on data from some simulators, then evaluate on an
independent simulator and on held-out patient data. A model that does well on
held-out simulators and patients has more likely learned generalizable
relationships. Learning the discrepancy between simulation and measurement,
and estimating predictive uncertainty, are part of the same objective.

Independent anatomies, physiological scenarios, simulated states and rendered
observations are counted separately. Repeated renderings of one anatomy are not
independent patients, and every simulation and rendering of one anatomy or
patient stays within one split. See :doc:`simulation_ecosystem` and `#236
<https://github.com/Project-MONAI/monai-physio/issues/236>`_.

Training overview
=================

.. list-table::
   :widths: 20 20 20 20 20
   :header-rows: 1

   * - Approach
     - Inputs
     - Predicted quantities
     - Possible losses
     - Validation
   * - Population surrogate (available)
     - Shape-model meshes and phase from 4D cohorts
     - Per-vertex motion
     - Displacement error; optional strain-energy term
     - Held-out subjects; leave-one-out; volume and surface error against
       acquired frames
   * - Simulation-supervised (proposed)
     - Anatomy, parameters and boundary conditions
     - Fields that are hard to measure: pressure, flow, stress
     - Field error; conservation and physics residuals
     - Independent solvers; held-out anatomies and conditions;
       measurements where they exist
   * - Synthetic-to-real (proposed)
     - Simulated and real data
     - As the task
     - Task loss; domain-adaptation terms
     - Real held-out patients; compared with real-only training
   * - Self-supervised (proposed)
     - Patient images and signals
     - Physiological parameters or motion
     - Disagreement between predicted and observed measurements
     - Parameter recovery on synthetic data; held-out patients
   * - Multi-simulator (proposed)
     - Several simulators, anatomies and fidelities
     - As the task, plus uncertainty
     - Task loss; discrepancy and calibration terms
     - Leave-one-simulator-out; held-out patients

What is being predicted and compared
====================================

These are different things and are not reported interchangeably:

* **Population predictions conditioned on individual anatomy.** A trained
  model given one patient's anatomy. It carries what was learned from the
  population, not that patient's own measurements. This is what Tutorials 12
  and 13 produce.
* **Patient-specific simulations calibrated with individual observations.** A
  simulation whose parameters were adjusted to agree with that patient's
  measurements. Proposed.
* **Predictive simulations evaluated with independent measurements.** Predictions
  compared with measurements the calibration did not use. Proposed
  (`#165 <https://github.com/Project-MONAI/monai-physio/issues/165>`_).
* **Simulation-derived reference quantities.** Truth in a simulation. They are
  conditional on the assumptions of the model that produced them.
* **Measurements obtained from real patients.** The evidence that supports claims
  about patients.

Related pages
=============

* :doc:`personalized_simulation`
* :doc:`simulation_ecosystem`
* :doc:`cookbook/train_and_infer_on_your_own_data`
* :doc:`cli_scripts/train_physicsnemo` and :doc:`cli_scripts/infer_physicsnemo`
