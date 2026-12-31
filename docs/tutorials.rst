=========
Tutorials
=========

.. raw:: html

   <section class="mphysio-hero">
     <div class="mphysio-hero__brand">
       <img src="_static/nvidia-logo.svg" alt="NVIDIA logo">
     </div>
     <p class="mphysio-kicker">MONAI Physio tutorials</p>
     <h1>From a CT scan to an animated digital twin</h1>
     <p>
       Twenty-five numbered stages across 44 Python scripts.
       Each one drives the real workflow classes end-to-end on downloadable
       data, shows what it produced, and ends with the handful of constants
       to change so it runs on your own scans. New to the toolkit? Tutorial 00
       is three self-contained demo notebooks -- lung motion, cardiac motion,
       and physics-informed cardiac motion and stress -- that each run from a
       single clone, with no earlier tutorial required.
     </p>
   </section>

Tutorials by Scientific Objective
=================================

The numbering below is the order in which the tutorials build on each other.
This table groups them by the question they help answer. See
:doc:`personalized_simulation` for how the questions fit together, and the
:doc:`roadmap` for objectives that have no tutorial yet.

.. list-table::
   :widths: 30 20 50
   :header-rows: 1

   * - Objective
     - Tutorials
     - Scientific question
   * - Getting started
     - 00, 01
     - What does the toolkit produce from a scan?
   * - Creating anatomical representations
     - 1, 4, 5, 6, 16
     - How are anatomy, surfaces, volumetric meshes and shape models built
       from images?
   * - Estimating cardiac and respiratory motion
     - 2, 3, 8, 10, 12, 13
     - How does this patient's heart or lung move?
   * - Training physiological AI models
     - 2, 9, 17
     - How can a model learn motion from a population?
   * - Personalizing from a patient's scan
     - 7, 12, 13
     - What can be estimated for one patient from one scan?
   * - Simulating tissue deformation and blood flow
     - 18 to 24
     - How do tissue and blood respond under physiological loading?
   * - Evaluating accuracy and physiological consistency
     - 11, 14, 15, 18, 24
     - How accurate and how stable are the predictions, and how do solvers
       compare?
   * - Visualizing and exchanging results
     - 1, 5, 25
     - How are results viewed and moved between tools?

Before You Start
================

**1. Get the scripts.** They ship with the source repository, not with the pip
package - installing it gives you the library and the
``monai-physio-*`` commands but no ``tutorials/`` directory:

.. code-block:: bash

   git clone https://github.com/Project-MONAI/monai-physio.git
   cd monai-physio

See :doc:`quickstart` for version-matched clones and the release tarball link.

Each numbered tutorial below may ship one to three variant scripts, named
``tutorial_NN_<function>_<data source>`` after the dataset they run on -
``slicer_heart_4d_ct``, ``kcl_heart_4d_meshes``, ``duke_heart_4d_labelmaps`` or
``tcia_lung_4d_ct`` (plus ``tcia_lung_3d_ct`` for Tutorial 00 and
``chest_3d_ct`` for Tutorial 13). The settings of each of the four 4D data
sources live in a matching ``tutorials/parameters_<data source>.py`` module.
The variants of one number share the same workflow class and the same numbered section; where a
variant's data, output path or behaviour differs from the others, that
section's ``Script`` and ``Adapt to your data`` blocks call it out inline.

**2. Get the data**, running every download from the top level of the clone.
The tutorials resolve their inputs against the repository root
(``<repo>/data/<dataset>``), while the CLI writes to ``data/<dataset>``
relative to the current working directory:

.. code-block:: bash

   monai-physio-download-data Slicer-Heart-CT --directory data/Slicer-Heart-CT
   monai-physio-download-data KCL-Heart-Model --directory data/KCL-Heart-Model
   monai-physio-download-data Chest-CT --directory data/Chest-CT
   monai-physio-download-data TCIA-4DLung --directory data/TCIA-4DLung
   monai-physio-download-data Duke-Heart-4DLabelmaps --directory data/Duke-Heart-4DLabelmaps
   monai-physio-download-data PhysicsNeMo-MGN-Lung-Motion --directory tutorials/network_weights
   monai-physio-download-data PhysicsNeMo-MGN-Duke-Heart-Motion --directory tutorials/network_weights
   monai-physio-download-data PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart --directory tutorials/network_weights
   monai-physio-download-data PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart-Ablation --directory tutorials/network_weights

That covers Heart Tutorials 1, 3, 4 and 6 (``Slicer-Heart-CT`` and
``KCL-Heart-Model``), Lung Tutorial 7 (``Chest-CT``, which Tutorial 13 also
animates), and Lung Tutorials 1, 2, 3, 4, 6, 8, 10, 11, 12, 14 and 15
(``TCIA-4DLung``, a converted tutorial subset of the full TCIA 4D-Lung
collection). The full collection is obtained separately, by downloading its
DICOM series from TCIA and running ``data/TCIA-4DLung/convert.py``, if more
than the tutorial subset is needed. ``DirLab-4DCT``, used by Heart Tutorial
7, is **not** auto-downloaded: DIR-Lab distributes each case individually
and may require registration. ``PhysicsNeMo-MGN-Lung-Motion`` fetches the
pretrained lung-motion checkpoint Tutorial 9 otherwise trains, letting a
reader skip Tutorial 9 and start directly at Tutorial 10 (and the chain of
Tutorials 11 through 14, which build on Tutorial 10's output). The three
Duke heart checkpoints do the same for the cardiac chain:
``PhysicsNeMo-MGN-Duke-Heart-Motion`` stands in for Duke Tutorial 9, and the
two ``PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart*`` checkpoints for
Tutorial 17. Each ships the shape model it was trained against, which is what
lets the two cardiac Tutorial 00 notebooks run with nothing else first. A
network's input is a set of coefficients of that shape model, so Tutorials 10,
11 and 14 stop with an error when Tutorial 8's fits were made with a different
one. To use a downloaded checkpoint with them, copy its ``pca_model.json`` and
``pca_mean_surface.vtp`` into Tutorial 6's output directory before running
Tutorials 7 and 8.

Tutorials 5 and 9 need no dataset of their own; they consume the outputs of
Tutorials 4 and 8. ``Duke-Heart-4DLabelmaps`` drives the fifteen ``duke_heart``
variants: a fourteen-tutorial chain from Tutorial 4 through Tutorial 18, plus
the separate, optional Tutorial 2 ICON finetuning variant. See ``data/TCIA-4DLung/README.md``,
``data/DirLab-4DCT/README.md``, ``data/Duke-Heart-4DLabelmaps/README.md``, and
:doc:`cli_scripts/download_data` for every dataset's size and source.

**3. Know where output lands.** Every tutorial writes to
``tutorials/output/<tutorial_name>/`` and reuses what it finds there, so a
second run is cheap and later tutorials pick up earlier results automatically.

.. raw:: html

   <section class="mphysio-card-grid" aria-label="Tutorial cards">
     <a class="mphysio-card" href="#tutorial-00-lung-demo-predict-lung-motion-from-a-single-chest-ct">
       <span class="mphysio-card__number">00</span>
       <h2>Predict Lung Motion From a Single Chest CT</h2>
       <p>A self-contained demo: fit the shape model and predict motion with a pretrained network, nothing else to run first.</p>
       <span class="mphysio-card__meta">Chest-CT &middot; PhysicsNeMo-MGN-Lung-Motion</span>
     </a>
     <a class="mphysio-card" href="#tutorial-00-duke-heart-demo-predict-cardiac-motion-from-one-labelmap-frame">
       <span class="mphysio-card__number">00</span>
       <h2>Predict Cardiac Motion From One Labelmap Frame</h2>
       <p>A self-contained demo: fit the heart shape model, predict a cardiac cycle with a pretrained network and score it against the acquired frames.</p>
       <span class="mphysio-card__meta">Duke-Heart-4DLabelmaps &middot; PhysicsNeMo-MGN-Duke-Heart-Motion</span>
     </a>
     <a class="mphysio-card" href="#tutorial-00-duke-heart-pinn-demo-physics-informed-cardiac-motion-and-stress">
       <span class="mphysio-card__number">00</span>
       <h2>Physics-Informed Cardiac Motion and Stress</h2>
       <p>A self-contained demo: predict with pretrained physics-informed and ablation networks, compare them, and export the motion colored by von Mises stress.</p>
       <span class="mphysio-card__meta">Duke-Heart-4DLabelmaps &middot; PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart</span>
     </a>
     <a class="mphysio-card" href="#tutorial-1-gated-4d-ct-to-animated-usd">
       <span class="mphysio-card__number">01</span>
       <h2>Gated 4D CT to Animated USD</h2>
       <p>Segment, register and assemble a 4D CT series into an animated OpenUSD scene.</p>
       <span class="mphysio-card__meta">Slicer-Heart-CT &middot; TCIA-4DLung</span>
     </a>
     <a class="mphysio-card" href="#tutorial-2-finetune-icon-registration">
       <span class="mphysio-card__number">02</span>
       <h2>Finetune ICON Registration</h2>
       <p>Adapt uniGradICON to your own cohort and measure what the finetuning bought you.</p>
       <span class="mphysio-card__meta">TCIA-4DLung</span>
     </a>
     <a class="mphysio-card" href="#tutorial-3-reconstruct-4d-ct">
       <span class="mphysio-card__number">03</span>
       <h2>Reconstruct 4D CT</h2>
       <p>Register every phase to one reference and reconstruct the series at its resolution.</p>
       <span class="mphysio-card__meta">Slicer-Heart-CT &middot; TCIA-4DLung</span>
     </a>
     <a class="mphysio-card" href="#tutorial-4-ct-segmentation-to-vtk-surfaces">
       <span class="mphysio-card__number">04</span>
       <h2>CT Segmentation to VTK Surfaces</h2>
       <p>Segment one CT phase and export patient anatomy as VTK PolyData surfaces.</p>
       <span class="mphysio-card__meta">Slicer-Heart-CT &middot; TCIA-4DLung</span>
     </a>
     <a class="mphysio-card" href="#tutorial-5-vtk-surfaces-to-animated-usd">
       <span class="mphysio-card__number">05</span>
       <h2>VTK Surfaces to Animated USD</h2>
       <p>Convert meshes into a time-sampled USD scene for Omniverse playback.</p>
       <span class="mphysio-card__meta">Tutorial 4 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-6-create-a-pca-shape-model">
       <span class="mphysio-card__number">06</span>
       <h2>Create a PCA Shape Model</h2>
       <p>Turn a population of meshes into a statistical shape model and its modes.</p>
       <span class="mphysio-card__meta">KCL-Heart-Model &middot; TCIA-4DLung</span>
     </a>
     <a class="mphysio-card" href="#tutorial-7-fit-the-shape-model-to-a-patient">
       <span class="mphysio-card__number">07</span>
       <h2>Fit the Shape Model to a Patient</h2>
       <p>Fit the shape model to one ungated clinical scan, PCA coefficients and all.</p>
       <span class="mphysio-card__meta">Chest-CT &middot; Tutorial 6 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-8-propagate-the-shape-model-through-4d">
       <span class="mphysio-card__number">08</span>
       <h2>Propagate the Model Through 4D</h2>
       <p>Fit each case at its reference phase and carry the mesh through every phase.</p>
       <span class="mphysio-card__meta">TCIA-4DLung &middot; Tutorials 2 and 6</span>
     </a>
     <a class="mphysio-card" href="#tutorial-9-train-a-physicsnemo-surrogate">
       <span class="mphysio-card__number">09</span>
       <h2>Train a PhysicsNeMo Surrogate</h2>
       <p>Train a MeshGraphNet to predict per-vertex motion from shape and phase.</p>
       <span class="mphysio-card__meta">Tutorial 8 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-10-predict-motion-with-the-surrogate">
       <span class="mphysio-card__number">10</span>
       <h2>Predict Motion With the Surrogate</h2>
       <p>Replace the registration solve with one forward pass, then export to USD.</p>
       <span class="mphysio-card__meta">Tutorials 8 and 9 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-11-score-the-surrogate-against-the-images">
       <span class="mphysio-card__number">11</span>
       <h2>Score the Surrogate Against the Images</h2>
       <p>Volume and surface RMSE per lobe, plus Dice per chamber, on the held-out case.</p>
       <span class="mphysio-card__meta">Tutorials 8, 9 and 10 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-12-the-whole-inference-pipeline-in-one-script">
       <span class="mphysio-card__number">12</span>
       <h2>The Whole Inference Pipeline in One Script</h2>
       <p>Go from a gated series to an animated prediction without registering a single phase.</p>
       <span class="mphysio-card__meta">Tutorials 6 and 9 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-13-breathe-and-beat-a-static-clinical-ct">
       <span class="mphysio-card__number">13</span>
       <h2>Breathe and Beat a Static Clinical CT</h2>
       <p>Animate one ungated breath-hold scan with both rhythms, from two networks at once.</p>
       <span class="mphysio-card__meta">Chest-CT &middot; Tutorials 7 and 9 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-14-sweep-the-shape-parameters">
       <span class="mphysio-card__number">14</span>
       <h2>Sweep the Shape Parameters</h2>
       <p>Re-infer and rescore over a grid of PCA coefficients, to see how far the motion moves with them.</p>
       <span class="mphysio-card__meta">Tutorials 8 and 9 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-15-leave-one-out-cross-validation">
       <span class="mphysio-card__number">15</span>
       <h2>Leave-One-Out Cross-Validation</h2>
       <p>Rebuild the model, refit, retrain and rescore once per fold, for a spread rather than a number.</p>
       <span class="mphysio-card__meta">TCIA-4DLung &middot; Duke-Heart-4DLabelmaps</span>
     </a>
     <a class="mphysio-card" href="#tutorial-16-build-a-volumetric-shape-model-of-the-myocardium">
       <span class="mphysio-card__number">16</span>
       <h2>Build a Volumetric Shape Model of the Myocardium</h2>
       <p>Fill the mean surface with tetrahedra so a strain energy has a deformation gradient to act on.</p>
       <span class="mphysio-card__meta">Duke-Heart-4DLabelmaps &middot; Tutorial 4 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-17-train-a-mechanics-aware-cardiac-motion-surrogate">
       <span class="mphysio-card__number">17</span>
       <h2>Train a Mechanics-Aware Cardiac Motion Surrogate</h2>
       <p>Add a neo-Hookean strain energy to the displacement loss, and train an unweighted ablation to isolate it.</p>
       <span class="mphysio-card__meta">Tutorial 16 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-18-predict-myocardial-motion-and-the-stress-it-implies">
       <span class="mphysio-card__number">18</span>
       <h2>Predict Myocardial Motion and the Stress It Implies</h2>
       <p>Score the physics-informed surrogate against its ablation and export the motion colored by von Mises stress.</p>
       <span class="mphysio-card__meta">Tutorials 16 and 17 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-19-1d-rigid-wall-blood-flow-in-the-tutorial-13-aorta">
       <span class="mphysio-card__number">19</span>
       <h2>1D Rigid-Wall Blood Flow in the Tutorial 13 Aorta</h2>
       <p>Drive the aorta with the heart's own ejection and read out pressure, flow split and velocity along its centerline.</p>
       <span class="mphysio-card__meta">Tutorial 13 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-20-3d-rigid-wall-blood-flow-in-the-tutorial-13-aorta">
       <span class="mphysio-card__number">20</span>
       <h2>3D Rigid-Wall Blood Flow in the Tutorial 13 Aorta</h2>
       <p>Solve the full 3D velocity and pressure fields of the same aorta on the GPU and compare them with the 1D model.</p>
       <span class="mphysio-card__meta">Tutorial 13 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-21-3d-blood-flow-with-a-moving-aortic-wall-in-the-tutorial-13-aorta">
       <span class="mphysio-card__number">21</span>
       <h2>3D Blood Flow With a Moving Aortic Wall in the Tutorial 13 Aorta</h2>
       <p>Couple the 3D flow to an elastic aortic wall and measure its bulge, distensibility and pulse-wave speed.</p>
       <span class="mphysio-card__meta">Tutorial 13 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-22-3d-rigid-wall-lattice-boltzmann-blood-flow-in-the-tutorial-13-aorta">
       <span class="mphysio-card__number">22</span>
       <h2>3D Rigid-Wall Lattice-Boltzmann Blood Flow in the Tutorial 13 Aorta</h2>
       <p>Repeat the 3D rigid-wall flow with a mesh-free lattice-Boltzmann solver and compare it with Tutorial 20.</p>
       <span class="mphysio-card__meta">Tutorial 13 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-23-3d-lattice-boltzmann-blood-flow-with-a-moving-aortic-wall-in-the-tutorial-13-aorta">
       <span class="mphysio-card__number">23</span>
       <h2>3D Lattice-Boltzmann Blood Flow With a Moving Aortic Wall in the Tutorial 13 Aorta</h2>
       <p>Couple the lattice-Boltzmann blood of Tutorial 22 to the elastic wall of Tutorial 21.</p>
       <span class="mphysio-card__meta">Tutorial 13 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-24-navier-stokes-against-lattice-boltzmann-in-the-tutorial-13-aorta">
       <span class="mphysio-card__number">24</span>
       <h2>Navier-Stokes Against Lattice Boltzmann in the Tutorial 13 Aorta</h2>
       <p>Compare the two solvers' pressures, flows, fields and wall motion, and measure their speed and memory.</p>
       <span class="mphysio-card__meta">Tutorials 20-23 output</span>
     </a>
     <a class="mphysio-card" href="#tutorial-25-view-the-tutorial-1-usd-with-the-newton-viewer">
       <span class="mphysio-card__number">25</span>
       <h2>View the Tutorial 1 USD With the Newton Viewer</h2>
       <p>Play the animated heart USD in a lightweight Newton window, or from the monai-physio-view command.</p>
       <span class="mphysio-card__meta">Tutorial 1 output</span>
     </a>
   </section>

Recommended Run Order
=====================

Tutorials are straightforward Python scripts: run one with
``python tutorials/tutorial_01_convert_to_usd_slicer_heart_4d_ct.py``, or open it in your
editor and read it top to bottom. Numbers 1, 4 and 5 are the fastest way to see
the toolkit
work end-to-end; 6 through 18 build the statistical-model and AI-surrogate
pipeline on top. Tutorial 00 sits outside this chain - three notebook demos
that download everything they need and predict lung motion, cardiac motion,
or physics-informed cardiac motion and stress end-to-end on their own.

1. **Tutorial 1** - after downloading Slicer-Heart-CT.
2. **Tutorial 2** - after obtaining TCIA-4DLung. It writes the finetuned ICON
   weights Tutorial 8 uses when present; optional if stock weights are
   acceptable.
3. **Tutorial 3** - after obtaining its dataset; it registers with Greedy and
   needs no finetuned weights.
4. **Tutorial 4** - after downloading Slicer-Heart-CT.
5. **Tutorial 5** - after Tutorial 4, whose surfaces it converts.
6. **Tutorial 6** - heart needs KCL-Heart-Model, lung needs TCIA-4DLung.
7. **Tutorial 7** - after Tutorial 6; the lung variant also needs Chest-CT.
8. **Tutorial 8** - after Tutorial 6 (lung); Tutorial 2 optional.
9. **Tutorial 9** - after Tutorial 8, whose fitted meshes it trains on.
10. **Tutorial 10** - after Tutorial 9, whose checkpoint it loads.
11. **Tutorial 11** - after Tutorial 9. The lung variant segments every gated
    frame of the held-out case, so it needs a GPU and the segmentation weights.
12. **Tutorial 12** - after Tutorial 9 for its anatomy, or its downloaded
    checkpoint; the shape model ships with the checkpoint, and it fits the
    model to the patient itself, so nothing is read from Tutorials 6 or 8.
13. **Tutorial 13** - after Tutorial 7 (lung) and Tutorial 9 for both anatomies
    (or their downloaded checkpoints).
    It also needs Simpleware Medical, which segments the heart it fits.
14. **Tutorial 14** - after Tutorial 8 and Tutorial 9, whose fit and
    checkpoint every point of the grid reuses. It scores each point the way
    Tutorial 11 does, so it needs a GPU and the segmentation weights too.
15. **Tutorial 15** - needs only the cohort. It rebuilds the shape model, the
    fits and the network per fold, so nothing from Tutorials 6, 8 or 9 is read;
    those outputs are reused as a cache when they happen to be there.
16. **Tutorials 16, 17 and 18** (Duke heart) - in that order, after Tutorial 4.
    They branch off the chain rather than continuing it: a strain energy needs
    volume elements, so Tutorial 16 rebuilds the shape model tetrahedrally
    instead of reusing the surface one from Tutorials 6 to 8. Tutorial 17 then
    trains against that energy and Tutorial 18 scores it and reads out stress.
    Tutorial 18 accepts the downloaded checkpoints in place of Tutorial 17's,
    provided they were trained on the shape model Tutorial 16 built; it checks,
    as Duke Tutorial 14 does for a downloaded Tutorial 9 checkpoint.
17. **Tutorial 19** - after Tutorial 13, whose aorta labelmap and warped
    labelmap series it reads.
18. **Tutorial 20** - after Tutorial 13, as Tutorial 19; it compares its
    summary with Tutorial 19's when that has run.
19. **Tutorial 21** - after Tutorial 13, as Tutorial 19; it compares its
    summary with Tutorials 19 and 20 when they have run.
20. **Tutorial 22** - after Tutorial 13, as Tutorial 19; it compares its
    summary with Tutorial 20's when that has run.
21. **Tutorial 23** - after Tutorial 13, as Tutorial 19; it compares its
    summary with Tutorials 21 and 22 when they have run.
22. **Tutorial 24** - after Tutorials 20-23, run on the same GPU, whose
    outputs it compares.
23. **Tutorial 25** - after Tutorial 1, whose animated USD it plays.

Tutorial 00 (Lung Demo): Predict Lung Motion From a Single Chest CT
====================================================================

Script
   ``tutorials/tutorial_00_infer_respiratory_motion_tcia_lung_3d_ct.ipynb``

Workflow
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` and
   :class:`~monai_physio.WorkflowInferMovement` (``process_time_series``)
   driving a pretrained :class:`~monai_physio.WorkflowInferPhysicsNeMo`
   MeshGraphNet, with :class:`~monai_physio.SegmentNVSegmentCTMRI`.

Dataset
   Chest-CT (auto-download): a single ungated chest CT, unlike the gated
   series the numbered tutorials use. The pretrained
   PhysicsNeMo-MGN-Lung-Motion checkpoint (auto-download) ships its own PCA
   shape model, so no Tutorial 6 or Tutorial 9 run is needed first.

Requirements
   GPU, for segmentation and the MeshGraphNet forward pass.

Preview
   .. figure:: assets/tutorial_00_lung_usd.gif
      :alt: Animated lung USD produced by Tutorial 00
      :width: 90%

      Predicted lung motion across the demo respiratory-stage grid.

Inner API usage
   .. code-block:: python

      fit_workflow = WorkflowFitStatisticalModelToPatient(
          template_model=pca_mean_surface,
      )
      fit_workflow.set_use_pca_registration(
          use_pca_registration=True,
          pca_model=pca_model,
          number_of_pca_components=number_of_pca_components,
          use_surface=False,
      )
      fit_result = fit_workflow.process(
          patient_models=[lung_surface],
          patient_image=patient_image,
          patient_labelmap=lung_labelmap,
      )

      infer_workflow = WorkflowInferPhysicsNeMo(model_directory=model_dir)
      movement = WorkflowInferMovement(infer_workflow)
      movement.set_anatomy_type("lung")
      infer_result = movement.process_time_series(
          shape_parameters=pca_coefficients_file,
          stages=stages,
          output_directory=output_dir,
          fitted_reference_mesh=fitted_reference_mesh_file,
          reference_image=patient_image,
      )

Run
   .. code-block:: bash

      pip install notebook  # not installed by monai-physio
      jupyter notebook tutorials/tutorial_00_infer_respiratory_motion_tcia_lung_3d_ct.ipynb

Outputs
   The per-stage warped CTs, predicted VTP surfaces, and one animated USD,
   under ``tutorials/output/tutorial_00_infer_respiratory_motion_tcia_lung_3d_ct/``.

Adapt to your data
   Swap the downloaded ``Chest-CT`` volume for your own ungated chest CT,
   and point ``model_dir`` at a different lung-motion checkpoint - either
   the one Tutorial 9 trains, or another pretrained lung checkpoint whose
   directory also carries a matching ``pca_model.json`` and
   ``pca_mean_surface.vtp`` - to demo a different cohort. Demoing another
   anatomy needs more than swapping ``model_dir``: the segmenter
   (``SegmentNVSegmentCTMRI``) and ``anatomy_type="lung"`` passed to
   ``process_time_series`` are hardcoded to lung and must change too. This
   is a standalone shortcut, not step one of the numbered series: start at
   Tutorial 1 for the full pipeline.

Tutorial 00 (Duke Heart Demo): Predict Cardiac Motion From One Labelmap Frame
==============================================================================

Script
   ``tutorials/tutorial_00_infer_cardiac_motion_duke_heart_4d_labelmaps.ipynb``

Workflow
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` and
   :class:`~monai_physio.WorkflowInferMovement` (``process_time_series``)
   driving a pretrained :class:`~monai_physio.WorkflowInferPhysicsNeMo`
   MeshGraphNet.

Dataset
   Duke-Heart-4DLabelmaps (auto-download), held-out case ``pm0027``. The
   pretrained PhysicsNeMo-MGN-Duke-Heart-Motion checkpoint (auto-download)
   ships its own heart PCA shape model, so no Tutorial 6 or Tutorial 9 run is
   needed first. The case is gated, so the stages come from the acquisition
   and every prediction is scored against the frame acquired at its stage.
   See ``data/Duke-Heart-4DLabelmaps/README.md`` for the data source, its
   CC BY license, and required citation.

Requirements
   GPU, for the shape-model fit and the MeshGraphNet forward pass.

Inner API usage
   .. code-block:: python

      fit_workflow = WorkflowFitStatisticalModelToPatient(
          template_model=pca_mean_surface,
          labelmap_interior_object_ids=DUKE_HEART_4D_LABELMAPS.interior_object_ids,
      )
      fit_workflow.set_use_pca_registration(
          use_pca_registration=True,
          pca_model=pca_model,
          number_of_pca_components=number_of_pca_components,
          use_surface=False,
      )
      fit_result = fit_workflow.process(
          patient_models=[heart_surface],
          patient_image=None,
          patient_labelmap=reference_labelmap,
      )

      infer_workflow = WorkflowInferPhysicsNeMo(model_directory=model_dir)
      movement = WorkflowInferMovement(infer_workflow)
      movement.set_warp_interpolation("nearest")
      movement.set_anatomy_type("heart")
      infer_result = movement.process_time_series(
          shape_parameters=pca_coefficients_file,
          stages=stages,
          output_directory=output_dir,
          fitted_reference_mesh=fitted_reference_mesh_file,
          reference_image=reference_labelmap,
      )

Run
   .. code-block:: bash

      pip install notebook  # not installed by monai-physio
      jupyter notebook tutorials/tutorial_00_infer_cardiac_motion_duke_heart_4d_labelmaps.ipynb

Outputs
   The per-stage predicted VTP surfaces and carried labelmaps, one animated
   USD, and a per-stage Dice table (predicted beside no-motion), under
   ``tutorials/output/tutorial_00_infer_cardiac_motion_duke_heart_4d_labelmaps/``.

Adapt to your data
   Point ``data_dir`` and ``case_id`` at your own gated labelmaps. The network
   was trained on labelmaps from the ASCardio module of Simpleware
   (``SegmentHeartSimplewareTrimmedBranches``), so apply it only to labelmaps
   segmented the same way. This is a standalone shortcut: Duke Tutorials 4
   through 12 build and train everything it downloads.

Tutorial 00 (Duke Heart PINN Demo): Physics-Informed Cardiac Motion and Stress
==============================================================================

Script
   ``tutorials/tutorial_00_infer_physics_informed_cardiac_motion_duke_heart_4d_labelmaps.ipynb``

Workflow
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` with a
   volumetric template, :class:`~monai_physio.WorkflowInferMovement`
   (``process_time_series``) driving two pretrained
   :class:`~monai_physio.WorkflowInferPhysicsNeMo` networks through
   :class:`~monai_physio.InferPhysicsNeMoMGN`
   (``model_tag="physics_informed_motion"``), and
   :class:`~monai_physio.ConvertVTKToUSD` (``output_tet_mesh=True``) for the
   stress-colored USD.

Dataset
   Duke-Heart-4DLabelmaps (auto-download), held-out case ``pm0027``, and the
   PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart and
   PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart-Ablation checkpoints
   (auto-download), which ship the volumetric shape model and tetrahedral
   template they were trained against. No Tutorial 16 or 17 run is needed
   first. See ``data/Duke-Heart-4DLabelmaps/README.md`` for the data
   source, its CC BY license, and required citation.

Requirements
   CUDA GPU.

Inner API usage
   .. code-block:: python

      fit_workflow = WorkflowFitStatisticalModelToPatient(
          template_model=pca_mean_volume,
          labelmap_interior_object_ids=parameters.interior_object_ids,
      )
      fit_result = fit_workflow.process(
          patient_models=[heart_surface],
          patient_image=None,
          patient_labelmap=reference_labelmap,
      )

      for name, model_dir in model_dirs.items():
          infer_workflow = WorkflowInferPhysicsNeMo(
              model_directory=model_dir,
              inference_method=InferPhysicsNeMoMGN(
                  model_tag="physics_informed_motion"
              ),
          )
          movement = WorkflowInferMovement(
              infer_workflow
          )
          movement.set_warp_interpolation("nearest")
          predictions[name] = movement.process_time_series(
              shape_parameters=pca_coefficients_file,
              stages=stages,
              output_directory=output_dir / name,
              fitted_reference_mesh=fitted_reference_model_file,
              reference_image=reference_labelmap,
          )

Run
   .. code-block:: bash

      pip install notebook  # not installed by monai-physio
      jupyter notebook tutorials/tutorial_00_infer_physics_informed_cardiac_motion_duke_heart_4d_labelmaps.ipynb

Outputs
   Each network's per-stage predicted tetrahedral meshes and carried
   labelmaps, a per-stage table of Dice and inverted-element count for both
   networks, and one animated USD colored by von Mises stress, under
   ``tutorials/output/tutorial_00_infer_physics_informed_cardiac_motion_duke_heart_4d_labelmaps/``.

Adapt to your data
   As for the MeshGraphNet demo above. ``mu_kpa`` and ``lambda_lame_kpa`` come
   from ``DUKE_HEART_4D_LABELMAPS_PHYSICS`` and must stay the values the
   network was trained under for the stress to mean anything. Tutorials 16
   to 18 build, train and score everything this notebook downloads.

Tutorial 1: Gated 4D CT to Animated USD
=======================================

Script
   ``tutorials/tutorial_01_convert_to_usd_slicer_heart_4d_ct.py`` (Slicer-Heart-CT)

   ``tutorials/tutorial_01_convert_to_usd_tcia_lung_4d_ct.py`` (TCIA-4DLung)

   ``tutorials/tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct.py`` (Slicer-Heart-CT) -
   fills the reference-phase heart mask with tetrahedra and warps that volume
   mesh through every phase's registration instead of exporting a
   surface-only USD, so every frame shares the reference mesh's connectivity -
   needed for downstream finite-element work (e.g. strain energy) that a
   surface cannot support. Each heart and contrast label is cleaned
   (:meth:`~monai_physio.ProcessLabelmaps.remove_islands`,
   :meth:`~monai_physio.ProcessLabelmaps.fill_holes`), then the labelmap is
   meshed three ways, one tetmesh per label, and each mesher's meshes are
   warped and saved on their own, as one USD prim per label:
   :meth:`~monai_physio.ProcessVolumetricMesh.extract_label_tetrahedra_vtk`
   relaxed by
   :meth:`~monai_physio.ProcessVolumetricMesh.trim_tetrahedra_to_surface`,
   :meth:`~monai_physio.ProcessVolumetricMesh.extract_label_tetrahedra_netgen`,
   and, when Simpleware Medical is installed,
   :meth:`~monai_physio.ProcessVolumetricMesh.extract_label_tetrahedra_simpleware`.
   All three use 2 mm elements (``mesh_element_size_mm``), since at 1 mm the
   smoothed surface netgen meshes touches itself at thin walls and netgen
   rejects it.

Workflow
   :class:`~monai_physio.WorkflowConvertImageToUSD`, driving
   :class:`~monai_physio.RegisterImagesGreedy` and a
   :class:`~monai_physio.SegmentAnatomyBase` subclass.

Dataset
   Slicer-Heart-CT (auto-download) for the heart, TCIA-4DLung (auto-download)
   for the lung. The segmentation and registration reference is frame 7 for
   the heart and the phase roughly 70% through the series for the lung.

Requirements
   Greedy registers every phase against the reference on the CPU; a GPU is
   still needed for segmentation. The tetmesh variant also needs the
   ``netgen`` extra, and writes its Simpleware mesh only where Simpleware
   Medical (licensed for +FE Free) is installed.

Preview
   .. figure:: assets/tutorial_01_heart_4d.gif
      :alt: Animated cardiac USD produced by Tutorial 1
      :width: 90%

      The animated cardiac model, played back in Omniverse.

   .. figure:: assets/tutorial_01_lung_4d.gif
      :alt: Animated lung USD produced by Tutorial 1
      :width: 90%

      The same workflow on a TCIA-4DLung respiratory series.

Inner API usage
   .. code-block:: python

      workflow = WorkflowConvertImageToUSD(
          registration_method=registration_method,
          segmentation_method=segmentation_method,
      )
      workflow.set_save_assets(True)
      workflow_results = workflow.process(
          time_series_images=time_series_images,
          reference_image=reference_image,
          output_directory=str(output_dir),
          usd_project_name="cardiac_model",
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_01_convert_to_usd_slicer_heart_4d_ct.py
      python tutorials/tutorial_01_convert_to_usd_tcia_lung_4d_ct.py
      python tutorials/tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct.py

Outputs
   The animated USD named after ``usd_project_name``, the per-phase registered
   volumes, the reference phase's labelmap, and screenshots - all under
   ``tutorials/output/tutorial_01_convert_to_usd_{slicer_heart,tcia_lung}_4d_ct/``.
   The Slicer-Heart-CT variant also writes ``cardiac_model_with_ct.usd``, a copy of
   the model that holds the CT phases themselves
   (:class:`~monai_physio.ConvertImageToUSD`), for ``monai-physio-view``. It plays
   the phases evenly over one beat of 1 s; the dataset does not give the heart
   rate.
   The tetmesh variant instead writes, for each mesher ``<mesher>`` (``vtk``,
   ``netgen``, and ``simpleware`` when available), one
   ``heart_tetmesh_<mesher>_<phase>.vtu`` per cardiac phase and the phases as
   one animated ``UsdGeomTetMesh`` in ``heart_tetmesh_<mesher>.usd``, plus a
   reference-surface screenshot, under
   ``tutorials/output/tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct/``.

Adapt to your data
   Point ``data_dir`` and the file glob near the top of the script at your own
   series: any set of 3D volumes ITK can read (``.mha``, ``.nrrd``,
   ``.nii.gz``) in acquisition order, or a 4D ``.seq.nrrd`` split first with
   ``monai-physio-convert-image-4d-to-3d``. Choose the reference phase by
   changing the index expression, and swap ``segmentation_method`` for the one
   matching your anatomy and contrast - see :doc:`api/segmentation/index`. For
   command-line use without editing code, run
   ``monai-physio-convert-image-to-usd`` (:doc:`cli_scripts/heart_gated_ct`).
   The tetmesh variant points at the same data via the same knobs; tetrahedra
   repair for inverted or degenerate elements runs automatically per phase.

Tutorial 2: Finetune ICON Registration
======================================

Script
   ``tutorials/tutorial_02_finetune_icon_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py`` - the lung
   distance-map variant, which finetunes on distance maps rather than image
   intensities so the labelmap-to-labelmap stage of Tutorials 7 and 8 has
   in-distribution weights.

   ``tutorials/tutorial_02_finetune_icon_distancemap_duke_heart_4d_labelmaps.py`` - the same
   for the heart, on Duke-Heart-4DLabelmaps. The heart needs its own run because
   it registers with a much tighter mask than the lungs, so its distance maps
   saturate over a shorter radius and do not share an intensity distribution
   with lung ones. The per-organ values live in
   ``tutorials/parameters_tcia_lung_4d_ct.py`` for the lung variant and
   ``tutorials/parameters_duke_heart_4d_labelmaps.py`` for this one. See
   ``data/Duke-Heart-4DLabelmaps/README.md`` for the dataset, its CC BY
   license, and required citation.

Workflow
   :class:`~monai_physio.WorkflowFinetuneICONRegistration`, then
   :class:`~monai_physio.RegisterImagesGreedy` and
   :class:`~monai_physio.RegisterImagesGreedyICON` to score the result, with
   :class:`~monai_physio.SegmentNVSegmentCTMRI` supplying the labelmaps.

Dataset
   TCIA-4DLung (auto-download). Every case except ``103_HM10395`` trains;
   ``103_HM10395`` is held out and registered three ways - Greedy alone with
   its defaults, then Greedy+ICON with the stock uniGradICON weights and with
   the finetuned ones - so the improvement is measured, not asserted.

Scoring
   The fixed image is segmented once, and each registered moving image is
   segmented again after warping. The table reports the mean, 5th percentile,
   median, 95th percentile, minimum and maximum of the per-class Dice scores,
   plus the mislabeled voxel count, with the unregistered moving image as a
   reference row. Segmenting each warped volume separately costs one GPU
   segmentation per method and folds segmentation variability into the scores.

Requirements
   GPU required. 100 epochs over nine cases: the longest-running tutorial
   before the AI-surrogate chain. The experiment directory is cleared on every
   run, so it does not resume.

Preview
   .. figure:: assets/tutorial_02_finetuning.png
      :alt: Registration accuracy table for the held-out case
      :width: 100%

      The held-out case scored per method - unregistered, Greedy, Greedy+ICON
      with the stock weights, and with the finetuned weights.

Inner API usage
   .. code-block:: python

      workflow = WorkflowFinetuneICONRegistration(
          subject_image_files=list(subject_image_files.values()),
          output_directory=weights_dir,
          finetune_name=finetune_name,
          subject_ids=list(subject_image_files.keys()),
      )
      workflow.set_epochs(epochs)
      workflow.set_dice_loss_weight(0.0)
      weights_path = workflow.process()

Run
   .. code-block:: bash

      python tutorials/tutorial_02_finetune_icon_tcia_lung_4d_ct.py
      python tutorials/tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py

Outputs
   The finetuned checkpoint under
   ``tutorials/network_weights/icon_tcia_4dlung/``, plus
   ``registration_summary.csv``, the fixed-minus-registered difference images
   (residual structure is what separates the methods), the fixed and warped
   labelmaps, and before/after screenshots in
   ``tutorials/output/tutorial_02_finetune_icon_tcia_lung_4d_ct/``.

Adapt to your data
   Replace the training cohort glob with your own volumes and set ``epochs``
   to fit your budget - the workflow needs only a list of image files and
   matching subject ids. Raise ``dice_loss_weight`` above ``0.0`` when you also
   have labelmaps to supervise with. Load the resulting weights anywhere by
   passing them to :class:`~monai_physio.RegisterImagesICON`.

Tutorial 3: Reconstruct 4D CT
=============================

Script
   ``tutorials/tutorial_03_reconstruct_slicer_heart_4d_ct.py``

   ``tutorials/tutorial_03_reconstruct_tcia_lung_4d_ct.py``

Workflow
   :class:`~monai_physio.WorkflowReconstruct4D` with
   :class:`~monai_physio.RegisterImagesGreedy`.

Dataset
   Slicer-Heart-CT for the heart; TCIA-4DLung for the lung, which reconstructs
   against its g070 (end-exhale) phase - the same reference Tutorial 8 fits to.

Requirements
   CPU is enough. One coarse-to-fine registration per phase, greedy schedule
   ``[100, 100, 10, 5]``.

Preview
   .. figure:: assets/tutorial_03_heart_original.gif
      :alt: Acquired cardiac phases
      :width: 90%

      The acquired cardiac phases.

   .. figure:: assets/tutorial_03_heart_recon.gif
      :alt: Cardiac phases reconstructed at the reference resolution
      :width: 90%

      The same phases reconstructed at the reference resolution.

   .. figure:: assets/tutorial_03_output_comparison.gif
      :alt: Acquired phase beside the reconstructed phase
      :width: 90%

      Side by side on the lung series.

Inner API usage
   .. code-block:: python

      registration_method = SLICER_HEART_4D_CT.registrar(test_mode, log_level=log_level)

      workflow = WorkflowReconstruct4D(
          registration_method=registration_method,
      )
      workflow.set_modality("ct")
      result = workflow.process(
          time_series_images=time_series,
          reference_image=reference_image,
          reference_time_frame=reference_time_frame,
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_03_reconstruct_slicer_heart_4d_ct.py
      python tutorials/tutorial_03_reconstruct_tcia_lung_4d_ct.py

Outputs
   ``reconstructed_frame_<i>.mha`` for every phase and two screenshots, under
   ``tutorials/output/tutorial_03_reconstruct_{slicer_heart,tcia_lung}_4d_ct/``.

Adapt to your data
   Set ``case_glob`` and ``data_dir`` to your series and pick the reference
   with ``reference_time_frame``. If you have a separate breath-hold or
   contrast-enhanced volume, pass it as ``reference_image`` instead of one of
   the phases - that is what the workflow is really designed for. The
   iteration schedule comes from ``SLICER_HEART_4D_CT.registrar(test_mode, ...)``,
   which already shortens it for a fast smoke test when ``test_mode`` is set.
   The saved ``.hdf`` transforms are reusable:
   :class:`~monai_physio.ProcessTransforms` applies them to meshes and labelmaps.

Tutorial 4: CT Segmentation to VTK Surfaces
===========================================

Script
   ``tutorials/tutorial_04_convert_to_vtk_slicer_heart_4d_ct.py``

   ``tutorials/tutorial_04_convert_to_vtk_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps.py`` - starts from gated
   labelmaps rather than CT, and also extracts tetrahedral meshes. Needs
   Duke-Heart-4DLabelmaps (see `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowConvertImageToVTK`, with each dataset's
   segmenter from its parameters module. The ``duke_heart`` variant passes
   its labelmaps through ``labelmap_image`` instead of segmenting a CT.

Dataset
   One frame of Slicer-Heart-CT or TCIA-4DLung - a single static volume is enough.

Requirements
   GPU recommended for segmentation; no registration, so this is the quickest
   way to confirm your environment and model weights work.

Preview
   .. figure:: assets/tutorial_04_heart.gif
      :alt: Cardiac surfaces extracted from a CT phase
      :width: 90%

      Cardiac anatomy surfaces exported from one CT phase.

   .. figure:: assets/tutorial_04_lung.png
      :alt: Lung surfaces extracted from a CT phase
      :width: 90%

      The same workflow on a TCIA-4DLung respiratory case.

   .. figure:: assets/tutorial_04_duke_heart.png
      :alt: Heart surfaces extracted from a gated Duke labelmap
      :width: 90%

      The ``duke_heart`` variant, which starts from a gated labelmap rather than
      a CT and also writes tetrahedral meshes.

Inner API usage
   .. code-block:: python

      workflow = WorkflowConvertImageToVTK(
          segmentation_method=SLICER_HEART_4D_CT.segmenter(test_mode),
      )
      workflow.set_surface_reduction_rate(SLICER_HEART_4D_CT.surface_reduction_rate)
      workflow.set_extract_label_surfaces(True)
      result = workflow.process(
          input_image=ct_image,
      )
      WorkflowConvertImageToVTK.save_combined_surfaces(
          result["label_surfaces"], "patient_surfaces.vtp"
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_04_convert_to_vtk_slicer_heart_4d_ct.py
      python tutorials/tutorial_04_convert_to_vtk_tcia_lung_4d_ct.py

Outputs
   ``patient_surfaces.vtp`` (all anatomy in one mesh, with a per-cell
   ``SegmentationLabelIds`` array so each cell still names the structure it came
   from), per-group and per-label ``.vtp`` files, ``patient_labelmap.mha`` and
   two screenshots, under
   ``tutorials/output/tutorial_04_convert_to_vtk_{slicer_heart,tcia_lung}_4d_ct/``.

Adapt to your data
   Change the input volume path, then choose the segmenter matching your scan:
   contrast versus non-contrast CT, or
   :class:`~monai_physio.SegmentNVSegmentCTMRI` for CT **and** MRI. Raise
   ``surface_reduction_rate`` in the tutorial's parameter module toward ``1.0``
   for lighter meshes. Every
   segmenter declares its own labels through
   :class:`~monai_physio.AnatomyTaxonomy`, so downstream grouping and USD
   materials follow automatically - see :doc:`api/segmentation/index`.

Tutorial 5: VTK Surfaces to Animated USD
========================================

Script
   ``tutorials/tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct.py``

   ``tutorials/tutorial_05_convert_vtk_to_usd_duke_heart_4d_labelmaps.py`` - the 4D counterpart,
   animating Tutorial 4 (duke heart)'s per-phase surfaces. Needs
   Duke-Heart-4DLabelmaps (see `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowConvertVTKToUSD`.

Dataset
   Tutorial 4's per-structure ``patient_*.vtp`` surfaces - no image data, no
   download.

Requirements
   CPU only, seconds to run. The cheapest tutorial in the set.

Preview
   .. figure:: assets/tutorial_05_heart_vtk_to_usd.png
      :alt: Cardiac surfaces rendered from the exported USD scene
      :width: 90%

      The exported USD scene, split by anatomy and painted with OmniSurface
      materials.

Inner API usage
   .. code-block:: python

      workflow = WorkflowConvertVTKToUSD(
      )
      workflow.set_appearance("anatomy")
      workflow.set_static_merge(True)
      workflow.set_separate_by_connectivity(True)
      results = workflow.process(
          input_meshes=meshes,
          usd_project_name=project_name,
          output_directory=output_dir,
      )

   Each input surface keeps the structure name that
   :class:`~monai_physio.WorkflowConvertImageToVTK` wrote into its
   ``field_data['SegmentationLabelNames']``. That name becomes the USD prim
   name and, with ``anatomy_type`` left unset, selects the prim's material -
   so the left chambers, right chambers, myocardium and great vessels each get
   their own look rather than one shared heart material.

Run
   .. code-block:: bash

      python tutorials/tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct.py

Outputs
   The USD scene and a rendered screenshot under
   ``tutorials/output/tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct/``.

Adapt to your data
   ``input_meshes`` takes any list of PyVista meshes - pass one per time point,
   in order, for an animated scene instead of a static one (drop
   ``static_merge``), and set ``frames_per_second`` to control playback.
   ``appearance="anatomy"`` binds per-organ materials through
   :class:`~monai_physio.ProcessUSDAnatomy`; set ``anatomy_type`` to force one
   palette onto every object, or ``object_names`` to name the prims yourself.
   For file-in, file-out conversion without Python, see
   :doc:`cli_scripts/vtk_to_usd`.

Tutorial 6: Create a PCA Shape Model
====================================

Script
   ``tutorials/tutorial_06_create_statistical_model_kcl_heart_4d_meshes.py``

   ``tutorials/tutorial_06_create_statistical_model_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_06_create_statistical_model_duke_heart_4d_labelmaps.py`` - builds the
   cardiac model the ``duke_heart`` surrogate chain trains against. Needs
   Duke-Heart-4DLabelmaps (see `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowCreateStatisticalModel`; the lung variant
   first builds an unbiased atlas with
   :class:`~monai_physio.WorkflowCreateMeanSurface`.

Dataset
   KCL-Heart-Model (auto-download) for the heart. The lung variant starts from
   raw TCIA-4DLung volumes, segmenting each case's g070 phase itself. The held-out
   case ``103_HM10395`` is left out of the model.

Requirements
   The heart variant is CPU-only and quick. **The lung variant is the slowest
   of Tutorials 1-7**: one GPU segmentation per case, then a deformable
   registration per case per atlas iteration. Every intermediate is cached, so
   a re-run costs almost nothing.

Preview
   .. figure:: assets/tutorial_06_heart_modes_of_variation.png
      :alt: Cardiac shape model modes of variation
      :width: 90%

      Heart model: the mean shape at ±2σ along its leading modes.

   .. figure:: assets/tutorial_06_lung_modes_of_variation.png
      :alt: Lung shape model modes of variation
      :width: 90%

      The same decomposition for the lung population.

Inner API usage
   .. code-block:: python

      mean_workflow = WorkflowCreateMeanSurface(surfaces=sample_surfaces)
      mean_workflow.set_number_of_iterations(mean_surface_iterations)
      reference_surface = mean_workflow.process()["mean_surface"]

      workflow = WorkflowCreateStatisticalModel(
          sample_meshes=sample_surfaces,
          reference_mesh=reference_surface,
      )
      workflow.set_number_of_pca_components(number_of_pca_components)
      result = workflow.process()

Run
   .. code-block:: bash

      python tutorials/tutorial_06_create_statistical_model_kcl_heart_4d_meshes.py
      python tutorials/tutorial_06_create_statistical_model_tcia_lung_4d_ct.py

Outputs
   ``pca_model.json``, ``pca_mean_surface.vtp``, the ±2σ mode surfaces and
   their renders, under
   ``tutorials/output/tutorial_06_create_statistical_model_{kcl_heart_4d_meshes,tcia_lung_4d_ct}/``.
   The lung variant also leaves its per-case segmentations there, which Tutorial 8
   reuses.

Adapt to your data
   The workflow wants a population of meshes plus one reference; point
   ``sample_meshes`` at your own cohort and let
   :class:`~monai_physio.WorkflowCreateMeanSurface` build the reference when no
   natural template exists. ``number_of_pca_components`` trades fidelity
   against cohort size - you need more subjects than modes. The saved
   ``pca_model.json`` is the portable artifact: Tutorials 7 and 8 and
   :doc:`cli_scripts/create_statistical_model` all speak it.

Tutorial 7: Fit the Shape Model to a Patient
============================================

Script
   ``tutorials/tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes.py``

   ``tutorials/tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_07_fit_statistical_model_to_patient_duke_heart_4d_labelmaps.py`` -
   fits the Tutorial 6 (duke heart) model. Needs Duke-Heart-4DLabelmaps (see
   `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient`.

Dataset
   Tutorial 6's model plus one patient scan. The lung variant fits to
   ``Chest-CT`` - an ungated, single-acquisition chest CT, the kind a
   patient-specific model is normally fitted to. See
   ``data/Chest-CT/README.md`` for the data source and required citation.

Requirements
   One segmentation pass plus a PCA-constrained fit; GPU recommended for the
   segmentation, and no registration over time.

Preview
   .. figure:: assets/tutorial_07_heart_in_noncontrast_ct.gif
      :alt: Fitted heart model overlaid on a non-contrast CT
      :width: 90%

      The heart model fitted to a non-contrast scan.

   .. figure:: assets/tutorial_07_lung.gif
      :alt: Fitted lung model on the ungated Chest-CT scan
      :width: 90%

      The lung model fitted to the ungated ``Chest-CT`` volume.

Inner API usage
   .. code-block:: python

      workflow = WorkflowFitStatisticalModelToPatient(
          template_model=pca_mean,
      )
      workflow.set_use_pca_registration(
          use_pca_registration=True,
          pca_model=pca_model,
      )
      result = workflow.process(
          patient_models=[patient_surface],
          patient_image=patient_image,
          patient_labelmap=patient_labelmap,
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes.py
      python tutorials/tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct.py

Outputs
   The registered template surface, the fitted mesh, and - the piece the rest
   of the pipeline needs - ``*_registered_coefficients.json``, the patient's
   position in shape space. Under
   ``tutorials/output/tutorial_07_fit_statistical_model_to_patient_{kcl_heart_4d_meshes,tcia_lung_4d_ct}/``.

Adapt to your data
   Set the patient image path and keep the segmenter consistent with the one
   that built the model. ``labelmap_interior_object_ids`` (heart) tells the fit
   which labels are interior structures - those ids are TotalSegmentator's
   chamber labels, so change them if you change segmenter. Turn
   ``set_use_pca_registration`` off to fall back to an unconstrained
   template-to-patient fit when you have no model. The CLI equivalent is
   :doc:`cli_scripts/fit_statistical_model_to_patient`.

Tutorial 8: Propagate the Shape Model Through 4D
================================================

Script
   ``tutorials/tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps.py`` - the same
   fit-then-propagate pass over cardiac phases, using
   :class:`~monai_physio.RegisterModelsDistanceMaps` in place of the image
   registration. Needs Duke-Heart-4DLabelmaps (see `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` at the reference
   phase, then :class:`~monai_physio.WorkflowReconstruct4D` to carry
   the fitted surface through every other phase.

Dataset
   TCIA-4DLung, plus Tutorial 6 (lung)'s model. Tutorial 2's finetuned distance-map
   ICON weights are used by the model fit when present; without them the
   tutorial warns and fits with the stock uniGradICON weights.

Requirements
   GPU required, and the heaviest registration workload in the set: one
   segmentation and one fit per case, plus one registration per phase per case.

Preview
   .. figure:: assets/tutorial_08_lung.gif
      :alt: Fitted lung shape model carried through every respiratory phase
      :width: 90%

      The fitted shape-model surface propagated across the phases of a
      TCIA-4DLung case.

   .. figure:: assets/tutorial_08_duke_heart_def_mag.gif
      :alt: Deformation magnitude over the propagated heart surface
      :width: 90%

      The ``duke_heart`` variant, coloured by deformation magnitude across the
      cardiac phases.

Inner API usage
   .. code-block:: python

      fit_workflow = WorkflowFitStatisticalModelToPatient(
          template_model=pca_mean_surface,
      )
      fit_workflow.prepare_patient(
          patient_models=[lung_surface],
          patient_image=reference_image,
          patient_labelmap=lung_labelmap,
      )
      fit_workflow.set_use_pca_registration(True, pca_model=pca_model)

      reg_workflow = WorkflowReconstruct4D(
          registration_method=registration_method,
      )
      reg_workflow.set_register_reference_time_frame_to_reference_image(False)
      reg_workflow.prepare_series(
          time_series_images=time_series,
          reference_image=reference_image,
          reference_time_frame=phase_ids.index(reference_phase),
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py

Outputs
   Per case, under
   ``tutorials/output/tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct/<case>/``:
   the fitted reference surface, its PCA coefficients, and one warped surface plus
   fixed_to_moving/moving_to_fixed transform per phase. Those per-phase
   surfaces are exactly the training set Tutorial 9 consumes.

Adapt to your data
   Point ``data_dir`` at a directory of per-case 4D series and set
   ``reference_phase`` to the phase your model was built at; the case and phase
   file patterns are two globs near the top of the script. Everything is cached
   per case, so adding a subject re-runs only that subject.

Tutorial 9: Train a PhysicsNeMo Surrogate
=========================================

Script
   ``tutorials/tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps.py`` - trains the
   cardiac network Tutorial 13 uses for its heartbeat. Needs
   Duke-Heart-4DLabelmaps (see `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowTrainPhysicsNeMo` driving
   :class:`~monai_physio.TrainPhysicsNeMoMGN`, then
   :class:`~monai_physio.WorkflowInferPhysicsNeMo` and
   :class:`~monai_physio.WorkflowInferMovement` to score the held-out case. A
   fully connected :class:`~monai_physio.TrainPhysicsNeMoMLP` method is a
   drop-in replacement; no separate tutorial ships for it.

Dataset
   Tutorial 8's per-phase surfaces and Tutorial 6 (lung)'s mean surface. The
   tutorial writes one JSON manifest per case, plus the per-vertex displacement
   targets those manifests point at.

Requirements
   GPU, Python >= 3.11. 1500 epochs by default.

Preview
   .. figure:: assets/tutorial_09_lung_motion.gif
      :alt: Predicted lung motion across the respiratory cycle
      :width: 90%

      The held-out lung case, predicted at every stage by the trained network.

   .. figure:: assets/tutorial_09_lung_rmse.gif
      :alt: Per-vertex RMSE of the predicted lung surface
      :width: 90%

      The same surface coloured by per-vertex error against the registration
      that produced the training data.

   .. figure:: assets/tutorial_09_lung_deformation_magnitude.gif
      :alt: Deformation magnitude over the lung surface
      :width: 90%

      Deformation magnitude, which is what the error above should be read
      against - the largest errors sit where the motion is largest.

   .. figure:: assets/tutorial_09_duke_heart_motion.gif
      :alt: Predicted heart motion across the cardiac cycle
      :width: 90%

      The ``duke_heart`` variant over a cardiac cycle, with its own RMSE and
      deformation-magnitude captures in
      ``tutorial_09_duke_heart_rmse.gif`` and
      ``tutorial_09_duke_heart_deformation_magnitude.gif``.

Inner API usage
   .. code-block:: python

      training_method = TrainPhysicsNeMoMGN()
      training_method.set_epochs(epochs)
      training_method.set_processor_size(processor_size)

      train_workflow = WorkflowTrainPhysicsNeMo(
          train_manifests=train_manifests,
          val_manifests=val_manifests,
          pca_mean_mesh=ssm_mean_surface_file,
          output_directory=output_dir,
          training_method=training_method,
      )
      train_result = train_workflow.process()

Run
   .. code-block:: bash

      python tutorials/tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py

Outputs
   ``mgn_stage_model.pt``, its metadata and loss/RMSE logs, in the shared
   weights directory Tutorial 10 reads
   (``tutorials/network_weights/physicsnemo_mgn_lung_motion/``, a fresh sibling
   of it when resuming). The per-case manifests and the held-out evaluation
   under ``eval_mgn/`` stay in
   ``tutorials/output/tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct/``.
   A pretrained checkpoint is also available via
   ``monai-physio-download-data PhysicsNeMo-MGN-Lung-Motion``, which extracts
   to that same weights directory - a shortcut to skip this tutorial and
   start at Tutorial 10.

Adapt to your data
   The contract is the manifest, not the tutorial. Each JSON names a reference
   mesh, a PCA coefficient file, a ``target_array`` name and one entry per
   phase; the workflow reads that array verbatim, so the target can be
   displacement - as here - or any per-point quantity of any width. Produce
   manifests in that shape from your own pipeline and nothing else changes.
   See :doc:`api/physicsnemo/index` for the schema, and
   :doc:`cli_scripts/train_physicsnemo` for the command-line path.

Tutorial 10: Predict Motion With the Surrogate
==============================================

Script
   ``tutorials/tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_10_infer_physicsnemo_mgn_duke_heart_4d_labelmaps.py`` - the same
   prediction over a cardiac cycle. Needs Duke-Heart-4DLabelmaps (see
   `Before You Start`_).

Workflow
   :class:`~monai_physio.WorkflowInferPhysicsNeMo` for the raw prediction,
   :class:`~monai_physio.WorkflowInferMovement` to turn it back into geometry,
   and :class:`~monai_physio.WorkflowConvertVTKToUSD` to export it.

Dataset
   Tutorial 8's fitted surfaces for one case, and Tutorial 9's checkpoint -
   or, to skip Tutorial 9 entirely, the same checkpoint fetched with
   ``monai-physio-download-data PhysicsNeMo-MGN-Lung-Motion``.

Requirements
   Trivial - one forward pass per stage replaces the per-phase registration
   solve that produced the training data.

Preview
   .. figure:: assets/tutorial_10_lung_motion_usd.gif
      :alt: Animated USD of the predicted lung motion
      :width: 90%

      The exported USD scene, played back over the respiratory cycle - every
      frame a forward pass rather than a registration solve.

   .. figure:: assets/tutorial_10_duke_heart_motion_usd.gif
      :alt: Animated USD of the predicted heart motion
      :width: 90%

      The ``duke_heart`` variant over a cardiac cycle.

Inner API usage
   .. code-block:: python

      infer_workflow = WorkflowInferPhysicsNeMo(
          model_directory=model_dir,
          epoch=epoch,
      )
      movement = WorkflowInferMovement(infer_workflow)
      movement.set_warp_interpolation("linear")
      movement.set_warp_background_value(-1000.0)
      movement.set_anatomy_type("lung")
      infer_result = movement.process_time_series(
          shape_parameters=pca_file,
          stages=stages,
          output_directory=output_dir,
          fitted_reference_mesh=fitted_reference_mesh_file,
          ground_truth=phase_files,
          reference_image=itk.imread(str(reference_ct_file)),
          usd_project_name=f"{case_id}_mgn_motion",
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct.py

Outputs
   One predicted surface and one warped CT per stage, and one animated USD
   across all of them, under
   ``tutorials/output/tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct/<case>/``.
   The acquired phase surface is rendered beside the prediction for visual
   comparison; scoring it is Tutorial 11's job.

Adapt to your data
   Change ``case_id`` to predict a different subject, or pass ``stages`` that
   were never acquired - which is the point of the surrogate. Omit
   ``reference_image`` to write meshes without warping anything. Use
   :class:`~monai_physio.WorkflowInferPhysicsNeMo` on its own to get the raw
   target array when your model predicts something other than displacement.

Tutorial 11: Score the Surrogate Against the Images
===================================================

Script
   ``tutorials/tutorial_11_evaluate_physicsnemo_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_11_evaluate_physicsnemo_duke_heart_4d_labelmaps.py``

Workflow
   :class:`~monai_physio.WorkflowEvaluateMovement`, driving
   :class:`~monai_physio.WorkflowInferMovement` and, for the lung variant,
   :class:`~monai_physio.SegmentNVSegmentCTMRI`.

Dataset
   The gated sequence itself - TCIA-4DLung for the lung, Duke-Heart-4DLabelmaps
   for the heart - plus Tutorial 8's fitted surface and Tutorial 9's checkpoint
   for the held-out case.

Requirements
   The lung variant also segments every gated frame
   on first run, so it needs a GPU and the segmentation weights; the labelmaps
   are cached, and a re-run skips them.

Preview
   .. figure:: assets/tutorial_11_lung_volumes.png
      :alt: Acquired and predicted lobe volumes across the respiratory cycle
      :width: 90%

      ``volume_vs_stage.png`` for the held-out lung case: acquired volume solid,
      predicted dashed, one pair per lobe across every gated stage.

   .. figure:: assets/tutorial_11_lung_stats.png
      :alt: Per-lobe volume difference and surface RMSE for the lung case
      :width: 90%

      The same run summarised per lobe. No Dice column - see the note below.

   .. figure:: assets/tutorial_11_duke_heart_stats.png
      :alt: Per-chamber Dice, volume difference and surface RMSE for the heart
      :width: 90%

      The ``duke_heart`` variant, which does report Dice per chamber, alongside
      its own ``tutorial_11_duke_heart_volumes.png``.

Inner API usage
   .. code-block:: python

      cohort = EvaluateMovementLung(reference_phase="g070")
      ground_truth = cohort.assemble_ground_truth(
          case_id=case_id,
          frame_directory=data_dir,
          fit_directory=case_dir,
          cache_directory=ground_truth_dir,
      )
      evaluate = WorkflowEvaluateMovement(
          movement_workflow=WorkflowInferMovement(infer_workflow),
          cohort=cohort,
      )
      evaluate.set_evaluation_spacing_mm(2.0)
      result = evaluate.process(
          case_id=case_id,
          shape_parameters=pca_file,
          fitted_reference_mesh=fitted_reference_mesh_file,
          ground_truth=ground_truth,
          output_directory=output_dir,
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_11_evaluate_physicsnemo_tcia_lung_4d_ct.py

Outputs
   ``evaluation_report.md``, ``evaluation_metrics.csv`` and
   ``volume_vs_stage.png`` under
   ``tutorials/output/tutorial_11_evaluate_physicsnemo_tcia_lung_4d_ct/<case>/``,
   carrying volume difference and surface RMSE per lobe at every gated stage;
   the duke variant adds Dice per chamber. The plot traces each structure's
   acquired and predicted volume across the stages. Report and CSV both record
   the hold-out case name, its shape parameters, and the network weights path
   with its dates, so a number can be traced back to the run that produced it.

   The lung variant calls ``set_report_dice(False)``. Dice is an overlap fraction,
   so a lobe that moves a few millimeters against its own bulk scores over 0.96
   however well or badly the motion is predicted; the column would describe the
   lobe rather than the model. Chambers change shape enough over a heartbeat for
   it to discriminate, so the duke variant keeps it.

Adapt to your data
   Change ``LOBE_LABEL_IDS`` (or ``HEART_LABEL_IDS``) to score a different set
   of structures - any label your segmenter writes and your reference frame
   contains. Raise ``evaluation_spacing_mm`` if the deformation fields do not
   fit in memory; lower it to resolve a thin wall, at the cost of its cube.

Tutorial 12: The Whole Inference Pipeline in One Script
=======================================================

Script
   ``tutorials/tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct.py``

   ``tutorials/tutorial_12_infer_cardiac_motion_duke_heart_4d_labelmaps.py``

Workflow
   :class:`~monai_physio.WorkflowConvertImageToVTK` (lung) or
   :class:`~monai_physio.ProcessSurfaceMesh` (heart),
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient`, then
   :meth:`~monai_physio.WorkflowInferMovement.process_time_series`.

Dataset
   The gated sequence alone - TCIA-4DLung for the lung, Duke-Heart-4DLabelmaps
   for the heart - plus the Tutorial 9 checkpoint (trained, or downloaded with
   ``monai-physio-download-data``), which carries the shape model it was
   trained against.
   Unlike Tutorial 10, nothing is read from Tutorial 8: this script fits the
   model to the patient itself, so the chain from image to animation runs in one
   place.

Requirements
   The output directory is emptied at the start of
   every run, so nothing is reused and the reported runtimes are the whole
   pipeline's. Neither variant registers a phase - that is what the network
   replaces, and it is why this runs in minutes where Tutorial 8 runs in hours.

Preview
   .. figure:: assets/tutorial_12_lung.gif
      :alt: Lung motion predicted end-to-end from a gated series
      :width: 90%

      The whole chain on one TCIA-4DLung case: segment, fit, infer, animate - no
      phase registered anywhere in it.

   .. figure:: assets/tutorial_12_duke_heart.gif
      :alt: Heart motion predicted end-to-end from gated labelmaps
      :width: 90%

      The ``duke_heart`` variant, starting from gated labelmaps instead of CT.

Inner API usage
   .. code-block:: python

      # The fit puts the model in this patient: coefficients condition the
      # network, and the fitted surface is what its displacements move.
      fit = WorkflowFitStatisticalModelToPatient(
          template_model=pca_mean_surface,
      )
      fit.set_use_pca_registration(
          use_pca_registration=True,
          pca_model=pca_model,
          number_of_pca_components=6,
          use_surface=False,
      )
      fit_result = fit.process(
          patient_models=[lung_surface],
          patient_image=reference_image,
          patient_labelmap=lung_labelmap,
      )

      movement = WorkflowInferMovement(infer_workflow)
      movement.set_anatomy_type("lung")
      infer_result = movement.process_time_series(
          shape_parameters=pca_coefficients_file,
          stages=stages,
          output_directory=output_dir,
          fitted_reference_mesh=fitted_reference_mesh_file,
          reference_image=reference_image,
          usd_project_name=f"{case_id}_mgn_motion",
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct.py

Outputs
   Under
   ``tutorials/output/tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct/<case>/``
   (or ``tutorial_12_infer_cardiac_motion_duke_heart_4d_labelmaps``): the
   patient's fitted ``<case>_ssm_surface.vtp`` and ``<case>_ssm_pca_coefficients.json``, one
   predicted ``*_pred.vtp`` surface and one ``*_warped.mha`` volume per stage,
   ``<case>_mgn_motion.usd`` animating the whole cycle, and
   ``<case>_runtimes.csv`` timing each step of the run.

Adapt to your data
   Point the script at any case of the same cohort by changing ``case_id``; the
   stages come from the filenames, so a sequence with a different number of
   phases needs no other change. To predict stages the acquisition never
   sampled, pass your own ``stages`` list - the network is continuous in stage,
   and nothing downstream requires a matching image.

Tutorial 13: Breathe and Beat a Static Clinical CT
==================================================

Script
   ``tutorials/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py``

Workflow
   :class:`~monai_physio.WorkflowInferMovement` over both Tutorial 9 networks,
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` for the heart fit,
   and :class:`~monai_physio.ConvertVTKToUSD` with
   :class:`~monai_physio.ProcessUSDAnatomy` for the animation.

Dataset
   ``data/Chest-CT/Chest-CT.mha``, one ungated breath-hold scan, plus Tutorial 7
   (lung)'s fit of it and both Tutorial 9 checkpoints (trained or downloaded).
   No 4D acquisition is involved: every deformation comes from a network, none
   from a registration.
   See ``data/Chest-CT/README.md`` for the data source and required citation.

Requirements
   Simpleware Medical for the heart
   segmentation. Both segmentations and the heart fit are cached, so a re-run
   goes straight to inference. Budget disk: 100 combined frames, each with its
   own warped CT and labelmap, come to roughly 43 GB.

Preview
   .. figure:: assets/tutorial_13_combined_motion_usd.gif
      :alt: Combined heart and lung surface motion on a static clinical CT
      :width: 90%

      ``heart_and_lung_motion.usd``: one ungated breath-hold scan, breathing and
      beating at once, with every deformation coming from a network and none
      from a registration.

   .. figure:: assets/tutorial_13_combined_motion_ct.gif
      :alt: The static CT warped by the same combined heart and lung motion
      :width: 90%

      The same per-frame deformation applied to the CT itself - the voxels move
      with the surfaces, so the scan breathes and beats along with them.

Inner API usage
   .. code-block:: python

      infer = WorkflowInferMovement(
          WorkflowInferPhysicsNeMo(model_directory=lung_model_dir)
      )
      # "forward" moves mesh vertices; "inverse" is what resampling an image
      # into the stage's frame needs.
      field = infer.create_deformation_field(
          shape_parameters=lung_coefficients_file,
          stage=0.0,
          reference_image=patient_image,
          fitted_reference_mesh=lung_fitted_reference_mesh_file,
          direction="forward",
      )
      transform = ProcessTransforms().smooth_deformation_field_transform(
          field["deformation_field"], 15.0, field["weight_image"]
      )

Run
   .. code-block:: bash

      python tutorials/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct/``:
   one 4D USD per rhythm (``breathing_lungs.usd``, ``beating_heart.usd``), 100 combined frames as VTP
   plus ``heart_and_lung_motion.usd`` split by anatomy and painted with organ
   materials, and the CT and labelmap warped by the same per-frame deformation.

Adapt to your data
   Point ``patient_image_file`` at your own chest CT and rerun Tutorial 7 (lung)
   on it to get the lung fit; the heart fit happens inside this script. Change
   ``cardiac_cycles_per_phase`` to re-time the heartbeat against the breath, and
   the two ``*_sigma_mm`` values to change how far each rhythm's surface motion
   is carried into the surrounding tissue.

Tutorial 14: Sweep the Shape Parameters
=======================================

Script
   ``tutorials/tutorial_14_shape_parameter_sweep_tcia_lung_4d_ct.py`` (TCIA-4DLung)

   ``tutorials/tutorial_14_shape_parameter_sweep_duke_heart_4d_labelmaps.py``
   (Duke-Heart-4DLabelmaps)

Workflow
   :class:`~monai_physio.WorkflowInferPhysicsNeMo` driving
   :class:`~monai_physio.InferPhysicsNeMoMGN`, scored by
   :class:`~monai_physio.WorkflowEvaluateMovement` once per grid point.

Dataset
   The held-out case of Tutorial 9, plus its Tutorial 8 fit and the Tutorial 9
   checkpoint. A downloaded checkpoint is accepted only if it was trained on
   the same Tutorial 6 shape model Tutorial 8 fitted with; the script checks.

Requirements
   A GPU, and the
   segmentation weights --- every grid point is scored against independently
   segmented frames, exactly as Tutorial 11 scores its one fit.

Preview
   .. figure:: assets/tutorial_14_duke_heart_parameter_sweep.png
      :alt: Displacement error across the shape-parameter sweep grid
      :width: 90%

      The Duke Heart variant's sweep summary: pooled displacement error at
      every grid point, with the all-zero combination as the unperturbed
      baseline. No lung-variant figure exists yet.

What it does
   Tutorial 11 scores the inferred motion at the one point in shape space the
   statistical-model fit happened to land on. This tutorial sweeps that point:
   it perturbs the first few PCA coefficients over a grid, re-infers the whole
   cycle at every combination, and scores each the way Tutorial 11 scores its
   single fit.

   Only the coefficients handed to the network change. The reference anatomy
   stays the Tutorial 8 fitted surface at every grid point, so what the
   perturbation moves is the displacement field the MeshGraphNet infers, not
   the patient's own shape. The sweep therefore isolates the network's
   sensitivity to its shape conditioning. Because the reference surface, the
   reference labelmap and the acquired frames are identical across the grid,
   every combination is scored on the same evaluation grid and the figures are
   directly comparable point to point.

   The all-zero combination is in the grid, so the unperturbed score comes out
   of the same code path as every perturbed one.
   ``number_of_modes_to_vary``, ``perturbation_range`` and
   ``perturbation_step`` set the grid; the default is ``5 ** 2 = 25``
   combinations, each costing one Tutorial 11 run.

   Read the sweep by the displacement columns rather than by Dice: a perturbed
   coefficient can leave a structure the same size in the same place and still
   move every point of it wrong, which the labelmap metrics cannot see.

Run
   .. code-block:: bash

      python tutorials/tutorial_14_shape_parameter_sweep_tcia_lung_4d_ct.py

      python tutorials/tutorial_14_shape_parameter_sweep_duke_heart_4d_labelmaps.py

Outputs
   Under ``tutorials/output/tutorial_14_shape_parameter_sweep_<data source>/<case>/``:
   ``shape_sweep_metrics.csv`` with one row per combination, stage and
   structure, ``shape_sweep_summary.csv`` with one row per combination carrying
   that combination's pooled displacement error, and one ``combo_<NNN>/``
   directory per grid point holding its own Tutorial 11 style report,
   predicted surfaces and warped labelmaps.

Adapt to your data
   ``number_of_modes_to_vary``, ``perturbation_step`` and
   ``evaluation_spacing_mm`` are the cost knobs --- the grid is exponential in
   the first. Point ``case_id`` at a different subject to sweep that one
   instead.

Tutorial 15: Leave-One-Out Cross-Validation
===========================================

Script
   ``tutorials/tutorial_15_leave_one_out_tcia_lung_4d_ct.py`` (TCIA-4DLung)

   ``tutorials/tutorial_15_leave_one_out_duke_heart_4d_labelmaps.py``
   (Duke-Heart-4DLabelmaps)

Workflow
   :class:`~monai_physio.WorkflowCreateMeanSurface` and
   :class:`~monai_physio.WorkflowCreateStatisticalModel` per fold,
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` per case,
   :class:`~monai_physio.WorkflowTrainPhysicsNeMo` driving
   :class:`~monai_physio.TrainPhysicsNeMoMGN`, and
   :class:`~monai_physio.WorkflowEvaluateMovement` on the held-out case.

Dataset
   The whole cohort, and nothing else. Tutorials 6, 8 and 9 outputs are reused
   as a cache when they are present, but every fold builds its own shape model,
   its own fits and its own network.

Requirements
   Written for a
   multi-GPU Linux host, though it runs as a single process too.

Preview
   .. figure:: assets/tutorial_15_lung.png
      :alt: Leave-one-out cross-validation error by fold for the lung cohort
      :width: 90%

      Held-out prediction error for each fold's lung case, scored against
      that fold's own PCA model, fits and network rather than one built from
      the whole cohort.

What it does
   Tutorials 6 through 11 report accuracy for one fixed held-out case, which is
   a single observation: it says nothing about how far the number would move
   had a different patient been held out. This tutorial runs that chain once
   per fold. Each fold rebuilds the PCA model from the population *without* its
   held-out case, refits the cohort to that model, retrains the MeshGraphNet on
   the other cases, infers the held-out case at every acquired stage, and scores
   it against that stage's own ground truth. Rebuilding is the point --- a model
   built once from everyone has already seen every case, so scoring against it
   measures recall rather than generalization.

   ``number_of_leave_one_out_runs`` near the top of each script sets the fold
   count and defaults to 5.

   Two things do not depend on which case is held out --- the segmentations
   and, for the lung, the phase-to-reference image registrations --- so they
   are computed once into ``shared/`` and reused. Hoisting the registrations is
   what makes the lung variant tractable. The Duke variant cannot hoist its
   frame registrations: they warp the fold's own fitted surface, which changes
   with the fold, so a Duke fold costs materially more than a lung one.

Run
   .. code-block:: bash

      # One process
      python tutorials/tutorial_15_leave_one_out_tcia_lung_4d_ct.py
      python tutorials/tutorial_15_leave_one_out_duke_heart_4d_labelmaps.py

      # Data-parallel training and rank-split per-case loops
      torchrun --standalone --nproc_per_node=8 \
          tutorials/tutorial_15_leave_one_out_tcia_lung_4d_ct.py
      torchrun --standalone --nproc_per_node=8 \
          tutorials/tutorial_15_leave_one_out_duke_heart_4d_labelmaps.py

Outputs
   Under ``tutorials/output/tutorial_15_leave_one_out_<data source>/``:
   ``loo_metrics.csv`` with every metric row of every fold, ``loo_report.md``
   with the per-structure mean and standard deviation across folds,
   ``loo_metrics_by_label.png`` as the matching box plot, and one
   ``fold_<case>/`` directory per fold holding that fold's shape model, fits,
   manifests, weights and evaluation.

Adapt to your data
   Raise ``number_of_leave_one_out_runs`` to the cohort size for a full
   leave-one-out study; the runtime is linear in it. ``epochs`` and
   ``batch_size`` mirror Tutorial 9 so each fold's network is comparable to the
   one that tutorial trains --- lower them for a quicker sweep, at the cost of
   comparability.

Tutorial 16: Build a Volumetric Shape Model of the Myocardium
==============================================================

Script
   ``tutorials/tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps.py``

Workflow
   :class:`~monai_physio.WorkflowCreateStatisticalModel` with
   ``solve_for_surface_pca=False`` on a tetrahedral template built by
   :meth:`~monai_physio.ProcessVolumetricMesh.extract_label_tetrahedra_vtk` and
   :meth:`~monai_physio.ProcessVolumetricMesh.trim_tetrahedra_to_surface`, then
   :class:`~monai_physio.WorkflowFitStatisticalModelToPatient` per case and
   gated frame.

Dataset
   Duke-Heart-4DLabelmaps, plus Tutorial 4 (duke heart)'s surfaces and,
   optionally, Tutorial 2's finetuned distance-map ICON weights --- the stock
   uniGradICON weights are used when absent, which understates the
   population's variance. Nothing in Tutorials 1 to 15 is modified. See
   ``data/Duke-Heart-4DLabelmaps/README.md`` for the data source, its CC BY
   license, and required citation.

Requirements
   A CUDA GPU is required --- every registration runs on one. This is the most
   expensive tutorial in the chain: an atlas pass over the population, one
   deformable registration per case for the model, then one fit plus one
   registration per gated frame per case, against a template far denser than
   the surface one. Every stage is cached, so a re-run only redoes what is
   missing.

.. TODO(image): no preview media exists yet for Tutorial 16. Add a render of
   ``pca_mean_surface.vtp`` or the tetrahedral template once one is captured,
   matching the ``Preview`` pattern used by the other tutorials.

What it does
   Tutorials 9 and 10 predict cardiac motion from a surface shape model, which
   has no interior and so cannot form a deformation gradient --- the quantity
   Tutorial 17's strain energy needs. This tutorial rebuilds the same model
   volumetrically: it builds the unbiased mean surface exactly as Tutorial 6
   does, fills it with tetrahedra (holding every cell above a scaled Jacobian
   of 0.1), decomposes the population into shape modes against that
   tetrahedral template, and fits the model to every case and cardiac phase.
   Because every subject inherits the template's topology, one set of element
   node ids stays valid across the cohort.

   Only the reference mesh has to be volumetric: correspondence is
   established by warping it through each subject's displacement field, which
   carries interior nodes along, while the samples merely supply the distance
   maps that drive the registration.

   The last step writes one training manifest per case, naming each frame's
   displacement from that case's *own* fitted reference rather than the
   population mean --- the physics residual Tutorial 17 trains against is
   measured at the fitted reference's points, and measuring against the mean
   would charge every subject a strain energy for merely being shaped unlike
   it.

Run
   .. code-block:: bash

      python tutorials/tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps.py

Outputs
   Under ``tutorials/output/tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps/``:
   ``ssm_template.vtu`` (the tetrahedral template), ``pca_model.json`` and
   ``pca_mean.vtu`` (the volumetric shape model), ``pca_mean_surface.vtp``
   (its boundary, for display), one ``<case>/`` directory of fitted and
   phase-propagated models per case, and ``manifests/`` for Tutorial 17.

Adapt to your data
   ``ssm_element_size_mm`` in ``parameters_duke_heart_4d_labelmaps_physics.py`` is
   the one number that decides how much of the myocardium the physics term
   ever sees, because ``extract_label_tetrahedra_vtk`` resamples with a vote and
   drops any wall thinner than the element size. Measured against the 208,259 mm^3
   the Duke mean surface encloses, the template holds 99.5% of it at 1.0 mm
   (305,696 nodes), 88.3% at 1.5 mm (100,903 nodes) and 72.1% at 2.0 mm
   (43,826 nodes); the default is 1.5 mm.

Tutorial 17: Train a Mechanics-Aware Cardiac Motion Surrogate
==============================================================

Script
   ``tutorials/tutorial_17_physics_informed_motion_train_duke_heart_4d_labelmaps.py``

Workflow
   :class:`~monai_physio.WorkflowTrainPhysicsNeMo` driving
   :class:`~monai_physio.TrainPhysicsNeMoPhysicsInformedMotion`.

Dataset
   Tutorial 16 output: ``manifests/*_manifest.json``, ``pca_mean.vtu`` and
   ``ssm_template.vtu``.

Requirements
   A CUDA GPU is required. The mesh graph is several times larger than
   Tutorial 9's surface one, so expect to lower ``batch_size`` and leave
   gradient checkpointing on; training the ablation baseline (on by default)
   doubles the run.

.. TODO(image): no preview media exists yet for Tutorial 17. Add the
   ``training_losses.png`` comparison of both runs' loss curves once one is
   captured, matching the ``Preview`` pattern used by the other tutorials.

What it does
   Trains the same MeshGraphNet architecture Tutorial 9 trains, on the
   volumetric shape model Tutorial 16 built, but scores it against a
   neo-Hookean strain energy as well as against measured displacement.
   Tutorial 9's loss is L2 on displacement alone, so it has no opinion about
   motion no myocardium could undergo --- an element may inflate, thin past
   what tissue allows, or invert outright, and the loss only notices to the
   extent the vertices land in the wrong place. A strain energy prices exactly
   those deformations. The loss becomes::

       data + lambda_physics * (strain_energy + incompressibility)

   with the strain energy of a compressible neo-Hookean solid,

       W = (mu / 2)(I1 - 3) - mu ln(J) + (lambda / 2) ln(J)^2

   evaluated from the deformation gradient of each tetrahedron via PhysicsNeMo
   Sym's least-squares gradient reconstruction, its method for unstructured
   meshes.

   The residual is measured against each case's own fitted reference model,
   not the population mean: the targets are displacements from that
   reference, so it is the undeformed state. Measuring against the mean would
   confuse variation between subjects with deformation within one.

   By default a second model trains on identical data with
   ``lambda_physics = 0``. That ablation is the only comparison that isolates
   the physics term --- comparing against Tutorial 9 instead would confound it
   with the change from a surface shape model to a volumetric one --- and
   Tutorial 18 scores the two against each other.

Run
   .. code-block:: bash

      python tutorials/tutorial_17_physics_informed_motion_train_duke_heart_4d_labelmaps.py

Outputs
   Under ``tutorials/network_weights/physicsnemo_physics_informed_motion_duke_heart/``
   (and ``..._ablation/`` for the comparison model): the trained checkpoint
   (``physics_informed_motion_stage_model.pt``), per-epoch loss
   (``training_losses.json``), and intermittent validation RMSE
   (``training_validation_rmse.csv``). Under
   ``tutorials/output/tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps/``:
   ``training_losses.png``, both runs' loss curves.

Adapt to your data
   ``mu_kpa`` and ``lambda_lame_kpa`` in
   ``parameters_duke_heart_4d_labelmaps_physics.py`` are the tissue's constitutive
   parameters, and ``lambda_physics`` weighs the residual against a
   displacement loss scored in different units --- sweep it rather than
   trusting it. Set ``train_ablation_baseline`` to ``False`` to skip the
   comparison model.

Tutorial 18: Predict Myocardial Motion and the Stress It Implies
=================================================================

Script
   ``tutorials/tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps.py``

Workflow
   :class:`~monai_physio.WorkflowInferMovement` driving
   :class:`~monai_physio.WorkflowInferPhysicsNeMo` for both models,
   :class:`~monai_physio.WorkflowEvaluateMovement` to score them, and
   :class:`~monai_physio.ConvertVTKToUSD` (with
   :meth:`~monai_physio.ConvertVTKToUSD.compute_von_mises_stress`) for the
   export.

Dataset
   Tutorial 16 output (fitted models, manifests, template), Tutorial 17
   output (the trained networks, or the downloaded
   ``PhysicsNeMo-PhysicsInformed-Motion-Duke-Heart*`` checkpoints when they
   were trained on the same Tutorial 16 shape model; the script checks), and
   the held-out case's
   ``data/Duke-Heart-4DLabelmaps/<case>/*_labelmap.nii.gz``.

Requirements
   A CUDA GPU ---
   same as Tutorial 17. Far cheaper than Tutorials 16 and 17: two inference
   passes and two evaluations over the held-out case's gated frames, then one
   stress evaluation per frame.

.. TODO(image): no preview media exists yet for Tutorial 18. Add a still or
   clip of ``heart_physics_informed_motion.usd`` colored by von Mises stress
   once one is captured, matching the ``Preview`` pattern used by the other
   tutorials.

What it does
   Scores the mechanics-aware surrogate Tutorial 17 trained, and turns what it
   predicts into something a mechanics-aware model can say and a data-only one
   cannot: a stress field.

   It predicts the held-out case's motion with the physics-informed network
   and again with the ``lambda_physics = 0`` ablation Tutorial 17 trained on
   identical data --- the only honest comparison, since scoring against
   Tutorial 9 would confound the physics term with the change from a surface
   shape model to a volumetric one. Both are scored with
   ``WorkflowEvaluateMovement`` into one table comparing them per phase,
   including the minimum Jacobian, which says whether the predicted motion
   ever turns tissue inside out.

   It then derives the Cauchy stress each predicted deformation implies, from
   the same neo-Hookean law the training loss used, and reduces it to von
   Mises stress --- the tutorial supplies only the 9-component stress tensor,
   and ``ConvertVTKToUSD.compute_von_mises_stress`` derives the scalar ---
   before exporting the animated result to USD with a stress colormap.

   The success criterion worth holding this to is not that the
   physics-informed model wins on RMSE. It is that it is no worse while
   keeping every element's Jacobian positive: a strain energy is a prior, and
   a prior that improved the data fit would be suspicious. Read
   ``mechanics_comparison.csv`` and report what it says.

Run
   .. code-block:: bash

      python tutorials/tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps.py

Outputs
   Under ``tutorials/output/tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps/<case>/``:
   ``mechanics_comparison.csv`` (per-phase scores, both models),
   ``physics_informed/`` and ``ablation/`` (each model's predictions and
   report), ``stress/<frame>_stress.vtu`` (predicted motion carrying stress),
   and ``heart_physics_informed_motion.usd`` (animated, colored by von Mises
   stress).

Adapt to your data
   Point ``case_id`` at a different held-out subject to score that one
   instead; everything it reads comes from Tutorials 16 and 17, so no other
   change is needed.


Tutorial 19: 1D Rigid-Wall Blood Flow in the Tutorial 13 Aorta
===============================================================

Script
   ``tutorials/tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct.py``

Workflow
   :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow1DNS`, which prepares
   the aorta with :class:`~monai_physio.aorta.AortaProcessGeometry`, with
   parameters from :class:`~monai_physio.aorta.AortaFlowParameters`, all
   imported from ``monai_physio.aorta``.

Dataset
   Tutorial 13 output: ``chest_ct_merged_labelmap.mha`` (the ``aorta``,
   ``brachiocephalic_trunk``, ``common_carotid_artery_left`` and
   ``subclavian_artery_left`` labels of NV-Segment CT/MRI) and the hundred
   ``combined_labelmap_<iii>.mha`` frames, whose ``ventricle_left`` gives the
   inflow. ``tutorials/parameters_chest_3d_ct.py`` names these organs, and
   their ids come from the segmenter's taxonomy; it also holds the example
   patient inputs and the run settings of Tutorials 19-21. When run as a
   test, the heart of the test-mode Tutorial 13 output (a 3 mm copy of the
   scan and a briefly trained network) barely moves, so the reference curve
   ``CHEST_3D_CT.reference_lv_volumes_ml`` of
   ``tutorials/parameters_chest_3d_ct.py`` (72 to 40.5 mL, three beats)
   replaces its LV volume; the aorta is still the test-mode one. The chest CT that
   Tutorial 13 segments goes into the USD file.

Requirements
   ``monai-physio[aorta,view]`` and a CUDA GPU. About half a minute, most of it
   reading the frames and preparing the aorta.

What it does
   Takes the patient's heart rate and systolic and diastolic blood pressure
   as user inputs (example values 60 bpm and 112/78 mmHg; replace them with
   your patient's, for example a cuff measurement). Measures the
   left-ventricle volume of every frame and takes its loss during ejection as
   the aortic inflow, retimed to the heart rate. It then cuts the aorta
   normal to its centerline, finds the three arch branches, and evaluates a
   rigid-tube model along the centerline: the flow drops at each branch by
   that outlet's assumed share, the outlets end in Windkessels calibrated so
   that this inflow reproduces the input systolic and diastolic pressure,
   and the pressure is the inertial and Poiseuille drop to the distal outlet. It
   prints the input and the simulated root pressures; expect them within a
   few mmHg, and section-mean velocities around 0.5 m/s. The flow split is
   assumed rather than computed, and the wall does not move.

   Tutorial 13's heart is not a typical resting adult's: its LV labelmaps
   give an ejection fraction of about 44%, a stroke volume of about 32 mL
   and 1.9 L/min at 60 bpm, under two fifths of a resting adult's output
   (the experiments' USD LV mesh of the same heart gives 36 mL). Ejection is
   long, about 0.5 s, so the peak inflow (about 140 mL/s) and the speeds
   (about 0.55 m/s) are below adult values. Adult pressures with this flow
   need a total outlet resistance of about 3.8e8 Pa s/m^3, more than twice
   a resting adult's, and its proximal 6% then carries most of the pulse
   (about 24 of 33 mmHg), so the root pressure follows the shape of the
   inflow. Tutorials 20 and 21 share these properties.

Run
   .. code-block:: bash

      python tutorials/tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct/``:
   ``aorta_flow.usd``, the last beat's pressure, velocity and flow along the
   centerline and on the lumen surface as OpenUSD, for
   ``monai-physio-view aorta_flow.usd`` (:doc:`viewing_usd`); ``steps.npz``,
   ``summary.json``, ``inflow.json``, ``pressure_flow.png`` and
   ``velocity_last_beat.mp4``, the section-mean velocity along the centerline
   with the inflow curve, rendered from the USD file by
   :class:`~monai_physio.view.RecordUSD`.
   The chest CT is in the file too, shown as a coronal slice behind the aorta.

Adapt to your data
   Pass any labelmap with an aorta label to
   :meth:`~monai_physio.aorta.AortaWorkflowSimulateFlow1DNS.process`; the
   branch labels are optional, and names outside ``bct``, ``lcca`` and
   ``lsa`` need their own entry in
   :attr:`~monai_physio.aorta.AortaFlowParameters.flow_fractions`. A
   different cardiac series gives its own inflow through
   :meth:`~monai_physio.aorta.AortaProcessFlow.lv_volumes_ml` and
   :meth:`~monai_physio.aorta.AortaProcessFlow.lv_inflow`. Set
   ``systolic_pressure_mmhg``, ``diastolic_pressure_mmhg`` and
   ``heart_rate_bpm`` of :class:`~monai_physio.aorta.AortaFlowParameters` to
   your patient's measurements.

   :meth:`~monai_physio.aorta.AortaProcessFlowUSD.load_run` starts the simulation
   again from ``aorta_flow.usd`` alone, also that of Tutorials 20-23. The files of
   Tutorials 19-23 hold the aorta and the chest CT each; set ``share_case`` in
   ``tutorials/parameters_chest_3d_ct.py`` to let them refer to one file,
   ``aorta_flow_case_chest_3d_ct/case.usd`` (:doc:`developer/usd_medical_schema`).


Tutorial 20: 3D Rigid-Wall Blood Flow in the Tutorial 13 Aorta
===============================================================

Script
   ``tutorials/tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct.py``

Workflow
   :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DNS`, which prepares
   and meshes the aorta with :class:`~monai_physio.aorta.AortaProcessGeometry`
   and
   solves the flow with :class:`~monai_physio.WarpFlowNS`, with
   parameters from :class:`~monai_physio.aorta.AortaFlowParameters`;
   :meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd` writes the
   result and :class:`~monai_physio.view.RecordUSD` renders it.

Dataset
   Tutorial 13 output, as Tutorial 19: ``chest_ct_merged_labelmap.mha`` and
   the hundred ``combined_labelmap_<iii>.mha`` frames, with Tutorial 19's
   reference LV volume curve when run as a test, and the chest CT. Tutorial 19's
   ``summary.json`` is compared when present.

Requirements
   ``monai-physio[aorta,view]``, a CUDA GPU and NVIDIA cuDSS (the
   ``nvidia-cudss-cu13`` or ``-cu12`` wheel, or ``CUDSS_LIBRARY`` naming the
   library). About two minutes.

What it does
   Uses the patient inputs, inflow and calibrated outlets of Tutorial 19,
   meshes the lumen alone with netgen (2 mm tetrahedra, refined at narrow
   outlets) and solves incompressible Navier-Stokes flow with quadratic
   velocity and linear pressure on the GPU for three beats, with a blunt
   root profile and a Windkessel at every outlet. The flow split is
   computed rather than imposed. It saves the last beat's fields, renders
   the pressure of the lumen surface and streamlines of the velocity at peak
   inflow, records both over the beat as movies,
   and prints the input and
   simulated root pressures and the differences from Tutorial 19's root
   pressures and flow shares. Expect them within a few mmHg and a fraction
   of a percentage point, and peak speeds in the arch of about 0.5-1 m/s.
   The wall does not move, and time and mesh convergence are not
   established.

Run
   .. code-block:: bash

      python tutorials/tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct/``:
   ``aorta_flow.usd``, the last beat's velocity and pressure at the mesh points
   and the lumen surface as OpenUSD, for
   ``monai-physio-view aorta_flow.usd --flow streamlines``
   (:doc:`viewing_usd`); ``steps.npz``, ``run.json``, ``summary.json``,
   ``inflow.json``, ``comparison_1d.json``, ``pressure_flow.png``,
   ``peak_systole_pressure.png``, ``peak_systole_speed.png``,
   ``pressure_last_beat.mp4`` and ``velocity_last_beat.mp4``.
   The chest CT is in the file too, shown as a coronal slice behind the aorta.

Adapt to your data
   As for Tutorial 19: any labelmap with an aorta label, optional branch
   labels, an inflow from
   :meth:`~monai_physio.aorta.AortaProcessFlow.lv_inflow` and your patient's
   blood pressure and heart rate. ``element_size_mm``
   and ``dt_s`` set the mesh and time resolution.


Tutorial 21: 3D Blood Flow With a Moving Aortic Wall in the Tutorial 13 Aorta
=============================================================================

Script
   ``tutorials/tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct.py``

Workflow
   :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSINS`, which prepares
   and meshes the aorta and its wall with
   :class:`~monai_physio.aorta.AortaProcessGeometry` and couples
   :class:`~monai_physio.WarpFlowNS` to a
   :class:`~monai_physio.WarpHyperelasticWall` with
   :class:`~monai_physio.WarpFluidStructureNS`, with parameters from
   :class:`~monai_physio.aorta.AortaFlowParameters`;
   :meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd` writes the
   result and :class:`~monai_physio.view.RecordUSD` renders it.

Dataset
   Tutorial 13 output, as Tutorial 19, with its reference LV volume curve
   when run as a test, and the chest CT. Tutorial 19's and 20's
   ``summary.json`` are compared when present.

Requirements
   ``monai-physio[aorta,view]``, a CUDA GPU and NVIDIA cuDSS, as Tutorial 20.
   About 45-60 minutes.

What it does
   Uses the patient inputs and inflow of Tutorials 19 and 20, adds a wall
   shell around the lumen on a 1.25 mm grid and fills lumen and wall together
   with netgen, so that they share every interface triangle. The wall is a
   Neo-Hookean solid (1.5 mm and 1 MPa by default, meshed 3.75 mm thick at
   0.4 MPa because netgen needs three grid spacings across it), prestressed
   so that the imaged aorta is its shape at the calibrated starting
   pressure, clamped around the outlets and tethered on its outer surface.
   The workflow measures the wall's own compliance with a static wall solve
   (prestressed at the diastolic and loaded with the systolic input) and
   calibrates the outlets to the input pressures with that compliance in
   front of them. It then couples blood and wall every 2.5 ms step for
   three beats, saves the last beat's fields and wall displacement,
   renders pressure, speed and wall displacement at peak inflow, records
   the pressure, speed and wall displacement over the beat as movies, and
   prints the root
   pressures, the wall's displacement, strain, distensibility and
   Bramwell-Hill pulse-wave speed, and the differences from Tutorials 19
   and 20. Expect the diastolic root pressure near the input and the
   systolic a few mmHg below it (about 3 mmHg in a reference run). Most
   of that is the lumen being more compliant in the flow than in the static
   solve its compliance is measured with (the summary's
   ``lumen_compliance_m3_pa``, 2.47e-9 m^3/Pa in the reference run, against
   the static 2.17e-9 m^3/Pa); the run also starts at the outlet capacitor
   pressure (89.5 mmHg) rather than the periodic root pressure of the
   lumped model at that phase (92.1 mmHg). The mean pressure rises by
   about 0.5 mmHg per beat, from the lumped model's own transient and the
   three slightly unequal beats of the inflow (31.67, 31.96 and 31.89 mL),
   not from numerical leakage: each beat's volume balance closes within
   about 0.01 mL. With the wall in front of the outlets the waveform is
   rounder, so the same systolic and diastolic pressures come with a higher
   mean than in Tutorials 19 and 20 (about 94 against 92 mmHg). Expect wall displacements of about half a millimetre and a
   pulse-wave speed of a few metres per second. Keeping modulus times
   thickness is a thin-wall approximation: the surrogate wall is about
   20-35% more compliant than the 1.5 mm, 1 MPa wall it stands for, and the
   reported wall motion, strain, distensibility and wave speed are the
   surrogate's. The wall is massless and uniform, and time and mesh
   convergence are not established.

   Blood and wall are iterated to agreement in every step within the
   coupling tolerances of
   :attr:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSINS.COUPLING`. Its
   absolute tolerance, 10 nm, is looser than the FSI experiment's 1 nm: the
   interface moves only micrometres per step, so the absolute term decides
   convergence in nearly every step, and on a 1 mm netgen mesh of this
   aorta the float32 blood solve held the residual near 5-10 nm. With
   10 nm the inflow minus the outflow and the lumen's volume change stays
   within about 0.4% of the peak inflow.

Run
   .. code-block:: bash

      python tutorials/tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct/``:
   ``aorta_flow.usd``, the last beat's velocity and pressure at the points of the
   moving mesh, and the lumen surface with the wall displacement, as OpenUSD, for
   ``monai-physio-view aorta_flow.usd`` (:doc:`viewing_usd`); ``steps.npz``,
   ``run.json``, ``summary.json``, ``inflow.json``, ``comparison.json``,
   ``pressure_flow.png``, ``peak_systole_pressure.png``,
   ``peak_systole_speed.png``, ``peak_systole_displacement.png``,
   ``pressure_last_beat.mp4``, ``velocity_last_beat.mp4`` and
   ``displacement_last_beat.mp4``.
   The chest CT is in the file too, shown as a coronal slice behind the aorta.

Adapt to your data
   As for Tutorial 19, plus the wall fields of
   :class:`~monai_physio.aorta.AortaFlowParameters` (``young_modulus_pa``,
   ``poisson_ratio``, ``wall_thickness_mm``, ``tether_stiffness_pa_m``).
   ``spacing_mm`` sets the mesh size and so the run time, which grows about
   as its inverse cube.


Tutorial 22: 3D Rigid-Wall Lattice-Boltzmann Blood Flow in the Tutorial 13 Aorta
================================================================================
Script
   ``tutorials/tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct.py``

Workflow
   :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DLB`, which prepares
   the aorta with :class:`~monai_physio.aorta.AortaProcessGeometry` and
   solves the flow with :class:`~monai_physio.WarpFlowLB`, with parameters
   from :class:`~monai_physio.aorta.AortaFlowParameters`;
   :meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd` writes the
   result and :class:`~monai_physio.view.RecordUSD` renders it.

Dataset
   Tutorial 13 output, as Tutorial 19, with its reference LV volume curve
   when run as a test, and the chest CT. Tutorial 20's ``summary.json`` is compared
   when present.

Requirements
   ``monai-physio[aorta,view]`` and a CUDA GPU. About a minute.

What it does
   Uses the patient inputs, inflow and outlets of Tutorial 20, fills the
   closed lumen surface with a 1 mm D3Q19 lattice aligned with the CT axes
   and steps weakly compressible lattice-Boltzmann flow on the GPU for three
   beats, recording every millisecond. Each lattice link that crosses the
   surface finds the wall or port triangle it crosses: interpolated
   bounce-back at the wall, a blunt root profile whose lattice flux is the
   inflow, and at every outlet a Windkessel advanced every lattice step.
   The lattice blood is slightly compressible (20 m/s artificial sound
   speed); the outlet calibration counts its compliance, about 4% of the
   total, in front of the outlets. It saves the last beat's fields, renders
   pressure and speed at peak inflow as Tutorial 20 does, records the beat's
   pressure and speed as movies and prints the differences from Tutorial
   20. In a reference run the systolic, diastolic and mean root pressures were
   within 0.7 mmHg of Tutorial 20's and the flow shares within 0.1 percentage
   points. The peak speed more than 10 mm from the outlets was 0.81 against 0.70
   m/s: on a 1 mm lattice a few nodes beside the wall run too fast, and the
   99.9th percentile of the speed, 0.55 against 0.51 m/s, compares better. The
   wall does not move, and time and lattice convergence are not established.

Run
   .. code-block:: bash

      python tutorials/tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct/``:
   ``aorta_flow.usd``, the last beat's velocity and pressure at the lattice nodes
   inside the lumen and the lumen surface as OpenUSD, for
   ``monai-physio-view aorta_flow.usd --flow streamlines``
   (:doc:`viewing_usd`); ``steps.npz``, ``run.json``, ``summary.json``,
   ``inflow.json``, ``comparison_ns.json``, ``pressure_flow.png``,
   ``peak_systole_pressure.png``, ``peak_systole_speed.png``,
   ``pressure_last_beat.mp4`` and ``velocity_last_beat.mp4``.
   The chest CT is in the file too, shown as a coronal slice behind the aorta.

Adapt to your data
   As for Tutorial 19. ``lattice_spacing_mm`` sets the lattice and so the
   run time, which grows about as its inverse fourth power at a fixed sound
   speed; ``set_sound_speed_m_s`` trades the Mach number and lattice
   compliance against the run time.


Tutorial 23: 3D Lattice-Boltzmann Blood Flow With a Moving Aortic Wall in the Tutorial 13 Aorta
================================================================================================

Script
   ``tutorials/tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct.py``

Workflow
   :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSILB`, which prepares
   and meshes the aorta and its wall as Tutorial 21 does and couples
   :class:`~monai_physio.WarpFlowLB` to a
   :class:`~monai_physio.WarpHyperelasticWall` with
   :class:`~monai_physio.WarpFluidStructureLB`, with parameters from
   :class:`~monai_physio.aorta.AortaFlowParameters`;
   :meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd` writes the
   result and :class:`~monai_physio.view.RecordUSD` renders it.

Dataset
   Tutorial 13 output, as Tutorial 19, with its reference LV volume curve
   when run as a test, and the chest CT. Tutorial 21's and 22's ``summary.json``
   are compared when present.

Requirements
   ``monai-physio[aorta,view]``, a CUDA GPU and NVIDIA cuDSS (for the wall), as
   Tutorial 21. About 35-45 minutes.

What it does
   Uses the patient inputs, inflow, geometry, wall and outlet calibration
   of Tutorial 21, but the blood is the lattice of Tutorial 22: a 1 mm D3Q19
   lattice inside the lumen surface of the FSI mesh, extended 2 mm outside
   it so that the wall can move into it, and with one relaxation time, not two,
   beside the wall, which couples in fewer iterations. The outlet calibration
   counts the lattice blood's compliance with the wall's. Every 2.5 ms step
   moves the lattice's wall once, to where the wall is at the start of the step
   (lattice nodes that the wall uncovers are filled from their fluid
   neighbours), then iterates blood and wall to agreement with the
   interface quasi-Newton method of Tutorial 21: the blood takes the wall
   velocity, and the wall takes the lattice pressure on its triangles. The
   lattice blood's compressibility makes the coupling stiffer than the
   incompressible blood's, so the relaxation is set from the wall over the
   lattice compliance, and the wall velocity the lattice sees ramps over
   each step. It saves the last beat's fields, renders pressure and speed
   at peak inflow on the voxels that stay fluid all beat and the wall
   displacement on the lumen surface, and prints the differences from
   Tutorials 21 and 22. In a reference run the root pressure was
   109.0/78.7 mmHg against Tutorial 21's 109.1/78.7 mmHg, the peak wall
   displacement 0.50 against 0.51 mm, the lumen compliance 2.48e-9
   against 2.47e-9 m^3/Pa, and the outlet flow shares agreed within 0.2
   percentage points; the peak speed away from the outlets was 0.59
   against 0.51 m/s. The coupling converged at every step, in 4.2
   iterations on average and at most 6, except for three successive steps
   that took 9 to 11. The lattice blood is weakly
   compressible and stores up to about 6% of the peak inflow while its
   pressure rises, so the net flow through the ports does not close at
   every instant as Tutorial 21's does (over the beat it closes within
   0.14%); the lattice's own mass balance closes within 2.2e-5. The wall solve takes
   about 92% of the stepping time (``lattice_seconds`` and
   ``wall_seconds`` of the series), so the run
   takes about five sixths as long as Tutorial 21 (34 against 41 minutes
   on the same GPU). The model has the assumptions of
   Tutorials 21 and 22, and time and lattice convergence are not
   established.

Run
   .. code-block:: bash

      python tutorials/tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct/``:
   ``aorta_flow.usd``, the last beat's velocity and pressure at the lattice nodes
   that stay fluid all beat, and the moving lumen surface with the wall
   displacement, as OpenUSD, for ``monai-physio-view aorta_flow.usd``
   (:doc:`viewing_usd`); ``steps.npz``, ``run.json``, ``summary.json``,
   ``inflow.json``, ``comparison.json``, ``pressure_flow.png``,
   ``peak_systole_pressure.png``, ``peak_systole_speed.png``,
   ``peak_systole_displacement.png``, ``pressure_last_beat.mp4``,
   ``velocity_last_beat.mp4`` and ``displacement_last_beat.mp4``.
   The chest CT is in the file too, shown as a coronal slice behind the aorta.

Adapt to your data
   As for Tutorials 21 and 22. ``set_margin_mm`` must exceed the largest
   wall displacement; the run stops with an error if the wall moves
   farther.


Tutorial 24: Navier-Stokes Against Lattice Boltzmann in the Tutorial 13 Aorta
=============================================================================

Script
   ``tutorials/tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct.py``

Workflow
   Reads the USD files and records of Tutorials 20-23 and runs
   :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DLB` on coarser
   lattices; :meth:`~monai_physio.aorta.AortaVisualizeFlow.save_overlay_plot`
   overlays the pressures and flows.

Dataset
   The outputs of Tutorials 20, 21, 22 and 23, and Tutorial 13's aorta.

Requirements
   ``monai-physio[aorta]`` and a CUDA GPU. Run Tutorials 20-23 and this one
   on the same GPU with nothing else running on it, so that their timings
   compare. A few minutes.

What it does
   Compares each NS model with its LB counterpart (rigid: Tutorials 20 and
   22; moving wall: 21 and 23): the last beat's root and outlet pressures
   and outlet flows, pressure and speed along the centerline at peak
   inflow, and the wall motion; the volume balance of every model; and
   each solver's mesh, setup and stepping time, wall-clock per step, per
   simulated millisecond and per beat (over the last beat, after two beats
   of warm-up) and the GPU memory it held. The LB-over-NS speedup is
   reported at the tutorial defaults and, for the rigid pair, at matched
   agreement: the coarsest LB lattice whose systolic, diastolic and mean root
   pressures and flow shares reproduce Tutorial 20's NS result within 1 mmHg
   and 1 percentage point.
   NS is the reference of the differences, but neither solver is
   converged, so matched agreement is not matched accuracy. In a
   reference run on an NVIDIA RTX PRO 6000 Blackwell (Max-Q workstation
   edition), with rigid walls the LB systolic, diastolic and mean root pressures
   were within 0.7 mmHg of the NS ones (1.4 mmHg RMS over the beat) and the flow
   shares within 0.1 percentage points; with moving walls they were within 0.2
   mmHg (0.6 mmHg RMS) and 0.2 percentage points, and the wall displacement at
   peak inflow within 4.7% RMS. Every model's beat volume balance closed within
   0.14%. Timed with the same settings in the refinement study below,
   rigid NS took 11.8 s per simulated beat and LB 2.9 s (4.1 times faster), or
   1.6 s on the 1.5 mm lattice, the coarsest there whose root pressures and flow
   shares agree with NS within the tolerances (7.4 times); end to end, with
   lumen preparation and NS meshing, the rigid runs took 66 s and 24 s (2.8
   times). With moving walls NS took 772 s and LB 672 s per beat (1.1 times; 1.2
   times end to end), because the wall solve that both share takes 92% of the LB
   stepping time. The rigid solvers held 4.3 and 0.13 GiB of GPU memory, the
   moving-wall ones 21.1 and 12.0 GiB.

   At matched accuracy the comparison changes. A rigid-wall refinement
   study on this aorta (``experiments/BloodFlow-3D-NS-LB-Refinement``: NS
   elements of 7 to 1 mm with the time step refined with them, LB lattices
   of 2 to 0.5 mm) measured the errors in systolic pressure, pulse pressure
   and the largest root-to-distal drop against the NS solution extrapolated
   to zero element size and time step. For errors up to 2 mmHg, LB took
   1.3 s per beat on a 2 mm lattice and NS 1.9 s on a 6 mm mesh. At
   1 mmHg, LB took 1.9 s and NS 4.1 s; at 0.5 mmHg, 6.1 s and 11.8 s; at
   0.25 mmHg, 33.5 s and 29.8 s. The tested lattices did not reach
   0.15 mmHg: at the default 20 m/s sound speed the LB solution extrapolates
   to about 0.5 mmHg from the NS limit, so finer lattices need not be more
   accurate. A parameter of the LB wall collision was chosen on this aorta,
   and each run fits its own outlets, so other aortas may compare
   differently. At each target LB held 14 to 22 times less GPU memory.

Run
   .. code-block:: bash

      python tutorials/tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct.py

Outputs
   Under ``tutorials/output/tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct/``:
   ``summary.json``, ``comparison_rigid.png``, ``comparison_fsi.png``,
   ``centerline_peak_systole.png``, ``wall_displacement.png`` and
   ``speed.png``.

Adapt to your data
   Run Tutorials 20-23 on your data first. ``MATCH_TOLERANCES`` and
   ``LATTICE_LADDER_MM`` set the matched-agreement search.

Tutorial 25: View the Tutorial 1 USD With the Newton Viewer
===========================================================

Script
   ``tutorials/tutorial_25_view_usd_slicer_heart_4d_ct.py``

Workflow
   :class:`~monai_physio.view.visualize_usd.VisualizeUSD` reads the time-sampled USD
   Tutorial 1 wrote, and :class:`~monai_physio.view.viewer_newton.ViewerNewton`
   draws it. The file is only read. The script renders three offscreen
   frames; set ``show_window = True`` in the script, or run
   ``monai-physio-view <file.usd>``, for the interactive window. The script
   needs the ``view`` extra; ``renderer = "rtx"`` in the script and the
   command's ``--rtx`` option need ``view-rtx``.

Outputs
   Under ``tutorials/output/tutorial_25_view_usd_slicer_heart_4d_ct/``:
   ``usd_view_start.png``, ``usd_view_middle.png`` and ``usd_view_end.png``.
   The viewer draws each mesh in one flat color; see :doc:`viewing_usd` for
   the materials an Omniverse Kit application shows.

Adapt to your data
   Point ``usd_file`` at any time-sampled USD the exporters wrote.


Where to Go Next
================

- :doc:`viewing_usd` - installing an Omniverse Kit application and opening the
  scenes these tutorials produce.
- :doc:`cli_scripts/byod_tutorials` - running the workflows on your own DICOM,
  NRRD or VTK data, including directory layout and conversion.
- :doc:`api/index` - every workflow, segmenter, registrar and utility class.
- :doc:`architecture` - how the workflow layer fits together and where to
  extend it.
- :doc:`testing` - ``tests/test_tutorials.py`` runs these scripts end-to-end
  behind the ``--run-tutorials`` flag.
