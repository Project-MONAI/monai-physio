Rigid aorta: NS and LB run time to reach a target error
=======================================================

A refinement study of the two rigid-wall 3D blood-flow solvers on the
Tutorial 24 aorta: Warp FEM Navier-Stokes (``WarpFlowNS`` through
``AortaWorkflowSimulateFlow3DNS``, Tutorial 20) and the lattice-Boltzmann
solver (``WarpFlowLB`` through ``AortaWorkflowSimulateFlow3DLB``,
Tutorial 22). Tutorial 24 compares the two at their tutorial defaults, which
measures agreement with Tutorial 20's 2 mm NS mesh; this experiment measures
accuracy against an extrapolated NS reference instead, and the run time each
solver needs to reach a given error.

What it computes
----------------

* **Ladders** (``config.json``). NS element sizes 3, 2, 1.5 and 1 mm, with
  the time step scaled with them (7.5, 5, 3.75 and 2.5 ms). LB lattice
  spacings 2, 1.5, 1.25, 1, 0.75 and 0.5 mm at the default 20 m/s sound
  speed, plus 1 mm at 40 and 80 m/s. Everything else is Tutorial 20's or
  Tutorial 22's setting: the Tutorial 13 lumen and LV inflow, RCR outlets,
  three beats, quantities from the last beat.
* **Reference.** For root systolic, diastolic, mean and pulse pressure and
  the largest root-to-distal pressure drop, ``analyze.py`` fits
  Q(h) = Q_inf + A h^p (p in [0.5, 4]) to the NS ladder with and without its
  coarsest mesh. The reference is the mean of the two Q_inf and its
  uncertainty half their difference. The 20 m/s LB ladder, fitted the same
  way, gives the LB limit.
* **Error and targets.** A run's error is its largest absolute difference
  from the reference in systolic pressure, pulse pressure and root-to-distal
  drop. For each target error the coarsest NS and LB run within it is
  reported with its warm per-beat time (Tutorial 24's ``speed``), its
  end-to-end time including meshing or voxelization, and its peak GPU memory.

How to run
----------

From the repository root, with this package installed, a CUDA GPU with NVIDIA
cuDSS (see ``../BloodFlow-3D-Rigid-Warp``) and Tutorial 13's output (its
merged labelmap, found as Tutorials 20-24 find it, through
``MONAI_PHYSIO_OUTPUT_DATA_DIR`` or ``tutorials/output``)::

  python experiments/BloodFlow-3D-NS-LB-Refinement/run.py
  python experiments/BloodFlow-3D-NS-LB-Refinement/analyze.py

``run.py`` runs each missing case in a fresh process and writes
``output/runs/<solver>_<a>_<b>.json``; an interrupted ladder resumes.
``run.py --case lb 1 20`` runs one case. The 12 cases take about 20 minutes
on the GPU below, most of it the 1 mm NS and 0.5 mm LB cases.
``analyze.py`` writes ``output/refinement.json``, ``output/refinement.md``
(the target and run tables) and ``output/refinement.tex`` (target-table
rows). Tests of the fit, and of saved records when present::

  python -m pytest experiments/BloodFlow-3D-NS-LB-Refinement

What it shows
-------------

The numbers in this section come from development runs of this code
(Windows, RTX PRO 6000 Blackwell Max-Q, Warp 1.17, float32 NS); their
outputs are not in the repository. The pressures are reproducible, but the
timings are machine- and load-specific: a rerun of the 2 mm LB case gave
identical pressures and 1.7 rather than 1.3 s per beat.

NS reference root pressures: systolic 113.50, diastolic 78.40, mean 92.01,
pulse 35.12 mmHg, root-to-distal drop 8.97 mmHg, each within 0.05 mmHg. The
LB limit at 20 m/s is 0.42 mmHg from it (pulse pressure 34.70 mmHg).

==============  ===================  =========  ===================  =========
Target (mmHg)   NS run               NS s/beat  LB run               LB s/beat
==============  ===================  =========  ===================  =========
2               3 mm (error 0.58)    4.0        1.5 mm (1.53)        1.7
1               3 mm (0.58)          4.0        1 mm (0.91)          5.3
0.5             2 mm (0.33)          12.0       0.5 mm (0.32)        70.6
0.25            1.5 mm (0.18)        30.2       not reached          -
0.15            1 mm (0.10)          153.5      not reached          -
==============  ===================  =========  ===================  =========

* LB is faster per beat only for a 2 mmHg target (2.4 times); end to end,
  where NS meshing counts, it is also faster at 1 mmHg (39 s against 32 s).
  At 0.5 mmHg NS is 5.9 times faster per beat, and below about 0.4 mmHg LB
  at 20 m/s does not get there.
* At each target LB held 8 to 22 times less GPU memory (0.10-0.56 GB against
  2.2-27.7 GB).
* A faster sound speed at 1 mm moves the result away from the reference
  (errors 0.91, 1.23 and 1.90 mmHg at 20, 40 and 80 m/s) and costs more
  lattice steps, because tau moves closer to 1/2.
* Outlet flow shares agree with the 1 mm NS run within 0.21 percentage
  points in every run, and diastolic pressure within 0.07 mmHg.

Limitations
-----------

* Rigid wall only; the FSI couplings of Tutorials 21 and 23 are not studied.
* One geometry, one inflow and one set of outlet totals.
* The NS time step is refined with the mesh, so space and time errors are
  not separated. Every run's mean pressure still drifts about 0.5 mmHg per
  beat after three beats, about the same in all runs, so it largely cancels in the
  comparison but is not a periodic state.
* The reference is an extrapolation from four meshes; the coarsest mesh's
  influence on it is the stated uncertainty, not a bound.
