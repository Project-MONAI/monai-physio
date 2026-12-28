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
  the time step scaled with them (7.5, 5, 3.75 and 2.5 ms), form the
  reference ladder; coarse NS cases at 7, 6, 5 and 4 mm (17.5, 15, 12.5 and
  10 ms) find the cheapest NS run for loose targets. LB lattice
  spacings 2, 1.5, 1.25, 1, 0.75 and 0.5 mm at the default 20 m/s sound
  speed, plus 1 mm at 40 and 80 m/s. Everything else is Tutorial 20's or
  Tutorial 22's setting: the Tutorial 13 lumen and LV inflow, RCR outlets,
  three beats, quantities from the last beat.
* **Reference.** For root systolic, diastolic, mean and pulse pressure and
  the largest root-to-distal pressure drop, ``analyze.py`` fits
  Q(h) = Q_inf + A h^p (p in [0.5, 4]) to the NS reference ladder with and
  without its coarsest mesh. The reference is the mean of the two Q_inf and
  its uncertainty half their difference. The 20 m/s LB ladder, fitted the
  same way, gives the extrapolated LB limit. The coarse NS cases and the
  faster LB sound speeds are compared with the reference but not fitted,
  and records of cases not in ``config.json`` are ignored.
* **Error and targets.** A run's error is its largest absolute difference
  from the reference in systolic pressure, pulse pressure and root-to-distal
  drop. For each target error the coarsest NS run (over both NS sets) and
  20 m/s LB run within it are reported with their warm per-beat time
  (Tutorial 24's ``speed``), their end-to-end time (the whole workflow call,
  including lumen preparation and meshing or voxelization) and their peak
  GPU memory.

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
``run.py --case lb 1 20`` runs one case. The 16 cases take about 24 minutes
on the GPU below, most of it the 1 mm NS and 0.5 mm LB cases.
``analyze.py`` writes ``output/refinement.json``, ``output/refinement.md``
(the target and run tables) and ``output/refinement.tex`` (target-table
rows). Tests of the fit, and of saved records when present::

  python -m pytest experiments/BloodFlow-3D-NS-LB-Refinement

What it shows
-------------

The numbers in this section come from development runs of this code
(Windows, RTX PRO 6000 Blackwell Max-Q, Warp 1.20, float32 NS); their
outputs are not in the repository. The pressures are reproducible, though a
change in the solver's order of rounding has moved an LB pressure by up to
0.06 mmHg. The timings are machine- and load-specific: seven runs of the
3 mm NS case gave the same pressures to 0.001 mmHg and took 4.0-4.3 s per beat, except one
of 6.8 s. The times of the first three targets are therefore medians of three
to seven runs; the last two rows ran once. Ratios are of the unrounded times.
``analyze.py`` reports single runs.

NS reference root pressures: systolic 113.50, diastolic 78.40, mean 92.01,
pulse 35.12 mmHg, root-to-distal drop 8.97 mmHg, each within about 0.05 mmHg.

==============  ===================  =========  ===================  =========
Target (mmHg)   NS run               NS s/beat  LB run               LB s/beat
==============  ===================  =========  ===================  =========
2               6 mm (error 1.88)    1.9        2 mm (1.90)          1.3
1               3 mm (0.58)          4.1        1.25 mm (0.74)       1.9
0.5             2 mm (0.33)          11.8       0.75 mm (0.37)       6.1
0.25            1.5 mm (0.18)        29.8       0.5 mm (0.19)        33.5
0.15            1 mm (0.10)          150.0      not reached          -
==============  ===================  =========  ===================  =========

* For a 2 mmHg target LB is 1.4 times faster per beat and 1.9 times faster
  end to end (18 s against 34 s). The coarse NS meshes save less than their
  element size suggests: each branch opening stays refined to eight elements
  across, so elements above 3 mm hardly shrink the mesh (about 16,500 tetrahedra
  at 6 and 7 mm against 27,300 at 3 mm), and the end-to-end time, mostly
  lumen preparation and meshing, stays at 34-44 s. At 4 mm (error 1.12) NS
  just misses 1 mmHg.
* For 1 mmHg LB is 2.2 times faster per beat and 1.9 times faster end to end
  (20 s against 38 s), and for 0.5 mmHg 1.9 times faster both ways (34 s
  against 66 s end to end). For 0.25 mmHg NS is 1.1 times faster per beat
  and LB 1.1 times faster end to end.
* The tested LB ladder did not reach 0.15 mmHg; its finest lattice, 0.5 mm,
  has an error of 0.19 mmHg. Extrapolated to a zero spacing, the 20 m/s
  ladder converges 0.48 mmHg from the NS reference (pulse pressure 34.64
  mmHg): an estimate of the difference between the converged LB and NS
  workflows, each with its own outlet fit (see Limitations), not a bound
  on the error of a finite lattice, which can be smaller where errors of
  opposite sign cancel. The systolic error changes sign between 0.75 and
  0.5 mm, so a lattice finer than 0.5 mm need not be more accurate.
* At each target LB held 14 to 22 times less GPU memory (0.10-0.56 GB against
  1.3-8.6 GB).
* The nodes beside the wall collide with two relaxation times (TRT). With the
  single one (BGK) used before, at about the same time per lattice step, the
  errors were 2.79, 1.54, 0.91 and 0.32 mmHg at 2, 1.5, 1 and 0.5 mm; now
  they are 1.90, 1.17, 0.54 and 0.19. The TRT parameter was chosen on this
  aorta (``MAGIC`` in ``warp_flow_lb.py``), so these errors are not an
  independent test of it.
* TRT can be less steady on a coarse lattice. In a separate test, pulsatile
  flow in a straight 4 mm tube with five nodes per radius, the velocity
  changed by 2-8% (relative L2, the largest of four phases) from beat to
  beat, where BGK's repeated, and the outlet pressure by about 0.01%; with
  ten or more nodes per radius both repeated. The TRT velocities were still
  nearer to those with 20 nodes per radius (within 10-15%, BGK 12-18%).
  Branches that the lattice resolves as coarsely may show the same; this was
  not tested.
* A faster sound speed at 1 mm moves the result away from the reference
  (errors 0.54, 1.04 and 1.68 mmHg at 20, 40 and 80 m/s) and costs more
  lattice steps. Part of the growth comes from the outlet sponges, whose
  viscosity rises with the sound speed: in a separate test (not part of
  ``run.py``, and with BGK beside the wall) holding it at its 20 m/s value
  cut the errors from 1.27 to 1.16 mmHg at 40 m/s and from 1.94 to 1.45 mmHg
  at 80 m/s. The rest is unexplained.
* Outlet flow shares agree with the 1 mm NS run within 0.2 percentage
  points in every run, and diastolic pressure within 0.09 mmHg.

Limitations
-----------

* Rigid wall only; the FSI couplings of Tutorials 21 and 23 are not studied.
* One geometry, one inflow and one set of target pressures.
* The outlets are not identical between runs. Each run fits their total
  resistance and compliance to the target pressures on its own domain, and LB
  leaves out the compliance that its lattice supplies: the resistances span
  3.71-3.75e8 Pa s/m^3 and the compliances 7.2-8.6e-9 m^3/Pa. The errors, the
  extrapolated LB difference and the effect of the sound speed therefore
  compare whole workflows, not the flow solvers alone.
* The NS time step is refined with the mesh, so space and time errors are
  not separated. The LB sound speeds are nominal: the solver rounds its
  lattice steps up, to 20.2-20.8 m/s in the 20 m/s ladder. Every run's mean pressure still drifts about 0.5 mmHg per
  beat after three beats, about the same in all runs, so it largely cancels
  in the comparison but is not a periodic state.
* The reference is an extrapolation from four meshes; the coarsest mesh's
  influence on it is the stated uncertainty, not a bound.
