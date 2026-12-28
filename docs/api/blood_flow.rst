====================================
Blood Flow (Warp)
====================================

.. currentmodule:: monai_physio

GPU blood-flow building blocks written with NVIDIA Warp FEM. They are
demonstrated by the ``experiments/BloodFlow-*`` folders: 1D and 3D flow in a
rigid aorta and two-way fluid-structure interaction with a compliant wall.
The solvers are demonstrations, not validated physiology.

Classes and modules tied to a flow solver carry its tag as a suffix: NS for
Navier-Stokes (``WarpFlowNS`` in ``warp_flow_ns.py``) and LB for
lattice-Boltzmann; the parts the solvers share carry ``Base``. The
boundary conditions and units belong to no solver.

* :class:`ProcessFlowBoundaries` - smooth periodic inlet flow from
  per-interval fluxes, such as left-ventricle volume loss
  (:meth:`~ProcessFlowBoundaries.inlet_flow`), and the Pa per mmHg
  conversion ``ProcessFlowBoundaries.MMHG_PA``.
* :class:`Windkessel` - three-element (RCR) outlet model.
* :class:`WarpFlowBase` - the interface of the Warp flow solvers.
* :class:`WarpFlowNS` - P2/P1 incompressible Navier-Stokes on tetrahedra,
  with a cuDSS-preconditioned GMRES solve in float32 or float64.
* :class:`WarpFlowLB` - D3Q19 weakly compressible lattice-Boltzmann flow on
  the voxels of a closed lumen surface, with interpolated wall bounce-back,
  an exact-flux inlet and Windkessel outlets advanced every lattice step;
  with a margin its wall can move, refilling the lattice nodes it uncovers.
* :class:`WarpCuDssFactor` - sparse direct factorization on the GPU with
  NVIDIA cuDSS.
* :class:`WarpHyperelasticWall` - prestressed Neo-Hookean vessel wall.
* :class:`WarpFluidStructureNS` - Dirichlet-Neumann coupling of
  :class:`WarpFlowNS` and the wall with IQN-ILS acceleration.
* :class:`WarpFluidStructureLB` - the same coupling of :class:`WarpFlowLB`
  and the wall, loaded by the blood pressure on the moved lumen surface.
* :class:`~monai_physio.view.RecordUSD` - screenshots and movies of the USD file of
  a flow simulation, in :doc:`view`.

The aorta classes of the optional ``monai_physio.aorta`` subpackage apply
these models to an aorta labelmap. They need the ``[aorta]`` extra
(``pip install "monai-physio[aorta]"``, which includes ``[netgen]``) and are
imported from the subpackage, not from ``monai_physio``::

    from monai_physio.aorta import AortaFlowParameters, AortaWorkflowSimulateFlow1DNS

* :class:`~monai_physio.aorta.AortaProcessGeometry` - centerline, section
  areas, ports and netgen meshes of an aorta labelmap.
* :class:`~monai_physio.aorta.AortaFlowParameters` - the per-patient inputs
  (systolic and diastolic blood pressure, heart rate), blood, Windkessel and
  wall parameters. The blood pressures are user-specified patient values
  that the outlets are calibrated to, not simulation outputs.
* :class:`~monai_physio.aorta.AortaProcessFlow` - the flow inputs: its static
  methods :meth:`~monai_physio.aorta.AortaProcessFlow.lv_volumes_ml`,
  :meth:`~monai_physio.aorta.AortaProcessFlow.lv_ejection_inflow` and
  :meth:`~monai_physio.aorta.AortaProcessFlow.lv_inflow` turn a labelmap
  series into LV volumes and inflow,
  :meth:`~monai_physio.aorta.AortaProcessFlow.beat_start_s` gives the time
  at which the flow workflows start, and its instance methods
  :meth:`~monai_physio.aorta.AortaProcessFlow.windkessels` and
  :meth:`~monai_physio.aorta.AortaProcessFlow.calibrated` build the outlet
  Windkessels and calibrate them to the input pressures.
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowBase` - what the
  workflows share: the geometry from a labelmap or a prepared geometry, the
  outlet calibration and the last-beat root-pressure summary.
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow1DNS` - rigid-wall
  1D pressure and flow along the centerline (Tutorial 19).
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DBase` - the
  solver-independent 3D time stepping and summary.
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DNS` - rigid-wall 3D
  flow with :class:`WarpFlowNS` in a netgen lumen mesh (Tutorial 20).
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlow3DLB` - rigid-wall 3D
  flow with :class:`WarpFlowLB` on a lattice of the lumen surface, with the
  outlets calibrated behind the lattice blood's compliance (Tutorial 22).
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSINS` - 3D flow
  coupled to a moving Neo-Hookean wall with :class:`WarpFluidStructureNS` in
  conforming netgen lumen and wall meshes, with the outlets calibrated to
  the input pressures behind the wall's own compliance (Tutorial 21).
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSILB` - the wall
  of Tutorial 21 coupled to the lattice of Tutorial 22 with
  :class:`WarpFluidStructureLB`, the lattice extended outside the lumen
  surface for the wall to move into (Tutorial 23).
* :class:`~monai_physio.aorta.AortaWorkflowSimulateFlowFSIBase` - the wall,
  its compliance and the wall summary the two moving-wall workflows share.
* :class:`~monai_physio.aorta.AortaProcessFlowUSD` - what a simulation started
  from, in its USD file: the aorta with its regions and materials, the inflow, the
  outlets and the settings. It reads them back to run the simulation again
  (:meth:`~monai_physio.aorta.AortaProcessFlowUSD.load_run`) and writes a case file
  that several runs share (:meth:`~monai_physio.aorta.AortaProcessFlowUSD.save_case`).
* :class:`~monai_physio.aorta.AortaVisualizeFlow` - the files of a workflow
  result: the pressure and flow plot, the series, run record and summary
  (:meth:`~monai_physio.aorta.AortaVisualizeFlow.save_series`), and one OpenUSD
  file with the fields of the last beat, the lumen surface and how they are first
  shown (:meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd`), which
  ``monai-physio-view`` opens (:doc:`../viewing_usd`). The workflows write no
  files.
* :class:`~monai_physio.aorta.AortaVisualizeFlowNS` - the same for the
  Navier-Stokes results, and
  :meth:`~monai_physio.aorta.AortaVisualizeFlowNS.save_flow_usd_1d`, which
  writes the 1D result as a colored centerline inside the lumen surface.
* :class:`~monai_physio.aorta.AortaVisualizeFlowLB` - the same for the
  lattice-Boltzmann results.

Each workflow's ``process`` returns a dict with ``"geometry"``,
``"flow_parameters"``, ``"series"`` (one value per time sample, including
``"times_s"``, ``"inlet_flow_m3_s"``, ``"root_pressure_pa"`` and the outlet
name -> array dicts ``"outlet_flow_m3_s"`` and ``"outlet_pressure_pa"``),
``"summary"``, ``"inflow"`` (the inflow it was given), ``"outlets"`` (outlet name ->
the model it starts from), ``"workflow"`` (the name of its class) and ``"settings"``. The 1D result adds ``"sections"``, the arrays along the
centerline; the 3D and FSI results add ``"mesh"`` (the
:meth:`~monai_physio.aorta.AortaProcessGeometry.rigid_mesh` or
:meth:`~monai_physio.aorta.AortaProcessGeometry.fsi_mesh` keys), ``"frames"`` (the last beat's
saved fields) and ``"run"`` (solver settings and timings). The 3D and FSI
workflows also accept a ``mesh`` with those keys in place of meshing the
geometry. The lattice-Boltzmann result holds ``"lattice"`` (the lumen surface
and the lattice's ``origin_m``, ``spacing_m`` and fluid ``nodes``) in place
of ``"mesh"``.

The pressure preconditioner loads the NVIDIA cuDSS library at run time.
Install the cuDSS wheel for the CUDA version of your PyTorch, as
:doc:`../installation` describes, or set ``CUDSS_LIBRARY`` to the library's
path when it is not found automatically.

Module Reference
================

.. autoclass:: ProcessFlowBoundaries
   :members:

.. autoclass:: Windkessel
   :members:
   :exclude-members: proximal_resistance, distal_resistance, compliance, pressure

.. autoclass:: WarpFlowBase
   :members:

.. autoclass:: WarpFlowNS
   :members:

.. autoclass:: WarpFlowLB
   :members:

.. autoclass:: WarpCuDssFactor
   :members:

.. autoclass:: WarpHyperelasticWall
   :members:

.. autoclass:: WarpFluidStructureNS
   :members:

.. autoclass:: WarpFluidStructureLB
   :members:

Aorta Subpackage
----------------

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).

.. automodule:: monai_physio.aorta
   :no-members:

.. currentmodule:: monai_physio.aorta

.. autoclass:: AortaProcessGeometry
   :members:

.. autoclass:: AortaFlowParameters
   :members:

.. autoclass:: AortaProcessFlow
   :members:

.. autoclass:: AortaWorkflowSimulateFlowBase
   :members:

.. autoclass:: AortaWorkflowSimulateFlow1DNS
   :members:

.. autoclass:: AortaWorkflowSimulateFlow3DBase
   :members:

.. autoclass:: AortaWorkflowSimulateFlow3DNS
   :members:

.. autoclass:: AortaWorkflowSimulateFlow3DLB
   :members:

.. autoclass:: AortaWorkflowSimulateFlowFSIBase
   :members:

.. autoclass:: AortaWorkflowSimulateFlowFSINS
   :members:

.. autoclass:: AortaWorkflowSimulateFlowFSILB
   :members:

.. autoclass:: AortaProcessFlowUSD
   :members:

.. autoclass:: AortaVisualizeFlow
   :members:

.. autoclass:: AortaVisualizeFlowNS
   :members:

.. autoclass:: AortaVisualizeFlowLB
   :members:
