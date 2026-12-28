"""Aortic blood-flow simulation from an aorta labelmap.

This optional subpackage needs the ``[aorta]`` extra
(``pip install "monai-physio[aorta]"``), which installs scikit-image for the
centerline and netgen (the ``[netgen]`` extra) for the lumen and wall meshes.
``import monai_physio`` does not import it; import its classes from
``monai_physio.aorta``.

Every class here starts with ``Aorta`` and lives in the module named after the
rest of the class name, so :class:`AortaProcessGeometry` is in
``monai_physio.aorta.process_geometry`` and
:class:`AortaWorkflowSimulateFlow1DNS` in
``monai_physio.aorta.workflow_simulate_flow_1d_ns``.

Classes and modules tied to a flow solver carry its tag as a suffix:
NS (``...NS``, ``*_ns.py``) for Navier-Stokes models, and LB (``...LB``,
``*_lb.py``) for lattice-Boltzmann models; the parts they share carry
``Base`` (``*_base.py``), and solver-independent classes carry no tag.

- :class:`AortaFlowParameters` - per-patient inputs and blood, outlet and
  wall parameters.
- :class:`AortaProcessFlow` - inflow from a left-ventricle volume series,
  beat timing, outlet Windkessels and their calibration.
- :class:`AortaProcessGeometry` - centerline, sections, ports and meshes.
- :class:`AortaWorkflowSimulateFlowBase` - what the flow workflows share.
- :class:`AortaWorkflowSimulateFlow1DNS` - rigid-wall 1D flow (Tutorial 19).
- :class:`AortaWorkflowSimulateFlow3DBase` - what the 3D flow workflows
  share, whatever their solver.
- :class:`AortaWorkflowSimulateFlow3DNS` - rigid-wall 3D flow (Tutorial 20).
- :class:`AortaWorkflowSimulateFlow3DLB` - rigid-wall 3D lattice-Boltzmann
  flow (Tutorial 22).
- :class:`AortaWorkflowSimulateFlowFSIBase` - the wall the 3D flow
  workflows with a moving wall share.
- :class:`AortaWorkflowSimulateFlowFSINS` - 3D flow with a moving wall
  (Tutorial 21).
- :class:`AortaWorkflowSimulateFlowFSILB` - 3D lattice-Boltzmann flow with a
  moving wall (Tutorial 23).
- :class:`AortaProcessFlowUSD` - the set-up of a simulation in its USD file:
  write it, share it between runs, and run the simulation again from it.
- :class:`AortaVisualizeFlow` - pressure and flow plots, series and summary
  files of any workflow result.
- :class:`AortaVisualizeFlowNS` - the files of the NS workflow results.
- :class:`AortaVisualizeFlowLB` - the files of the LB workflow results.

The workflows write no files; the visualize classes do.
"""

from importlib.util import find_spec

if find_spec("skimage") is None:
    raise ImportError(
        "monai_physio.aorta needs scikit-image; install the aorta extra: "
        'pip install "monai-physio[aorta]"'
    )

from .flow_parameters import AortaFlowParameters
from .process_flow import AortaProcessFlow
from .process_flow_usd import AortaProcessFlowUSD
from .process_geometry import AortaProcessGeometry
from .visualize_flow import AortaVisualizeFlow
from .visualize_flow_lb import AortaVisualizeFlowLB
from .visualize_flow_ns import AortaVisualizeFlowNS
from .workflow_simulate_flow_1d_ns import AortaWorkflowSimulateFlow1DNS
from .workflow_simulate_flow_3d_base import AortaWorkflowSimulateFlow3DBase
from .workflow_simulate_flow_3d_lb import AortaWorkflowSimulateFlow3DLB
from .workflow_simulate_flow_3d_ns import AortaWorkflowSimulateFlow3DNS
from .workflow_simulate_flow_base import AortaWorkflowSimulateFlowBase
from .workflow_simulate_flow_fsi_base import AortaWorkflowSimulateFlowFSIBase
from .workflow_simulate_flow_fsi_lb import AortaWorkflowSimulateFlowFSILB
from .workflow_simulate_flow_fsi_ns import AortaWorkflowSimulateFlowFSINS

__all__ = [
    "AortaFlowParameters",
    "AortaProcessFlow",
    "AortaProcessFlowUSD",
    "AortaProcessGeometry",
    "AortaVisualizeFlow",
    "AortaVisualizeFlowLB",
    "AortaVisualizeFlowNS",
    "AortaWorkflowSimulateFlow1DNS",
    "AortaWorkflowSimulateFlow3DBase",
    "AortaWorkflowSimulateFlow3DLB",
    "AortaWorkflowSimulateFlow3DNS",
    "AortaWorkflowSimulateFlowBase",
    "AortaWorkflowSimulateFlowFSIBase",
    "AortaWorkflowSimulateFlowFSILB",
    "AortaWorkflowSimulateFlowFSINS",
]
