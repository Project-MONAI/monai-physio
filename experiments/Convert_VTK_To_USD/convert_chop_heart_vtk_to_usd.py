# %%
from pathlib import Path

import pyvista as pv

from monai_physio.workflow_convert_vtk_to_usd import WorkflowConvertVTKToUSD

_HERE = Path(__file__).parent

# %%
vtknames = ["a", "la", "lca", "lv", "myo", "pa", "ra", "rv"]
usdnames = [
    "Aorta",
    "LeftAtrium",
    "LeftCoronaryArtery",
    "LeftVentricle",
    "Myocardium",
    "PulmonaryArtery",
    "RightAtrium",
    "RightVentricle",
]

input_dir = _HERE / "../../data/CHOP-Valve4D/CT/Simpleware/parts"
output_dir = _HERE / "results" / "heart"

output_dir.mkdir(parents=True, exist_ok=True)

all_meshes = []
for vtkname, usdname in zip(vtknames, usdnames):
    mesh = pv.read(str(input_dir / f"{vtkname}.vtk"))
    all_meshes.append(mesh)

    workflow = WorkflowConvertVTKToUSD()
    workflow.set_separate_by_connectivity(False)
    workflow.set_separate_by_cell_type(False)
    workflow.set_appearance("anatomy")
    workflow.set_anatomy_type("heart")
    workflow.process(
        input_meshes=[mesh],
        usd_project_name=f"RVOT28-Dias-{usdname}",
        output_directory=output_dir,
    )

workflow = WorkflowConvertVTKToUSD()
workflow.set_separate_by_connectivity(False)
workflow.set_separate_by_cell_type(False)
workflow.set_static_merge(True)
workflow.set_appearance("anatomy")
workflow.set_anatomy_type("heart")
workflow.process(
    input_meshes=all_meshes,
    usd_project_name="RVOT28-Dias-WholeHeart",
    output_directory=output_dir,
)
