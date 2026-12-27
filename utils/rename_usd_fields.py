"""Rename the fields of USD files to ``physio:<name>``.

``ConvertVTKToUSD`` and ``WorkflowConvertVTKToUSD`` once named the primvars of a
VTK array ``vtk_point_<name>`` (per point) or ``vtk_cell_<name>`` (per face). They
now write ``physio:<name>``, the only name that ``monai-physio-view`` and the
other readers know. This script writes a copy of a file with the current names. A
per-face field that shares its name with a per-point one gets the suffix ``_face``,
as the converters give it. The file that is read is not changed.

Usage::

    python utils/rename_usd_fields.py FILE.usd OUTPUT.usd
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pxr import Sdf

from monai_physio.usd_schema import FIELD_PREFIX

POINT = "primvars:vtk_point_"
CELL = "primvars:vtk_cell_"


def rename_fields(usd_file: Path, output_file: Path) -> int:
    """Write a copy of a USD file with the current field names.

    Returns:
        The number of renamed properties.

    Raises:
        FileExistsError: If the output exists.
    """
    if output_file.exists():
        raise FileExistsError(f"Will not overwrite {output_file}")
    shutil.copyfile(usd_file, output_file)
    layer = Sdf.Layer.FindOrOpen(str(output_file))
    prims: list[Sdf.PrimSpec] = []

    def collect(path: Sdf.Path) -> None:
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.PrimSpec):
            prims.append(spec)

    layer.Traverse(Sdf.Path.absoluteRootPath, collect)
    count = 0
    for prim in prims:
        properties = {spec.name: spec for spec in prim.properties}
        taken = {n.removeprefix(POINT).removeprefix(CELL) for n in properties}
        for name, spec in properties.items():
            if name.startswith(POINT):
                field = name.removeprefix(POINT)
            elif name.startswith(CELL):
                field = name.removeprefix(CELL)
                if f"{POINT}{field}" in properties:
                    while field in taken:
                        field += "_face"
                    taken.add(field)
            else:
                continue
            spec.name = f"primvars:{FIELD_PREFIX}{field}"
            count += 1
    layer.Save()
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("usd", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Renamed {rename_fields(args.usd, args.output)} fields in {args.output}")
