"""Tests for utils/migrate_flow_ns.py, the blood-flow API conversion script."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "utils" / "migrate_flow_ns.py"


@pytest.fixture(scope="module")
def migrate() -> ModuleType:
    """The conversion script, loaded as a module."""
    spec = importlib.util.spec_from_file_location("migrate_flow_ns", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(migrate: ModuleType, source: str, expected: str) -> None:
    """Convert *source*, compare, and check the result parses and is stable."""
    converted = migrate.convert(source)
    assert converted == expected
    ast.parse(converted)
    assert migrate.convert(converted) == converted


def test_reads_are_rewritten_but_keywords_and_targets_are_not(
    migrate: ModuleType,
) -> None:
    """A keyword argument or assignment target named inlet_flow stays."""
    check(
        migrate,
        "from monai_physio.warp_navier_stokes import WarpNavierStokes, inlet_flow\n"
        "q = inlet_flow(t, f, 0.03, 0.03)[0]\n"
        "solver = WarpNavierStokes(p)\n"
        "solver.step(inlet_flow=q)\n",
        "from monai_physio import WarpFlowNS, ProcessFlowBoundaries\n"
        "q = ProcessFlowBoundaries.inlet_flow(t, f, 0.03, 0.03)[0]\n"
        "solver = WarpFlowNS(p)\n"
        "solver.step(inlet_flow=q)\n",
    )
    _, warnings = migrate.convert_with_warnings(
        "from monai_physio.warp_navier_stokes import inlet_flow\ninlet_flow = 3\n"
    )
    assert any("inlet_flow is also bound" in warning for warning in warnings)


def test_dotted_paths_map_by_symbol(migrate: ModuleType) -> None:
    """Each dotted name goes to its own new home, not its module's."""
    check(
        migrate,
        "import monai_physio.warp_fluid_structure\n"
        "x = monai_physio.warp_fluid_structure.WarpFluidStructure\n"
        "w = monai_physio.warp_fluid_structure.wall_stress\n",
        "from monai_physio import WarpFluidStructureNS\n"
        "import monai_physio.warp_hyperelastic_wall\n"
        "x = monai_physio.WarpFluidStructureNS\n"
        "w = monai_physio.warp_hyperelastic_wall.wall_stress\n",
    )
    text = (
        "See monai_physio.warp_navier_stokes.inlet_flow and "
        "monai_physio.visualize_flow_fields.MMHG in monai_physio.warp_fluid_structure."
    )
    assert migrate.convert(text, python=False) == (
        "See monai_physio.ProcessFlowBoundaries.inlet_flow and "
        "monai_physio.ProcessFlowBoundaries.MMHG_PA in "
        "monai_physio.warp_fluid_structure_ns."
    )


def test_aliases_are_kept(migrate: ModuleType) -> None:
    """An imported class keeps its alias; an aliased function is resolved."""
    check(
        migrate,
        "from monai_physio.warp_navier_stokes import (\n"
        "    WarpNavierStokes as Solver,\n"
        "    Windkessel as WK,\n"
        "    inlet_flow as smooth,\n"
        ")\n"
        "s = Solver(p, outlets={2: WK(1, 2, 3, 4)})\n"
        "q = smooth(t, f, 1, 1)\n",
        "from monai_physio import WarpFlowNS as Solver, Windkessel as WK, "
        "ProcessFlowBoundaries\n"
        "s = Solver(p, outlets={2: WK(1, 2, 3, 4)})\n"
        "q = ProcessFlowBoundaries.inlet_flow(t, f, 1, 1)\n",
    )


def test_module_imports_are_rewritten(migrate: ModuleType) -> None:
    """Names read through a module alias go to their new homes."""
    check(
        migrate,
        "import monai_physio.warp_navier_stokes as wns\n"
        "q = wns.inlet_flow(t, f, 1, 1)\n"
        "form = wns.velocity_form\n"
        "from monai_physio import visualize_flow_fields as vff\n"
        "pa = 10 * vff.MMHG\n",
        "from monai_physio import ProcessFlowBoundaries\n"
        "import monai_physio.warp_flow_ns as wns\n"
        "q = ProcessFlowBoundaries.inlet_flow(t, f, 1, 1)\n"
        "form = wns.velocity_form\n"
        "from monai_physio import ProcessFlowBoundaries\n"
        "pa = 10 * ProcessFlowBoundaries.MMHG_PA\n",
    )


def test_create_app_only_where_imported(migrate: ModuleType) -> None:
    """The viewer's create_app replaces the imported function, nothing else."""
    own = "def create_app(viewer, title):\n    pass\napp = create_app(viewer, 'T')\n"
    check(migrate, own, own)
    check(
        migrate,
        "from monai_physio.visualize_flow_fields import VisualizeFlowFields, "
        "create_app\n"
        "viewer = VisualizeFlowFields(results)\n"
        "create_app(viewer, 'Flow', notes).start(port=8702)\n",
        "from monai_physio import VisualizeFlowFieldsNS\n"
        "viewer = VisualizeFlowFieldsNS(results)\n"
        "viewer.create_app('Flow', notes).start(port=8702)\n",
    )


def test_constants_and_package_imports(migrate: ModuleType) -> None:
    """Module constants become class constants; package imports are renamed."""
    check(
        migrate,
        "from monai_physio.warp_navier_stokes import LENGTH\n"
        "from monai_physio import WarpNavierStokes, ProcessTests\n"
        "print(LENGTH, WarpNavierStokes)\n",
        "from monai_physio import WarpFlowNS\n"
        "from monai_physio import WarpFlowNS, ProcessTests\n"
        "print(WarpFlowNS.LENGTH, WarpFlowNS)\n",
    )


def test_imports_after_semicolons_and_colons(migrate: ModuleType) -> None:
    """An import that shares its line is replaced on that line."""
    check(
        migrate,
        "import os; from monai_physio.warp_navier_stokes import LENGTH, "
        "velocity_form\n"
        "if os: from monai_physio.warp_navier_stokes import velocity_form\n"
        "print(LENGTH, velocity_form)\n",
        "import os; from monai_physio import WarpFlowNS; "
        "from monai_physio.warp_flow_ns import velocity_form\n"
        "if os: from monai_physio.warp_flow_ns import velocity_form\n"
        "print(WarpFlowNS.LENGTH, velocity_form)\n",
    )


_INLET = "from monai_physio.warp_navier_stokes import inlet_flow"
_WNS = "import monai_physio.warp_navier_stokes"
_APP = "from monai_physio.visualize_flow_fields import create_app"


@pytest.mark.parametrize(
    ("header", "body", "warning"),
    [
        (
            _INLET,
            "def f(inlet_flow):\n    return inlet_flow",
            "inlet_flow is also bound",
        ),
        (_INLET, "g = lambda inlet_flow: inlet_flow", "inlet_flow is also bound"),
        (
            f"{_WNS} as wns",
            "monkeypatch.setattr(wns, 'CELL_CHUNK', 4)",
            "module wns is used",
        ),
        (f"{_WNS} as wns", "wns.CELL_CHUNK = 4", "wns.CELL_CHUNK is assigned"),
        (
            _WNS,
            "print(monai_physio.warp_navier_stokes)",
            "module monai_physio.warp_navier_stokes is used",
        ),
        (
            _APP,
            "app = create_app(viewer=v, title='T')",
            "create_app is called without a positional viewer",
        ),
        (
            _APP,
            "make = create_app",
            "create_app is used other than as create_app(viewer, ...)",
        ),
    ],
)
def test_unconverted_code_is_reported(
    migrate: ModuleType, header: str, body: str, warning: str
) -> None:
    """Code the script cannot convert produces a warning."""
    _, warnings = migrate.convert_with_warnings(f"{header}\n{body}\n")
    assert any(warning in text for text in warnings), warnings


def test_create_app_path_in_text(migrate: ModuleType) -> None:
    """The create_app path in prose names the viewer method."""
    assert migrate.convert(
        "See monai_physio.visualize_flow_fields.create_app.", python=False
    ) == ("See monai_physio.VisualizeFlowFieldsBase.create_app.")


def test_unchanged_code_is_left_alone(migrate: ModuleType) -> None:
    """Code without the old API, and its CRLF line endings, is unchanged."""
    source = "from monai_physio import WarpFlowNS\r\nx = inlet_flow(1)\r\n"
    assert migrate.convert(source) == source
