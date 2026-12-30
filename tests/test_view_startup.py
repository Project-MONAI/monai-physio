"""Tests of what the viewer loads and compiles when it starts."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from monai_physio.process_tests import ProcessTests
from monai_physio.usd_schema import write_attributes
from monai_physio.view.read_ahead import _files, read_ahead


def _view(*options: str, cache: Path) -> str:
    """Output of the viewer's command, followed by the large modules it loaded."""
    code = (
        f"import sys; sys.path[:] = {sys.path!r}; sys.argv[1:] = {list(options)!r}\n"
        "from monai_physio.cli.view import main\n"
        "status = main()\n"
        "print('loaded', [m for m in ('itk', 'scipy', 'torch') if m in sys.modules])\n"
        "sys.exit(status)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, WARP_CACHE_PATH=str(cache)),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_only_the_main_thread_loads_usd_modules(tmp_path: Path) -> None:
    # Two threads that load modules of pxr at once can make both fail.
    pytest.importorskip("newton")
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().Save()
    code = (
        f"import sys; sys.path[:] = {sys.path!r}; sys.argv[1:] = [{str(path)!r}]\n"
        "import threading\n"
        "from importlib.machinery import ExtensionFileLoader as Loader\n"
        "import monai_physio.cli.view as view\n"
        "create, threads = Loader.create_module, {}\n"
        "def record(self, spec):\n"
        "    if spec.name.startswith('pxr.'):\n"
        "        threads[spec.name] = threading.current_thread()\n"
        "    return create(self, spec)\n"
        "Loader.create_module = record\n"
        "def wait(args):\n"
        "    import newton.viewer\n"
        "    return 0\n"
        "view._view = wait\n"
        "view.main()\n"
        "assert 'pxr.Usd._usd' in threads, threads\n"
        "print([n for n, t in threads.items() if t is not threading.main_thread()])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr


@pytest.mark.requires_gpu
def test_a_prepared_viewer_opens_a_file_without_compiling(tmp_path: Path) -> None:
    """Its pictures of a synthetic triangle are those of the baselines."""
    pytest.importorskip("newton")
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/wall")
    mesh.CreateDoubleSidedAttr(True)
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    for frame in range(2):
        mesh.GetPointsAttr().Set([(0, 0, 0), (1 + frame, 0, 0), (0, 0, 1)], frame)
    stage.GetRootLayer().Save()

    cache = tmp_path / "kernels"
    assert "(compiled)" in _view("--prepare", cache=cache)
    checks = ProcessTests(class_name="view_startup", results_dir=tmp_path)
    for picture, options in (
        ("flat.png", []),
        (
            "cut_displacement.png",
            ["--time", "1", "--cut", "x", "--color-by", "displacement"],
        ),
    ):
        target = str(tmp_path / picture)
        output = _view(str(path), *options, "--screenshot", target, cache=cache)
        assert "(cached)" in output and "(compiled)" not in output
        # A file without images needs none of these.
        assert output.splitlines()[-1] == "loaded []"
        # Another graphics driver may draw the edges a little differently.
        assert checks.compare_result_to_baseline_image(
            picture,
            per_pixel_absolute_error_tol=10.0,
            max_number_of_pixels_above_tol=500,
            total_absolute_error_tol=float("inf"),
        ), picture

    grid = stage.DefinePrim("/World/motion", "Xform")
    write_attributes(grid, "PhysioGridAPI", {"dimensions": Gf.Vec3i(2)})
    UsdGeom.PrimvarsAPI(grid).CreatePrimvar(
        "physio:displacement_m",
        Sdf.ValueTypeNames.Vector3fArray,
        UsdGeom.Tokens.vertex,
    ).Set([(0.1, 0.0, 0.0)] * 8)
    stage.GetRootLayer().Save()
    for mode in ("arrows", "streamlines"):
        target = str(tmp_path / f"{mode}.png")
        output = _view(str(path), "--flow", mode, "--screenshot", target, cache=cache)
        assert "(cached)" in output and "(compiled)" not in output
        assert output.splitlines()[-1] == "loaded []"


@pytest.mark.requires_gpu
@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_is_prepared_with_the_shader_of_tissue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("newton")
    from monai_physio.view.prepare_renderer import prepare_renderer
    from monai_physio.view.viewer_newton import _NewtonTarget

    drawn = []
    scatter = _NewtonTarget._rtx_scatter

    def record(self: _NewtonTarget, name: str, *look: Any) -> None:
        drawn.append(name)
        scatter(self, name, *look)

    monkeypatch.setattr(_NewtonTarget, "_rtx_scatter", record)
    prepare_renderer("rtx")
    # RTX draws a new material a frame late.
    assert len([name for name in drawn if name.endswith("World/surface")]) > 1


def test_the_files_of_a_package_are_read_without_its_tests(tmp_path: Path) -> None:
    for name in ("a.py", "part/b.dll", "part/tests/c.py", "examples/d.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    files = {Path(file).name for file in _files([str(tmp_path)])}
    assert files == {"a.py", "b.dll"}


def test_reading_ahead_leaves_out_what_is_not_installed() -> None:
    with read_ahead(["no_such_package", "json"]) as reader:
        assert reader is not None
        assert reader.wait(timeout=60) == 0
        assert isinstance(reader.args, list)
        assert [Path(str(folder)).name for folder in reader.args[2:]] == ["json"]


def _prepare(setup: str, *options: str) -> subprocess.CompletedProcess[str]:
    """Run ``--prepare`` with other work in place of drawing, ``work(renderer)``.

    ``setup`` is Python that defines the work. The output is whether the process
    that reads ahead had ended when the command was done.
    """
    code = (
        f"import sys; sys.path[:] = {sys.path!r}; "
        f"sys.argv[1:] = {['--prepare', *options]!r}\n"
        "import subprocess, time, types\n"
        "import monai_physio.cli.view as view\n"
        "import monai_physio.view.read_ahead as ahead\n"
        "class Popen(subprocess.Popen):\n"
        "    def __init__(self, *args, **options):\n"
        "        super().__init__(*args, **options); readers.append(self)\n"
        "readers = []\n"
        "ahead.subprocess = types.SimpleNamespace(**{**vars(subprocess), 'Popen': Popen})\n"
        f"{setup}\n"
        "sys.modules['monai_physio.view.prepare_renderer'] = types.SimpleNamespace(\n"
        "    prepare_renderer=work)\n"
        "status = view.main()\n"
        "print([reader.returncode is not None for reader in readers])\n"
        "sys.exit(status)"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("executable", ["", "no_such_python"])
def test_the_viewer_is_prepared_without_reading_ahead(executable: str) -> None:
    done = _prepare(f"sys.executable = {executable!r}\ndef work(renderer): pass")
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr


def test_reading_ahead_ends_with_a_failed_command() -> None:
    done = _prepare("def work(renderer): raise ValueError('no display')")
    assert (done.returncode, done.stdout.strip()) == (1, "[True]")
    assert done.stderr.strip() == "Error: no display"


@pytest.mark.parametrize(
    ("hang", "output"),
    [
        # Nothing slow comes before the work, so the limit ends the work.
        (
            (
                "from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade\n"
                "from pxr import UsdUtils, Vt\n"
                "view._import_newton = lambda: None\n"
                "def work(renderer):\n"
                "    print('working', flush=True)\n"
                "    time.sleep(600)"
            ),
            "working",
        ),
        # An import of the USD modules, which comes before the work.
        (
            (
                "def work(renderer): print('working', flush=True)\n"
                "class Finder:\n"
                "    def find_spec(name, path, target=None):\n"
                "        if name.startswith('pxr.'): time.sleep(600)\n"
                "sys.meta_path.insert(0, Finder)"
            ),
            "",
        ),
    ],
    ids=["drawing", "importing"],
)
def test_preparing_ends_although_a_call_hangs(hang: str, output: str) -> None:
    done = _prepare(f"view.PREPARE_LIMIT_S = 2\n{hang}")
    assert (done.returncode, done.stdout.strip()) == (1, output)
    assert done.stderr.strip() == "Error: not done after 2 s"


def test_the_rtx_renderer_is_prepared_on_request_with_a_longer_limit() -> None:
    work = "view.PREPARE_LIMIT_S = 0.01\ndef work(renderer): time.sleep(0.2); print(renderer)"
    done = _prepare(work, "--rtx")
    assert (done.returncode, done.stdout.split()) == (0, ["rtx", "[True]"]), done.stderr


def test_the_viewer_imports_no_image_or_learning_library() -> None:
    pytest.importorskip("newton")
    code = (
        f"import sys; sys.path[:] = {sys.path!r}\n"
        "import monai_physio.view.process_usd_source, monai_physio.view.viewer_newton\n"
        "print([m for m in ('itk', 'scipy', 'torch') if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
