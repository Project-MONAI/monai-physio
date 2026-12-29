"""Tests of what the viewer loads and compiles when it starts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pxr import Usd, UsdGeom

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
    pytest.importorskip("newton")
    path, picture = tmp_path / "scene.usda", tmp_path / "scene.png"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/World/wall")
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    for frame in range(2):
        mesh.GetPointsAttr().Set([(0, 0, 0), (1 + frame, 0, 0), (0, 0, 1)], frame)
    stage.GetRootLayer().Save()

    cache = tmp_path / "kernels"
    assert "(compiled)" in _view("--prepare", cache=cache)
    for options in ([], ["--cut", "x", "--color-by", "displacement"]):
        output = _view(str(path), *options, "--screenshot", str(picture), cache=cache)
        assert "(cached)" in output and "(compiled)" not in output
        # A file without images needs none of these.
        assert output.splitlines()[-1] == "loaded []"
        assert picture.is_file()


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


def _prepare(setup: str) -> subprocess.CompletedProcess[str]:
    """Run ``--prepare`` with other work in place of drawing, ``work()``.

    ``setup`` is Python that defines the work. The output is whether the process
    that reads ahead had ended when the command was done.
    """
    code = (
        f"import sys; sys.path[:] = {sys.path!r}; sys.argv[1:] = ['--prepare']\n"
        "import subprocess, time, types\n"
        "import monai_physio.cli.view as view\n"
        "import monai_physio.view.read_ahead as ahead\n"
        "class Popen(subprocess.Popen):\n"
        "    def __init__(self, *args, **options):\n"
        "        super().__init__(*args, **options); readers.append(self)\n"
        "readers = []\n"
        "ahead.subprocess = types.SimpleNamespace(**{**vars(subprocess), 'Popen': Popen})\n"
        f"{setup}\n"
        "sys.modules['monai_physio.view.prepare'] = types.SimpleNamespace(\n"
        "    prepare=work)\n"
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
    done = _prepare(f"sys.executable = {executable!r}\ndef work(): pass")
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr


def test_reading_ahead_ends_with_a_failed_command() -> None:
    done = _prepare("def work(): raise ValueError('no display')")
    assert (done.returncode, done.stdout.strip()) == (1, "[True]")
    assert done.stderr.strip() == "Error: no display"


@pytest.mark.parametrize(
    "hang",
    [
        "def work(): time.sleep(600)",
        # An import of the USD modules, which comes before the work.
        (
            "def work(): pass\n"
            "class Finder:\n"
            "    def find_spec(name, path, target=None):\n"
            "        if name.startswith('pxr.'): time.sleep(600)\n"
            "sys.meta_path.insert(0, Finder)"
        ),
    ],
    ids=["drawing", "importing"],
)
def test_preparing_ends_although_a_call_hangs(hang: str) -> None:
    done = _prepare(f"view.PREPARE_LIMIT_S = 0.5\n{hang}")
    assert done.returncode == 1
    assert done.stderr.strip() == "Error: not done after 0.5 s"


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
