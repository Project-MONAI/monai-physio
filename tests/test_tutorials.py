"""Tutorial tests that run each tutorial end-to-end and compare its output.

Each test class maps to one tutorial script.  Tests are gated behind
``--run-tutorials`` (handled by conftest.py) and require the relevant dataset
to be present; the ``*_test_data`` fixtures in conftest.py build the small
subsets a tutorial reads when run as a test.

Every tutorial runs with ``MONAI_PHYSIO_RUNNING_AS_TEST`` set, which sends its
reads and writes to the ``test`` subtree of each root in
``parameters_base.ParametersBase``: it reads the downsampled datasets under
``<input root>/test``, writes its results under ``<output root>/test`` and
trains its networks into ``<weights root>/test``.  Running this suite therefore
cannot read or overwrite the datasets, results or checkpoints of a full run.
Each root defaults to its current in-repo location and is overridable by
environment variable, so a runner can keep them off the checkout.

Output is compared two ways, because neither catches what the other does:

1. Screenshots.  Each tutorial saves PNGs to its output directory, which
   ``ProcessTests.compare_result_to_baseline_image`` compares against a stored
   baseline with tolerances loose enough to survive a driver change.
2. Metrics.  The JSON and CSV of numbers each tutorial already reports, which
   ``ProcessTests.compare_result_to_baseline_metrics`` compares within tolerance.
   Two renderings can agree pixel for pixel while the numbers behind them move,
   and only this catches that.  Wall-clock files (``*_runtimes.csv``) are left
   out, being a property of the host rather than of the result.

Run all tutorial tests (they are marked ``slow`` as well as ``tutorial``)::

    pytest tests/test_tutorials.py --run-all -v

Create baselines on first run, then review the generated PNGs before
committing them -- ``--create-baselines`` blesses whatever came out::

    pytest tests/test_tutorials.py --run-all --create-baselines -v
"""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv
import torch
from parameters_base import ParametersBase
from pxr import Usd, UsdGeom

from monai_physio import register_images_greedy
from monai_physio.process_tests import ProcessTests
from monai_physio.register_images_icon import RegisterImagesICON
from monai_physio.usd_schema import attribute_name

from .conftest import skip_or_fail_missing_data, tutorial_data_is_required
from .test_warp_flow_ns import require_cudss

# Tolerances for screenshot comparison. Loose to survive minor rendering
# differences across OS / GPU / driver versions.
_PX_TOL = 10.0  # per-pixel absolute error (0-255 range)
_MAX_PX = 2000  # maximum number of pixels allowed above _PX_TOL
# Renderings of meshes from a GPU segmentation: nnU-Net's GPU inference is not
# bit-reproducible, so boundary voxels flip between runs and about 1% of an
# 800x600 screenshot moves along mesh edges. 2% still catches a real change.
_MAX_PX_GPU_SEGMENTATION = 9600
# Plots of the moving-wall (FSI) simulations: their float32 GPU coupling is
# not bit-reproducible, so curves move by a pixel between runs. The numbers
# behind these plots are compared with _compare_metrics.
_MAX_PX_FSI_PLOT = 6000
_TOT_TOL = float("inf")  # use the pixel-count criterion only
# Tolerances for the numeric metrics each tutorial reports.  Loose enough to
# survive the nondeterminism of GPU reductions and a driver change, tight
# enough that a real change in accuracy shows up.  The absolute term is what
# covers the metrics that sit near zero, where a relative one never triggers.
_METRIC_REL_TOL = 0.05
_METRIC_ABS_TOL = 1.0e-3
# Provenance WorkflowEvaluateMovement writes beside the metrics: absolute paths
# and file dates that differ on every run and every machine.
_METRIC_IGNORE_KEYS = [
    "shape_parameters_file",
    "network_weights_file",
    "network_weights_created",
    "network_weights_modified",
    # Float32 GPU solver diagnostics of Tutorials 20 and 21 vary between runs;
    # their tests assert convergence (unconverged_coupling_steps == 0) and the
    # port flow balance (max_net_port_flow_relative) directly.
    "max_coupling_iterations",
    "capped_coupling_steps",
    "mean_coupling_iterations",
    "max_coupling_residual",
    "max_coupling_residual_m",
    "max_wall_residual",
    "max_net_port_flow_relative",
]
# Summary metrics of Tutorials 19-21 far below _METRIC_ABS_TOL, compared
# relatively (compliances in m^3/Pa, distensibility per mmHg).
_FLOW_SCALED_KEYS = ("outlet_total_compliance_m3_pa",)
_FSI_SCALED_KEYS = (
    *_FLOW_SCALED_KEYS,
    "total_compliance_m3_pa",
    "wall_compliance_m3_pa",
    "lumen_compliance_m3_pa",
    "distensibility_per_mmhg",
)
_REPO_ROOT = Path(__file__).parent.parent
# Where every tutorial writes under ``MONAI_PHYSIO_RUNNING_AS_TEST``, and where
# Tutorial 9 trains its networks to.  Kept apart from the ``output`` and
# ``network_weights`` directories a full run uses, so that running the suite
# cannot overwrite a full run's results or its trained checkpoints.
_TUTORIAL_PATHS = ParametersBase()
_TUTORIAL_OUTPUT = _TUTORIAL_PATHS.output_directory(test_mode=True)
_TUTORIAL_WEIGHTS = _TUTORIAL_PATHS.weights_directory(test_mode=True)


@pytest.fixture(autouse=True)
def _enable_tutorial_test_mode(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Run tutorials against repo data/test through ProcessTests mode switching.

    ICON is made reproducible too. Its per-pair finetuning and Tutorial 2's
    training both back-propagate through 3-D ``grid_sample``, which has no
    deterministic CUDA kernel, so their results change from run to run and no
    screenshot baseline could hold. Every ICON registration therefore runs the
    network forward only, and every tutorial after Tutorial 2 keeps the stock
    uniGradICON weights rather than the ones Tutorial 2 retrains each run.
    PyTorch's deterministic algorithms make that forward pass bit-identical;
    ops without a deterministic kernel only warn. Greedy runs single-threaded:
    its multithreaded metric sums change with thread timing, and its optimizer
    turns that into registrations millimeters apart.
    """
    monkeypatch.setenv("MONAI_PHYSIO_RUNNING_AS_TEST", "1")
    monkeypatch.setattr(
        register_images_greedy,
        "_GREEDY_COMMAND_PREFIX",
        register_images_greedy._GREEDY_COMMAND_PREFIX + " -threads 1",
    )
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)

    registration_method = RegisterImagesICON.registration_method

    def forward_only(self: RegisterImagesICON, *args: Any, **kwargs: Any) -> Any:
        self.number_of_iterations = None
        return registration_method(self, *args, **kwargs)

    monkeypatch.setattr(RegisterImagesICON, "registration_method", forward_only)

    test_class = request.node.cls
    if test_class is not None and not test_class.__name__.startswith("TestTutorial02"):

        def keep_stock_weights(self: RegisterImagesICON, weights_path: str) -> None:
            return None

        monkeypatch.setattr(RegisterImagesICON, "set_weights_path", keep_stock_weights)

    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _compare_screenshots(
    screenshots: list[Path],
    tt: ProcessTests,
    max_pixels: int = _MAX_PX,
) -> None:
    """Read each PNG as itk.Image and compare against baseline."""
    if not screenshots:
        pytest.fail("No screenshots produced by tutorial script")

    for png_path in screenshots:
        if not png_path.exists():
            pytest.fail(f"Screenshot not created: {png_path}")
        assert tt.compare_result_to_baseline_image(
            png_path.name,
            per_pixel_absolute_error_tol=_PX_TOL,
            max_number_of_pixels_above_tol=max_pixels,
            total_absolute_error_tol=_TOT_TOL,
        ), f"Screenshot baseline mismatch: {png_path.name}"


def _compare_metrics(
    tt: ProcessTests, filenames: list[str], scaled_keys: tuple[str, ...] = ()
) -> None:
    """Compare each reported metrics file against its baseline.

    Screenshots catch what a rendering shows; these catch the accuracy drift
    that a rendering can hide.  *scaled_keys* are skipped here, for
    :func:`_compare_scaled_metrics`.
    """
    for filename in filenames:
        assert tt.compare_result_to_baseline_metrics(
            filename,
            relative_tol=_METRIC_REL_TOL,
            absolute_tol=_METRIC_ABS_TOL,
            ignore_keys=[*_METRIC_IGNORE_KEYS, *scaled_keys],
        ), f"Metrics baseline mismatch: {filename}"


def _compare_scaled_metrics(
    result_file: Path, baseline_file: Path, scaled_keys: tuple[str, ...]
) -> None:
    """Compare JSON metrics far below the absolute tolerance relatively.

    Compliances near 1e-9 m^3/Pa would pass the absolute tolerance of
    :func:`_compare_metrics` whatever their value, so they are compared with
    the relative tolerance alone.
    """
    with open(result_file, encoding="utf-8") as file:
        result = json.load(file)
    with open(baseline_file, encoding="utf-8") as file:
        baseline = json.load(file)
    for key in scaled_keys:
        assert key in result, f"{result_file} lacks the metric {key}"
        assert key in baseline, f"{baseline_file} lacks the metric {key}"
        assert result[key] == pytest.approx(
            baseline[key], rel=_METRIC_REL_TOL, abs=0.0
        ), f"Metrics baseline mismatch: {result_file.name} {key}"


def _run_tutorial_script(script_name: str) -> dict[str, Any]:
    """Run a tutorial script with no command-line arguments."""
    # runpy does not put the script's own directory on sys.path the way the
    # interpreter does, and the tutorials import their sibling
    # ``parameters_*`` modules by plain name.
    tutorials_dir = str(_REPO_ROOT / "tutorials")
    sys.path.insert(0, tutorials_dir)
    try:
        namespace = runpy.run_path(
            str(_REPO_ROOT / "tutorials" / script_name),
            run_name="__main__",
        )
    finally:
        sys.path.remove(tutorials_dir)
    results = namespace.get("tutorial_results")
    assert isinstance(results, dict), f"{script_name} did not set tutorial_results"
    return results


def _require_files(directory: Path, pattern: str, reason: str) -> None:
    """Skip unless ``directory`` holds at least one entry matching ``pattern``.

    Under ``--require-tutorial-data`` this fails instead, so a runner that is
    supposed to hold every dataset cannot report a green run that tested
    nothing.
    """
    if not list(directory.glob(pattern)):
        skip_or_fail_missing_data(f"No {pattern} under {directory}. {reason}")


def _baseline_tools(
    class_name: str, out_dir: Path, baselines_root: Path
) -> ProcessTests:
    """ProcessTests reading the tutorial's own output directory."""
    return ProcessTests(
        class_name=class_name,
        results_dir=out_dir,
        baselines_dir=baselines_root / class_name,
    )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial01ConvertToUSDSlicerHeart4DCT:
    """End-to-end test for tutorial_01_convert_to_usd_slicer_heart_4d_ct.py."""

    _class_name = "tutorial_01_convert_to_usd_slicer_heart_4d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        out_dir = _TUTORIAL_OUTPUT / "tutorial_01_convert_to_usd_slicer_heart_4d_ct"
        results = _run_tutorial_script(
            "tutorial_01_convert_to_usd_slicer_heart_4d_ct.py"
        )
        assert results["usd_file"], "USD file path should not be empty"
        assert Path(results["usd_file"]).exists(), "USD file should exist"
        assert results["screenshots"], "Tutorial 1 should produce screenshots"
        stage = Usd.Stage.Open(results["ct_usd_file"])
        voxels = stage.GetPrimAtPath("/World/Images/heart_ct").GetAttribute(
            attribute_name("PhysioImageAPI", "voxels")
        )
        # One CT phase per time code of the model, one beat per second.
        assert voxels.GetTimeSamples() == [0.0, 1.0]
        assert stage.GetTimeCodesPerSecond() == 2.0

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(
            results["screenshots"], tt, max_pixels=_MAX_PX_GPU_SEGMENTATION
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial01ConvertToUSDTetmeshSlicerHeart4DCT:
    """End-to-end test for tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct.py."""

    _class_name = "tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct"
        )
        results = _run_tutorial_script(
            "tutorial_01_convert_to_usd_tetmesh_slicer_heart_4d_ct.py"
        )
        # Simpleware's mesh is written only where Simpleware is installed.
        assert {"vtk", "netgen"} <= set(results["tetmesh_files"])
        assert set(results["usd_files"]) == set(results["tetmesh_files"])
        for mesher, tetmesh_files in results["tetmesh_files"].items():
            assert tetmesh_files, f"Tutorial 1 tetmesh should write {mesher} meshes"
            for tetmesh_file in tetmesh_files:
                assert Path(tetmesh_file).exists(), f"Tetmesh missing: {tetmesh_file}"
            # The USD screenshot helper renders UsdGeom.Mesh only, so the
            # UsdGeomTetMesh is checked by its structure instead.
            stage = Usd.Stage.Open(results["usd_files"][mesher])
            tet_meshes = [
                UsdGeom.TetMesh(prim)
                for prim in stage.Traverse()
                if prim.IsA(UsdGeom.TetMesh)
            ]
            # One TetMesh per heart and contrast label.
            assert len(tet_meshes) > 1, f"{mesher} USD should hold a TetMesh per label"
            for tet_mesh in tet_meshes:
                point_samples = tet_mesh.GetPointsAttr().GetTimeSamples()
                assert len(point_samples) == len(tetmesh_files)

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
            max_pixels=_MAX_PX_GPU_SEGMENTATION,
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial01ConvertToUSDTCIALung4DCT:
    """End-to-end test for tutorial_01_convert_to_usd_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_01_convert_to_usd_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        _require_files(
            _TUTORIAL_PATHS.data_directory(test_mode=True) / "TCIA-4DLung",
            "103_HM10395/103_HM10395_g0??.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )

        out_dir = _TUTORIAL_OUTPUT / "tutorial_01_convert_to_usd_tcia_lung_4d_ct"
        results = _run_tutorial_script("tutorial_01_convert_to_usd_tcia_lung_4d_ct.py")
        assert Path(results["usd_file"]).exists(), "USD file should exist"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


# -----------------------------------------------------------------------------
# Tutorial 2 - Finetune ICON registration
#
# Each variant finetunes uniGradICON, so they are GPU tests as well as slow
# ones, and each needs its own manually acquired dataset.
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_gpu
class TestTutorial02FinetuneICONDistancemapDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_02_finetune_icon_distancemap_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_02_finetune_icon_distancemap_duke_heart_4d_labelmaps"

    def test_run(
        self,
        test_directories: dict[str, Path],
        duke_heart_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "Duke-Heart-4DLabelmaps",
            "pm*",
            "Fetch it with: monai-physio-download-data Duke-Heart-4DLabelmaps.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_02_finetune_icon_distancemap_duke_heart_4d_labelmaps"
        )
        results = _run_tutorial_script(
            "tutorial_02_finetune_icon_distancemap_duke_heart_4d_labelmaps.py"
        )
        assert Path(results["weights_path"]).exists(), "Finetuned weights should exist"
        assert results["summary_file"].exists(), "Registration summary should exist"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_gpu
class TestTutorial02FinetuneICONDistancemapTCIALung4DCT:
    """End-to-end test for tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "TCIA-4DLung",
            "*_HM10395/*_HM10395_g0??.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct"
        )
        results = _run_tutorial_script(
            "tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py"
        )
        assert Path(results["weights_path"]).exists(), "Finetuned weights should exist"
        assert results["registered_distance_maps"], "Registered distance maps expected"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_gpu
class TestTutorial02FinetuneICONTCIALung4DCT:
    """End-to-end test for tutorial_02_finetune_icon_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_02_finetune_icon_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "TCIA-4DLung",
            "*_HM10395/*_HM10395_g0??.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )

        out_dir = _TUTORIAL_OUTPUT / "tutorial_02_finetune_icon_tcia_lung_4d_ct"
        results = _run_tutorial_script("tutorial_02_finetune_icon_tcia_lung_4d_ct.py")
        assert Path(results["weights_path"]).exists(), "Finetuned weights should exist"
        assert results["registered_images"], "Registered images expected"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


# -----------------------------------------------------------------------------
# Tutorial 3 - Reconstruct 4D CT
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial03ReconstructSlicerHeart4DCT:
    """End-to-end test for tutorial_03_reconstruct_slicer_heart_4d_ct.py."""

    _class_name = "tutorial_03_reconstruct_slicer_heart_4d_ct"

    def test_run(
        self, test_directories: dict[str, Path], test_images: list[Any]
    ) -> None:
        out_dir = _TUTORIAL_OUTPUT / "tutorial_03_reconstruct_slicer_heart_4d_ct"
        results = _run_tutorial_script("tutorial_03_reconstruct_slicer_heart_4d_ct.py")
        assert results["reconstructed_files"], (
            "At least one reconstructed frame expected"
        )
        for f in results["reconstructed_files"]:
            assert f.exists(), f"Reconstructed frame missing: {f}"

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial03ReconstructTCIALung4DCT:
    """End-to-end test for tutorial_03_reconstruct_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_03_reconstruct_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        # Match the phase files the script itself globs, not a directory layout
        # it never uses.
        tcia_dir = test_directories["data"] / "TCIA-4DLung"
        if not list(tcia_dir.glob("103_HM10395/103_HM10395_g0??.nii.gz")):
            pytest.skip(
                "TCIA-4DLung 103_HM10395 phases not downloaded. See data/README.md "
                "for instructions."
            )

        out_dir = _TUTORIAL_OUTPUT / "tutorial_03_reconstruct_tcia_lung_4d_ct"
        results = _run_tutorial_script("tutorial_03_reconstruct_tcia_lung_4d_ct.py")
        assert results["reconstructed_files"], (
            "At least one reconstructed frame expected"
        )
        for f in results["reconstructed_files"]:
            assert f.exists(), f"Reconstructed frame missing: {f}"

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)


# -----------------------------------------------------------------------------
# Tutorial 4 - CT Segmentation to VTK
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial04ConvertToVTKSlicerHeart4DCT:
    """End-to-end test for tutorial_04_convert_to_vtk_slicer_heart_4d_ct.py."""

    _class_name = "tutorial_04_convert_to_vtk_slicer_heart_4d_ct"

    def test_run(
        self, test_directories: dict[str, Path], test_images: list[Any]
    ) -> None:
        out_dir = _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_slicer_heart_4d_ct"
        results = _run_tutorial_script(
            "tutorial_04_convert_to_vtk_slicer_heart_4d_ct.py"
        )
        assert results["surface_file"].exists(), "Combined VTP surface should exist"

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial04ConvertToVTKDukeHeart4DLabelmaps:
    """End-to-end test for tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps.py."""

    _class_name = "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps"

    def test_run(
        self,
        test_directories: dict[str, Path],
        duke_heart_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "Duke-Heart-4DLabelmaps",
            "pm[0-9][0-9][0-9][0-9]",
            "Fetch it with: monai-physio-download-data Duke-Heart-4DLabelmaps.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps"
        )
        results = _run_tutorial_script(
            "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps.py"
        )
        assert results["case_dirs"], "At least one case should be meshed"
        assert list(out_dir.glob("*.vtp")), f"No surfaces written to {out_dir}"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial04ConvertToVTKTCIALung4DCT:
    """End-to-end test for tutorial_04_convert_to_vtk_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_04_convert_to_vtk_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "TCIA-4DLung",
            "*_HM10395/*_HM10395_g0??.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )

        out_dir = _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_tcia_lung_4d_ct"
        results = _run_tutorial_script("tutorial_04_convert_to_vtk_tcia_lung_4d_ct.py")
        assert results["surface_file"].exists(), "Lung VTP surface should exist"
        assert results["labelmap_file"].exists(), "Lung labelmap should exist"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


# -----------------------------------------------------------------------------
# Tutorial 5 - VTK to USD
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial05ConvertVTKToUSDSlicerHeart4DCT:
    """End-to-end test for tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct.py."""

    _class_name = "tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct"

    def test_run(
        self, test_directories: dict[str, Path], test_images: list[Any]
    ) -> None:
        # The script reads this exact directory and offers no input override,
        # so bootstrap Tutorial 4 rather than pointing it at other surfaces.
        input_dir = _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_slicer_heart_4d_ct"
        if not list(input_dir.glob("patient_*.vtp")):
            _run_tutorial_script("tutorial_04_convert_to_vtk_slicer_heart_4d_ct.py")
            assert list(input_dir.glob("patient_*.vtp")), (
                f"Tutorial 4 bootstrap did not create surfaces in: {input_dir}"
            )

        out_dir = _TUTORIAL_OUTPUT / "tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct"
        results = _run_tutorial_script(
            "tutorial_05_convert_vtk_to_usd_slicer_heart_4d_ct.py"
        )
        assert results["usd_file"], "USD file path should not be empty"
        assert Path(results["usd_file"]).exists(), "USD file should exist"
        assert len(results["structures"]) > 1, (
            "Per-structure surfaces expected, so that each becomes its own prim"
        )

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(
            results["screenshots"], tt, max_pixels=_MAX_PX_GPU_SEGMENTATION
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial05ConvertVTKToUSDDukeHeart4DLabelmaps:
    """End-to-end test for tutorial_05_convert_vtk_to_usd_duke_heart_4d_labelmaps.py."""

    _class_name = "tutorial_05_convert_vtk_to_usd_duke_heart_4d_labelmaps"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        # The script reads this exact directory and offers no input override,
        # so bootstrap Tutorial 4 rather than pointing it at other surfaces.
        input_dir = (
            _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps"
        )
        if not list(input_dir.glob("*.vtp")):
            _require_files(
                test_directories["data"] / "Duke-Heart-4DLabelmaps",
                "pm[0-9][0-9][0-9][0-9]",
                "Fetch it with: monai-physio-download-data Duke-Heart-4DLabelmaps.",
            )
            _run_tutorial_script(
                "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps.py"
            )
            assert list(input_dir.glob("*.vtp")), (
                f"Tutorial 4 bootstrap did not create surfaces in: {input_dir}"
            )

        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_05_convert_vtk_to_usd_duke_heart_4d_labelmaps"
        )
        results = _run_tutorial_script(
            "tutorial_05_convert_vtk_to_usd_duke_heart_4d_labelmaps.py"
        )
        assert results["usd_files"], "At least one USD file expected"
        for usd_file in results["usd_files"]:
            assert Path(usd_file).exists(), f"USD file missing: {usd_file}"
        assert len(results["structures"]) > 1, (
            "Per-structure surfaces expected, so that each becomes its own prim"
        )

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


# -----------------------------------------------------------------------------
# Tutorial 6 - Create Statistical Shape Model
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial06CreateStatisticalModelKCLHeart4DMeshes:
    """End-to-end test of one tutorial script.

    ``tutorial_06_create_statistical_model_kcl_heart_4d_meshes.py``
    """

    _class_name = "tutorial_06_create_statistical_model_kcl_heart_4d_meshes"

    def test_run(
        self, test_directories: dict[str, Path], download_kcl_heart_model: Path
    ) -> None:
        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_06_create_statistical_model_kcl_heart_4d_meshes"
        )
        results = _run_tutorial_script(
            "tutorial_06_create_statistical_model_kcl_heart_4d_meshes.py"
        )
        assert results["model_file"].exists(), "pca_model.json should exist"
        assert results["mean_surface_file"].exists(), "Mean surface VTP should exist"

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial06CreateStatisticalModelDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_06_create_statistical_model_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        # The model is built from Tutorial 4's surfaces, not from the dataset.
        _require_files(
            _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps",
            "*.vtp",
            "Run tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps.py first.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps"
        )
        results = _run_tutorial_script(
            "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps.py"
        )
        assert results["model_file"].exists(), "pca_model.json should exist"
        assert results["mean_surface_file"].exists(), "Mean surface VTP should exist"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial06CreateStatisticalModelTCIALung4DCT:
    """End-to-end test for tutorial_06_create_statistical_model_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_06_create_statistical_model_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        # This variant segments the g070 phases itself, so the images are input.
        _require_files(
            test_directories["data"] / "TCIA-4DLung",
            "*_HM10395/*_HM10395_g070.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_06_create_statistical_model_tcia_lung_4d_ct"
        )
        results = _run_tutorial_script(
            "tutorial_06_create_statistical_model_tcia_lung_4d_ct.py"
        )
        assert results["model_file"].exists(), "pca_model.json should exist"
        assert results["mean_surface_file"].exists(), "Mean surface VTP should exist"

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial07FitStatisticalModelToPatientKCLHeart4DMeshes:
    """End-to-end test of one tutorial script.

    ``tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes.py``
    """

    _class_name = "tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes"

    def test_run(
        self,
        test_directories: dict[str, Path],
        download_kcl_heart_model: Path,
        dirlab_test_data: Path,
    ) -> None:
        # The patient scan comes from DIR-Lab, which must be acquired manually.
        if not (
            test_directories["data"] / "DirLab-4DCT" / "Case1Pack_T70.mha"
        ).exists():
            pytest.skip(
                "DirLab-4DCT Case1Pack_T70 not downloaded. See data/README.md "
                "for instructions."
            )

        pca_json = (
            _TUTORIAL_OUTPUT
            / "tutorial_06_create_statistical_model_kcl_heart_4d_meshes"
            / "pca_model.json"
        )
        if not pca_json.exists():
            _run_tutorial_script(
                "tutorial_06_create_statistical_model_kcl_heart_4d_meshes.py"
            )
            assert pca_json.exists(), (
                "Tutorial 6 bootstrap did not create the expected PCA model file: "
                f"{pca_json}"
            )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes"
        )
        results = _run_tutorial_script(
            "tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes.py"
        )
        # ``out_dir.name`` is the tutorial's ``project_name`` file prefix.
        registered_surface_file = (
            out_dir / f"{out_dir.name}_template_surface_registered.vtp"
        )
        assert registered_surface_file.exists(), "Registered surface VTP should exist"

        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)
        _compare_metrics(
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
            [
                (
                    "tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes_"
                    "registered_coefficients.json"
                )
            ],
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial07FitStatisticalModelToPatientDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_07_fit_statistical_model_to_patient_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_07_fit_statistical_model_to_patient_duke_heart_4d_labelmaps"

    def test_run(
        self,
        test_directories: dict[str, Path],
        duke_heart_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "Duke-Heart-4DLabelmaps",
            "pm*",
            "Fetch it with: monai-physio-download-data Duke-Heart-4DLabelmaps.",
        )
        _require_files(
            _TUTORIAL_OUTPUT
            / "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps",
            "pca_model.json",
            "Run tutorial_06_create_statistical_model_duke_heart_4d_labelmaps.py "
            "first.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_07_fit_statistical_model_to_patient_duke_heart_4d_labelmaps"
        )
        results = _run_tutorial_script(
            "tutorial_07_fit_statistical_model_to_patient_duke_heart_4d_labelmaps.py"
        )
        # ``out_dir.name`` is the tutorial's ``project_name`` file prefix.
        assert (out_dir / f"{out_dir.name}_template_surface_registered.vtp").exists(), (
            "Registered surface VTP should exist"
        )

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )
        _compare_metrics(
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
            [
                (
                    "tutorial_07_fit_statistical_model_to_patient_"
                    "duke_heart_4d_labelmaps_registered_coefficients.json"
                )
            ],
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial07FitStatisticalModelToPatientTCIALung4DCT:
    """End-to-end test of one tutorial script.

    ``tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct.py``
    """

    _class_name = "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
        chest_ct_test_data: Path,
    ) -> None:
        # The lung variant fits the ungated Chest-CT scan, which the
        # download CLI provides, rather than a gated TCIA-4DLung phase.
        _require_files(
            test_directories["data"] / "Chest-CT",
            "Chest-CT.mha",
            "Fetch it with: monai-physio-download-data Chest-CT.",
        )
        _require_files(
            _TUTORIAL_OUTPUT / "tutorial_06_create_statistical_model_tcia_lung_4d_ct",
            "pca_model.json",
            "Run tutorial_06_create_statistical_model_tcia_lung_4d_ct.py first.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct"
        )
        results = _run_tutorial_script(
            "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct.py"
        )
        assert (out_dir / f"{out_dir.name}_template_surface_registered.vtp").exists(), (
            "Registered surface VTP should exist"
        )

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )
        _compare_metrics(
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
            [
                (
                    "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct_"
                    "registered_coefficients.json"
                )
            ],
        )


# -----------------------------------------------------------------------------
# Tutorial 8 - Fit the model to every gated frame of several patients
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial08FitModelTo4DPatientsDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps"

    def test_run(
        self,
        test_directories: dict[str, Path],
        duke_heart_test_data: Path,
    ) -> None:
        _require_files(
            test_directories["data"] / "Duke-Heart-4DLabelmaps",
            "pm*",
            "Fetch it with: monai-physio-download-data Duke-Heart-4DLabelmaps.",
        )
        _require_files(
            _TUTORIAL_OUTPUT
            / "tutorial_06_create_statistical_model_duke_heart_4d_labelmaps",
            "pca_model.json",
            "Run tutorial_06_create_statistical_model_duke_heart_4d_labelmaps.py "
            "first.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps"
        )
        results = _run_tutorial_script(
            "tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps.py"
        )
        assert results["cases"], "At least one case should be fitted"
        for case_id, case in results["cases"].items():
            assert case["fitted_reference_mesh_file"].exists(), (
                f"{case_id}: fitted SSM surface should exist"
            )

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial08FitModelTo4DPatientsTCIALung4DCT:
    """End-to-end test for tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
    ) -> None:
        _require_files(
            _TUTORIAL_PATHS.data_directory(test_mode=True) / "TCIA-4DLung",
            "*_HM10395/*_HM10395_g070.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )
        _require_files(
            _TUTORIAL_OUTPUT / "tutorial_06_create_statistical_model_tcia_lung_4d_ct",
            "pca_model.json",
            "Run tutorial_06_create_statistical_model_tcia_lung_4d_ct.py first.",
        )

        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct"
        )
        results = _run_tutorial_script(
            "tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py"
        )
        assert results["cases"], "At least one case should be fitted"
        for case_id, case in results["cases"].items():
            assert case["fitted_reference_mesh_file"].exists(), (
                f"{case_id}: fitted SSM surface should exist"
            )

        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


# -----------------------------------------------------------------------------
# Tutorials 9 and 10 - PhysicsNeMo train and infer
#
# Both need PhysicsNeMo/PyTorch Geometric (base dependencies) and the
# Tutorial 8 fitted meshes, so they skip rather than fail when either is
# absent.
# -----------------------------------------------------------------------------


def _require_physicsnemo() -> None:
    """Skip unless the MGN dependencies are installed.

    Fails instead of skipping under ``--require-tutorial-data``: PhysicsNeMo
    and PyTorch Geometric are base dependencies of monai-physio, and
    torch-scatter is part of the full environment those runs expect, so their
    absence there means the environment is broken, not merely that optional
    data is missing.
    """
    if importlib.util.find_spec("physicsnemo") is None:
        reason = (
            "PhysicsNeMo not installed, though it is a base dependency of "
            "monai-physio; the environment may be broken."
        )
        if tutorial_data_is_required():
            pytest.fail(f"{reason} (--require-tutorial-data or --run-all is set)")
        pytest.skip(reason)
    if importlib.util.find_spec("torch_geometric") is None:
        reason = (
            "PyTorch Geometric not installed, though it is a base dependency "
            "of monai-physio; the environment may be broken."
        )
        if tutorial_data_is_required():
            pytest.fail(f"{reason} (--require-tutorial-data or --run-all is set)")
        pytest.skip(reason)
    if importlib.util.find_spec("torch_scatter") is None:
        reason = (
            "torch-scatter not installed; MeshGraphNet needs the build matching "
            "the installed torch (see docs/installation.rst)."
        )
        if tutorial_data_is_required():
            pytest.fail(f"{reason} (--require-tutorial-data or --run-all is set)")
        pytest.skip(reason)


def _require_physicsnemo_and_tutorial_08() -> Path:
    """Skip unless the MGN dependencies and three Tutorial 8 cases are present."""
    _require_physicsnemo()
    data_dir = _TUTORIAL_OUTPUT / "tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct"
    if len(list(data_dir.glob("*_HM10395"))) < 3:
        skip_or_fail_missing_data(
            "Fewer than three Tutorial 8 cases under "
            "the Tutorial 8 lung output directory. "
            "Run tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py first."
        )
    return data_dir


def _require_physicsnemo_and_tutorial_08_duke() -> Path:
    """Skip unless the MGN dependencies and the Tutorial 8 Duke cases are present."""
    _require_physicsnemo()
    data_dir = (
        _TUTORIAL_OUTPUT
        / "tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps"
    )
    if not list(data_dir.glob("pm*")):
        pytest.skip(
            "No Tutorial 8 cases under the Tutorial 8 Duke heart output directory. "
            "Run tutorial_08_fit_model_to_4d_patients_duke_heart_4d_labelmaps.py first."
        )
    return data_dir


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial09TrainPhysicsNeMoMGNTCIALung4DCT:
    """End-to-end test for tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_physicsnemo_and_tutorial_08()

        results = _run_tutorial_script(
            "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py"
        )
        model_dir = Path(results["model_directory"])
        assert (model_dir / "mgn_stage_model.pt").exists(), "Checkpoint should exist"
        assert results["cases"], "At least one held-out case should be evaluated"

        # The model goes to the shared weights directory; the manifests, the
        # evaluation and the screenshots stay under the tutorial's output.
        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=_TUTORIAL_OUTPUT
            / "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct",
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial09TrainPhysicsNeMoMGNDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_physicsnemo_and_tutorial_08_duke()

        results = _run_tutorial_script(
            "tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps.py"
        )
        model_dir = Path(results["model_directory"])
        assert (model_dir / "mgn_stage_model.pt").exists(), "Checkpoint should exist"
        assert results["cases"], "At least one held-out case should be evaluated"

        # The model goes to the shared weights directory; the manifests, the
        # evaluation and the screenshots stay under the tutorial's output.
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(
                self._class_name,
                _TUTORIAL_OUTPUT
                / "tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps",
                test_directories["baselines"],
            ),
        )


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial10InferPhysicsNeMoMGNTCIALung4DCT:
    """End-to-end test for tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_physicsnemo_and_tutorial_08()

        # ParametersTCIALung4DCT.mgn_weights_directory under test mode, which is
        # where Tutorial 9 trains to. Reading the full-run directory instead
        # would look for a checkpoint the test run never writes.
        model_dir = _TUTORIAL_WEIGHTS / "physicsnemo_mgn_lung_motion"
        if not (model_dir / "mgn_stage_model.pt").exists():
            _run_tutorial_script("tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py")
            assert (model_dir / "mgn_stage_model.pt").exists(), (
                f"Tutorial 9 bootstrap did not create a checkpoint under {model_dir}"
            )

        results = _run_tutorial_script(
            "tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct.py"
        )
        assert results["predicted_surfaces"], "At least one predicted surface expected"
        assert Path(results["predicted_surfaces"][0]).exists(), (
            "Predicted surface should exist"
        )
        assert Path(results["usd_file"]).exists(), "USD file should exist"

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_10_infer_physicsnemo_mgn_tcia_lung_4d_ct"
            / "103_HM10395"
        )
        tt = ProcessTests(
            class_name=self._class_name,
            results_dir=out_dir,
            baselines_dir=test_directories["baselines"] / self._class_name,
        )
        _compare_screenshots(results["screenshots"], tt)


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial10InferPhysicsNeMoMGNDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_10_infer_physicsnemo_mgn_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_10_infer_physicsnemo_mgn_duke_heart_4d_labelmaps"

    def test_run(
        self,
        test_directories: dict[str, Path],
        duke_heart_test_data: Path,
    ) -> None:
        _require_physicsnemo_and_tutorial_08_duke()

        # ParametersDukeHeart4DLabelmaps.mgn_weights_directory, where Tutorial 9
        # trains to.
        model_dir = _TUTORIAL_WEIGHTS / "physicsnemo_mgn_duke_heart_motion"
        if not (model_dir / "mgn_stage_model.pt").exists():
            _run_tutorial_script(
                "tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps.py"
            )
            assert (model_dir / "mgn_stage_model.pt").exists(), (
                f"Tutorial 9 bootstrap did not create a checkpoint under {model_dir}"
            )

        results = _run_tutorial_script(
            "tutorial_10_infer_physicsnemo_mgn_duke_heart_4d_labelmaps.py"
        )
        assert results["predicted_surfaces"], "At least one predicted surface expected"
        assert Path(results["usd_file"]).exists(), "USD file should exist"

        # ParametersDukeHeart4DLabelmaps.hold_out_case names the output subdirectory.
        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_10_infer_physicsnemo_mgn_duke_heart_4d_labelmaps"
            / "pm0027"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


# -----------------------------------------------------------------------------
# Tutorial 12 - End-to-end inference, from a raw image to a moving anatomy
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial12InferCardiacMotionDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_12_infer_cardiac_motion_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_12_infer_cardiac_motion_duke_heart_4d_labelmaps"

    def test_run(
        self,
        test_directories: dict[str, Path],
        duke_heart_test_data: Path,
    ) -> None:
        _require_physicsnemo()
        # This tutorial starts from the raw labelmaps, so it needs only Tutorial
        # 9's weights, which carry the shape model they were trained against.
        _require_files(
            test_directories["data"] / "Duke-Heart-4DLabelmaps",
            "pm*",
            "Fetch it with: monai-physio-download-data Duke-Heart-4DLabelmaps.",
        )
        _require_files(
            _TUTORIAL_WEIGHTS / "physicsnemo_mgn_duke_heart_motion",
            "mgn_stage_model.pt",
            "Run tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps.py first.",
        )

        results = _run_tutorial_script(
            "tutorial_12_infer_cardiac_motion_duke_heart_4d_labelmaps.py"
        )
        assert results["pca_coefficients_file"].exists(), "Fitted shape parameters"
        assert results["predicted_surfaces"], "At least one predicted surface expected"
        assert Path(results["usd_file"]).exists(), "USD file should exist"
        assert results["runtime_file"].exists(), "Per-step runtime record should exist"

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_12_infer_cardiac_motion_duke_heart_4d_labelmaps"
            / "pm0027"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )
        _compare_metrics(
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
            ["pm0027_ssm_pca_coefficients.json"],
        )


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial12InferRespiratoryMotionTCIALung4DCT:
    """End-to-end test for tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct.py."""

    _class_name = "tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
        chest_ct_test_data: Path,
    ) -> None:
        _require_physicsnemo()
        _require_files(
            test_directories["data"] / "TCIA-4DLung",
            "103_HM10395/103_HM10395_g0??.nii.gz",
            "TCIA-4DLung is acquired manually; see data/README.md.",
        )
        _require_files(
            _TUTORIAL_OUTPUT / "tutorial_06_create_statistical_model_tcia_lung_4d_ct",
            "pca_model.json",
            "Run tutorial_06_create_statistical_model_tcia_lung_4d_ct.py first.",
        )
        _require_files(
            _TUTORIAL_WEIGHTS / "physicsnemo_mgn_lung_motion",
            "mgn_stage_model.pt",
            "Run tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py first.",
        )

        results = _run_tutorial_script(
            "tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct.py"
        )
        assert results["pca_coefficients_file"].exists(), "Fitted shape parameters"
        assert results["predicted_surfaces"], "At least one predicted surface expected"
        assert Path(results["usd_file"]).exists(), "USD file should exist"
        assert results["runtime_file"].exists(), "Per-step runtime record should exist"

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct"
            / "103_HM10395"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )
        _compare_metrics(
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
            ["103_HM10395_ssm_pca_coefficients.json"],
        )


# -----------------------------------------------------------------------------
# Tutorial 13 - Both rhythms on one scan
#
# It segments the heart with Simpleware and infers both networks, so it needs
# every optional dependency the toolkit has.
# -----------------------------------------------------------------------------


@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
@pytest.mark.requires_simpleware
class TestTutorial13CombineHeartAndLungMotionChest3DCT:
    """End-to-end test for tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py."""

    _class_name = "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"

    def test_run(
        self,
        test_directories: dict[str, Path],
        tcia_4d_lung_test_data: Path,
        duke_heart_test_data: Path,
        chest_ct_test_data: Path,
    ) -> None:
        _require_physicsnemo()
        # The ungated clinical scan both rhythms are inferred onto.
        _require_files(
            test_directories["data"] / "Chest-CT",
            "Chest-CT.mha",
            "Fetch it with: monai-physio-download-data Chest-CT.",
        )
        # Tutorial 7 (lung) fits that same scan; its output is the reference
        # geometry the respiratory network is conditioned on.
        _require_files(
            _TUTORIAL_OUTPUT
            / "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct",
            "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct_registered_"
            "coefficients.json",
            "Run tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct.py "
            "first.",
        )
        for weights_dir, tutorial in (
            (
                "physicsnemo_mgn_lung_motion",
                "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py",
            ),
            (
                "physicsnemo_mgn_duke_heart_motion",
                "tutorial_09_train_physicsnemo_mgn_duke_heart_4d_labelmaps.py",
            ),
        ):
            _require_files(
                _TUTORIAL_WEIGHTS / weights_dir,
                "mgn_stage_model.pt",
                f"Run {tutorial} first.",
            )

        results = _run_tutorial_script(
            "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py"
        )
        assert results["combined_surfaces"], "Combined-motion frames expected"
        assert Path(results["usd_file"]).exists(), "Combined 4D USD should exist"

        out_dir = (
            _TUTORIAL_OUTPUT / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


def _require_physicsnemo_sym() -> None:
    """Skip unless PhysicsNeMo Sym is importable.

    It supplies ``PhysicsInformer``, which the physics-informed trainer builds
    its residual on.  It ships inside ``nvidia-physicsnemo`` rather than as a
    separate distribution, so an older PhysicsNeMo is what makes this fail.
    """
    _require_physicsnemo()
    if importlib.util.find_spec("physicsnemo.sym") is None:
        skip_or_fail_missing_data(
            "physicsnemo.sym not available; it ships inside nvidia-physicsnemo, "
            "so upgrade that package to get PhysicsInformer."
        )


def _require_tutorial_16() -> Path:
    """Skip unless Tutorial 16 left manifests and a template behind."""
    prep_dir = (
        _TUTORIAL_OUTPUT
        / "tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps"
    )
    if not list(prep_dir.glob("manifests/*_manifest.json")):
        skip_or_fail_missing_data(
            "No Tutorial 16 manifests under its output directory. Run "
            "tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps.py first."
        )
    return prep_dir


def _require_tutorial_17() -> Path:
    """Skip unless Tutorial 17 trained a physics-informed checkpoint."""
    weights_dir = _TUTORIAL_WEIGHTS / "physicsnemo_physics_informed_motion_duke_heart"
    if not list(weights_dir.glob("*_stage_model.pt")):
        skip_or_fail_missing_data(
            "No physics-informed checkpoint under its weights directory. Run "
            "tutorial_17_physics_informed_motion_train_duke_heart_4d_labelmaps.py "
            "first."
        )
    return weights_dir


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial16PhysicsInformedMotionPrepDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_files(
            _TUTORIAL_OUTPUT / "tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps",
            "*_ref_heart_minus_interior_chambers.vtp",
            "Run tutorial_04_convert_to_vtk_duke_heart_4d_labelmaps.py first.",
        )
        _require_files(
            test_directories["data"] / "Duke-Heart-4DLabelmaps",
            "pm*/*_ref_labelmap.nii.gz",
            "Duke-Heart-4DLabelmaps is not public yet; "
            "see data/Duke-Heart-4DLabelmaps/README.md.",
        )

        results = _run_tutorial_script(
            "tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps.py"
        )
        assert results["manifests"], "At least one case should yield a manifest"
        assert results["template_file"].exists(), "The tet template should exist"
        assert results["model_file"].exists(), "The volumetric model should exist"

        # The whole point of this tutorial is that the model has an interior,
        # so assert the template is volumetric rather than merely present.
        template = pv.read(str(results["template_file"]))
        tets = template.cells_dict[np.uint8(pv.CellType.TETRA)]
        assert len(tets) > 0, "The template should carry tetrahedra"
        quality = np.asarray(
            template.cell_quality(["scaled_jacobian"]).cell_data["scaled_jacobian"]
        )
        assert quality.min() >= 0.1, (
            "trim_tetrahedra_to_surface holds every cell above a scaled Jacobian "
            f"of 0.1; the worst here is {quality.min():.3f}"
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial17PhysicsInformedMotionTrainDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_17_physics_informed_motion_train_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_17_physics_informed_motion_train_duke_heart_4d_labelmaps"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_physicsnemo_sym()
        _require_tutorial_16()

        results = _run_tutorial_script(
            "tutorial_17_physics_informed_motion_train_duke_heart_4d_labelmaps.py"
        )
        assert results["checkpoint"].exists(), "A checkpoint should be written"
        assert results["runs"]["physics_informed"]["training_loss"], (
            "The physics-informed run should report a per-epoch loss"
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_16_physics_informed_motion_prep_duke_heart_4d_labelmaps"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
@pytest.mark.requires_physicsnemo
class TestTutorial18PhysicsInformedMotionInferDukeHeart4DLabelmaps:
    """End-to-end test of one tutorial script.

    ``tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps.py``
    """

    _class_name = "tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_physicsnemo_sym()
        _require_tutorial_16()
        _require_tutorial_17()

        results = _run_tutorial_script(
            "tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps.py"
        )
        assert results["comparison_file"].exists(), "The comparison CSV should exist"
        assert results["usd_file"].exists(), "The animated USD should exist"
        assert results["stress_files"], "Every predicted phase should carry stress"

        # The USD is colored by a scalar this tutorial never writes directly:
        # it supplies the tensor, and ConvertVTKToUSD derives the scalar.
        stressed = pv.read(str(results["stress_files"][0]))
        assert stressed.point_data["stress"].shape[1] == 9, (
            "compute_von_mises_stress needs a 9-component tensor to reduce"
        )

        out_dir = (
            _TUTORIAL_OUTPUT
            / "tutorial_18_physics_informed_motion_infer_duke_heart_4d_labelmaps"
            / "pm0027"
        )
        _compare_screenshots(
            results["screenshots"],
            _baseline_tools(self._class_name, out_dir, test_directories["baselines"]),
        )


def _require_netgen() -> None:
    """Skip unless netgen, which the ``[aorta]`` extra installs, is present.

    Tutorials 20 and 21 mesh the aorta with netgen.  scikit-image, the other
    ``[aorta]`` requirement, also arrives with the base dependencies, so netgen
    is what an install without ``[aorta]`` lacks.
    """
    if importlib.util.find_spec("netgen") is None:
        pytest.skip('netgen not installed; install "monai-physio[aorta]"')


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial19SimulateAortaFlow1DNSChest3DCT:
    """End-to-end test for tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct.py.

    Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
    """

    _class_name = "tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        pytest.importorskip("skimage")
        tutorial_13_dir = (
            _TUTORIAL_OUTPUT / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )
        for pattern in ("chest_ct_merged_labelmap.mha", "combined_labelmap_*.mha"):
            _require_files(
                tutorial_13_dir,
                pattern,
                "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first.",
            )

        results = _run_tutorial_script(
            "tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct.py"
        )
        for path in results["files"].values():
            assert Path(path).exists(), f"{path} should exist"
        summary = results["summary"]
        assert summary["root_diastolic_mmhg"] < summary["root_systolic_mmhg"]

        out_dir = _TUTORIAL_OUTPUT / self._class_name
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        _compare_screenshots(results["screenshots"], tt)
        _compare_metrics(tt, ["summary.json"], _FLOW_SCALED_KEYS)
        _compare_scaled_metrics(
            out_dir / "summary.json",
            test_directories["baselines"] / self._class_name / "summary.json",
            _FLOW_SCALED_KEYS,
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial20SimulateAortaFlow3DNSChest3DCT:
    """End-to-end test for tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct.py.

    Requires the ``[aorta]`` extra (``monai-physio[aorta]``) for netgen, and
    NVIDIA cuDSS.
    """

    _class_name = "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_netgen()
        require_cudss()
        tutorial_13_dir = (
            _TUTORIAL_OUTPUT / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )
        for pattern in ("chest_ct_merged_labelmap.mha", "combined_labelmap_*.mha"):
            _require_files(
                tutorial_13_dir,
                pattern,
                "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first.",
            )

        results = _run_tutorial_script(
            "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct.py"
        )
        for path in results["files"].values():
            assert Path(path).exists(), f"{path} should exist"
        summary = results["summary"]
        assert summary["root_diastolic_mmhg"] < summary["root_systolic_mmhg"]
        assert summary["max_net_port_flow_relative"] < 1e-3

        out_dir = _TUTORIAL_OUTPUT / self._class_name
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        _compare_screenshots(results["screenshots"], tt)
        _compare_metrics(tt, ["summary.json"], _FLOW_SCALED_KEYS)
        _compare_scaled_metrics(
            out_dir / "summary.json",
            test_directories["baselines"] / self._class_name / "summary.json",
            _FLOW_SCALED_KEYS,
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial21SimulateAortaFlowFSINSChest3DCT:
    """End-to-end test for tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct.py.

    Requires the ``[aorta]`` extra (``monai-physio[aorta]``) for netgen, and
    NVIDIA cuDSS.
    """

    _class_name = "tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct"

    # The FSI solve takes about 40 minutes, beyond the suite-wide 1200 s
    # pytest-timeout backstop, which on Windows kills the whole run.
    @pytest.mark.timeout(5400)
    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_netgen()
        require_cudss()
        tutorial_13_dir = (
            _TUTORIAL_OUTPUT / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )
        for pattern in ("chest_ct_merged_labelmap.mha", "combined_labelmap_*.mha"):
            _require_files(
                tutorial_13_dir,
                pattern,
                "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first.",
            )

        results = _run_tutorial_script(
            "tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct.py"
        )
        for path in results["files"].values():
            assert Path(path).exists(), f"{path} should exist"
        summary = results["summary"]
        assert summary["root_diastolic_mmhg"] < summary["root_systolic_mmhg"]
        assert summary["unconverged_coupling_steps"] == 0
        assert summary["max_net_port_flow_relative"] < 1e-2

        out_dir = _TUTORIAL_OUTPUT / self._class_name
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        _compare_screenshots(results["screenshots"], tt)
        _compare_metrics(tt, ["summary.json"], _FSI_SCALED_KEYS)
        _compare_scaled_metrics(
            out_dir / "summary.json",
            test_directories["baselines"] / self._class_name / "summary.json",
            _FSI_SCALED_KEYS,
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial22SimulateAortaFlow3DLBChest3DCT:
    """End-to-end test for tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct.py.

    Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
    """

    _class_name = "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        pytest.importorskip("skimage")
        tutorial_13_dir = (
            _TUTORIAL_OUTPUT / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )
        for pattern in ("chest_ct_merged_labelmap.mha", "combined_labelmap_*.mha"):
            _require_files(
                tutorial_13_dir,
                pattern,
                "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first.",
            )

        results = _run_tutorial_script(
            "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct.py"
        )
        for path in results["files"].values():
            assert Path(path).exists(), f"{path} should exist"
        summary = results["summary"]
        assert summary["root_diastolic_mmhg"] < summary["root_systolic_mmhg"]
        assert summary["max_mach"] < 0.1
        assert summary["max_mass_residual"] < 1e-3

        out_dir = _TUTORIAL_OUTPUT / self._class_name
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        _compare_screenshots(results["screenshots"], tt)
        _compare_metrics(tt, ["summary.json"], _FLOW_SCALED_KEYS)
        _compare_scaled_metrics(
            out_dir / "summary.json",
            test_directories["baselines"] / self._class_name / "summary.json",
            _FLOW_SCALED_KEYS,
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial23SimulateAortaFlowFSILBChest3DCT:
    """End-to-end test for tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct.py.

    Requires the ``[aorta]`` extra (``monai-physio[aorta]``) for netgen, and
    NVIDIA cuDSS.
    """

    _class_name = "tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct"

    # The coupled run takes longer than the suite-wide 1200 s pytest-timeout
    # backstop, which on Windows kills the whole run.
    @pytest.mark.timeout(5400)
    def test_run(self, test_directories: dict[str, Path]) -> None:
        _require_netgen()
        require_cudss()
        tutorial_13_dir = (
            _TUTORIAL_OUTPUT / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )
        for pattern in ("chest_ct_merged_labelmap.mha", "combined_labelmap_*.mha"):
            _require_files(
                tutorial_13_dir,
                pattern,
                "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first.",
            )

        results = _run_tutorial_script(
            "tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct.py"
        )
        for path in results["files"].values():
            assert Path(path).exists(), f"{path} should exist"
        summary = results["summary"]
        assert summary["root_diastolic_mmhg"] < summary["root_systolic_mmhg"]
        assert summary["unconverged_coupling_steps"] == 0
        # The mass residual, not the net port flow, checks conservation: the
        # weakly compressible lattice stores blood as its pressure rises, by
        # about 6% of the peak inflow in the full run.
        assert summary["max_mach"] < 0.1
        assert summary["max_mass_residual"] < 1e-3

        out_dir = _TUTORIAL_OUTPUT / self._class_name
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        _compare_screenshots(results["screenshots"], tt)
        _compare_metrics(tt, ["summary.json"], _FSI_SCALED_KEYS)
        _compare_scaled_metrics(
            out_dir / "summary.json",
            test_directories["baselines"] / self._class_name / "summary.json",
            _FSI_SCALED_KEYS,
        )


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial24CompareAortaFlowNSLBChest3DCT:
    """End-to-end test for tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct.py.

    Requires the ``[aorta]`` extra (``monai-physio[aorta]``) and the outputs
    of Tutorials 20-23.
    """

    _class_name = "tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        pytest.importorskip("skimage")
        for name in (
            "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct",
            "tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct",
            "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct",
            "tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct",
        ):
            _require_files(
                _TUTORIAL_OUTPUT / name, "aorta_flow.usd", f"Run {name}.py first."
            )

        results = _run_tutorial_script(
            "tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct.py"
        )
        for path in results["files"].values():
            assert Path(path).exists(), f"{path} should exist"
        summary = results["summary"]
        for balance in summary["flow_balance"].values():
            assert abs(balance["imbalance_relative"]) < 2e-2
        for pair in ("rigid", "fsi"):
            assert summary[pair]["series"]["root_pressure_rms_relative"] < 0.2
            assert (
                summary["speedup_lb_over_ns"]["tutorial_defaults"][pair]["per_beat"] > 0
            )

        # The timings in summary.json vary from run to run, and the small
        # differences between the solvers vary with the moving-wall runs.
        # Compared are the values each solver reports and the flow balance.
        out_dir = _TUTORIAL_OUTPUT / self._class_name
        values = {
            "flow_balance": summary["flow_balance"],
            **{
                pair: {key: summary[pair][key] for key in ("summary", "flow_shares")}
                for pair in ("rigid", "fsi")
            },
        }
        with open(out_dir / "values.json", "w", encoding="utf-8") as file:
            json.dump(values, file, indent=2)
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        assert tt.compare_result_to_baseline_metrics(
            "values.json",
            relative_tol=_METRIC_REL_TOL,
            absolute_tol=_METRIC_ABS_TOL,
            ignore_keys=[
                "lb_minus_ns",
                "relative",
                "imbalance_relative",
                "lumen_volume_change_ml",
            ],
        ), "Metrics baseline mismatch: values.json"
        _compare_screenshots(results["screenshots"], tt, max_pixels=_MAX_PX_FSI_PLOT)


@pytest.mark.requires_gpu
@pytest.mark.tutorial
@pytest.mark.slow
class TestTutorial25ViewUSDSlicerHeart4DCT:
    """End-to-end test for tutorial_25_view_usd_slicer_heart_4d_ct.py.

    Requires the ``[view]`` extra (``monai-physio[view]``).
    """

    _class_name = "tutorial_25_view_usd_slicer_heart_4d_ct"

    def test_run(self, test_directories: dict[str, Path]) -> None:
        pytest.importorskip("newton")
        _require_files(
            _TUTORIAL_OUTPUT / "tutorial_01_convert_to_usd_slicer_heart_4d_ct",
            "cardiac_model.all_painted.usd",
            "Run tutorial_01_convert_to_usd_slicer_heart_4d_ct.py first.",
        )
        usd_file = (
            _TUTORIAL_OUTPUT
            / "tutorial_01_convert_to_usd_slicer_heart_4d_ct"
            / "cardiac_model.all_painted.usd"
        )
        before = usd_file.read_bytes()

        results = _run_tutorial_script("tutorial_25_view_usd_slicer_heart_4d_ct.py")
        assert results["frames"] > 1
        assert results["meshes"] > 1
        assert len(results["screenshots"]) == 3
        for path in results["screenshots"]:
            assert Path(path).stat().st_size > 0, f"{path} should not be empty"
        assert usd_file.read_bytes() == before, "The viewer must not change the USD"

        out_dir = _TUTORIAL_OUTPUT / self._class_name
        tt = _baseline_tools(self._class_name, out_dir, test_directories["baselines"])
        _compare_screenshots(results["screenshots"], tt)


def test_tutorial_24_compares_flows_sampled_alike() -> None:
    """Tutorial 24 matches LB step-mean flows to NS end-of-step flows.

    The same 1 Hz outlet flow, sampled at the end of each 1 ms step as NS
    reports it and averaged over each 2.5 ms step as LB reports it, should
    agree to well within the half-step lag that matching the step means at
    the step ends would leave.
    """
    pytest.importorskip("monai_physio.aorta")
    tutorials_dir = str(_REPO_ROOT / "tutorials")
    sys.path.insert(0, tutorials_dir)
    try:
        namespace = runpy.run_path(
            str(
                _REPO_ROOT
                / "tutorials"
                / "tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct.py"
            ),
            run_name="tutorial_24",
        )
    finally:
        sys.path.remove(tutorials_dir)
    omega = 2.0 * np.pi

    def series(dt_s: float, step_mean: bool) -> dict[str, Any]:
        times = np.arange(1, round(2.0 / dt_s) + 1) * dt_s
        flow = np.sin(omega * times)
        if step_mean:
            flow = (np.cos(omega * (times - dt_s)) - np.cos(omega * times)) / (
                omega * dt_s
            )
        pressure = 1e4 + 1e3 * np.sin(omega * times)
        return {
            "times_s": times,
            "inlet_flow_m3_s": np.sin(omega * times),
            "root_pressure_pa": pressure,
            "outlet_pressure_pa": {"outlet": pressure},
            "outlet_flow_m3_s": {"outlet": flow},
        }

    differences = namespace["compare_series"](
        series(0.001, step_mean=False), series(0.0025, step_mean=True), 1.0
    )
    # Matching the step means at the step ends would lag them by half a
    # step, an RMS difference of 0.56% of the peak flow here.
    assert differences["outlet_flow_rms_relative"] < 5e-4
