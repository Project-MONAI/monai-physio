"""Synthetic tests for the PhysicsNeMo manifest and lazy sample dataset.

These cover the target contract - the manifest names a point-data array and the
dataset returns it verbatim - with no torch or PhysicsNeMo involvement, so they
run in the default fast suite.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import json
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv

from monai_physio import _torch_scatter_compat as compat
from monai_physio import process_physicsnemo as pnt

_TARGET_ARRAY = "displacement"
_STAGES = (0.0, 0.5)


def _sphere() -> pv.PolyData:
    """Small sphere shared by the reference and phase meshes."""
    return pv.Sphere(radius=10.0, theta_resolution=8, phi_resolution=8)


def _write_subject(tmp_path: Path, targets: list[np.ndarray]) -> Path:
    """Write a reference mesh, phase target meshes and a manifest; return it."""
    reference = _sphere()
    reference.save(str(tmp_path / "reference.vtp"))

    (tmp_path / "coefficients.json").write_text(
        json.dumps([0.5, -0.25]), encoding="utf-8"
    )

    phases = []
    for index, (stage, values) in enumerate(zip(_STAGES, targets)):
        phase_mesh = _sphere()
        phase_mesh.point_data[_TARGET_ARRAY] = values
        phase_file = tmp_path / f"phase_{index}.vtp"
        phase_mesh.save(str(phase_file))
        phases.append({"mesh": str(phase_file), "stage": stage})

    manifest = {
        "subject_id": "subject_01",
        "fitted_reference_mesh": str(tmp_path / "reference.vtp"),
        "pca_coefficients": str(tmp_path / "coefficients.json"),
        "target_array": _TARGET_ARRAY,
        "phases": phases,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _targets(n_points: int, n_target: int, offset: float) -> np.ndarray:
    """Deterministic, non-constant target values."""
    values = np.arange(n_points * n_target, dtype=np.float32).reshape(
        n_points, n_target
    )
    return values / 100.0 + offset


def test_parse_manifest_rejects_a_manifest_without_a_fitted_reference_mesh(
    tmp_path: Path,
) -> None:
    """The fitted mesh is what the displacements are defined against.

    Shape parameters alone do not reconstruct it, so a manifest that omits it
    has to fail rather than fall back to anything.
    """
    n_points = _sphere().n_points
    manifest_path = _write_subject(tmp_path, [_targets(n_points, 3, 0.0)])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["fitted_reference_mesh"]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="fitted_reference_mesh"):
        pnt.ProcessPhysicsNeMo.parse_manifest(manifest_path)


def _without_physicsnemo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every ``physicsnemo`` import raise, as an install without the extra."""
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "physicsnemo" or name.startswith("physicsnemo."):
            raise ImportError("No module named 'physicsnemo'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)


@pytest.mark.parametrize(
    "variable", ["WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"]
)
def test_multi_process_launch_without_physicsnemo_is_refused(
    monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    """Eight ranks with no rank assigner is eight processes overwriting each other.

    The refusal has to happen here, before the training workflow creates its
    output directory, because by then the damage is already on disk.
    """
    for name in ("WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, "8")
    _without_physicsnemo(monkeypatch)

    with pytest.raises(ImportError, match="1 of 8"):
        pnt.ProcessPhysicsNeMo.distributed_context()


def test_a_single_process_without_physicsnemo_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MLP path never needed the extra, so one process is not an error."""
    for name in ("WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    _without_physicsnemo(monkeypatch)

    context = pnt.ProcessPhysicsNeMo.distributed_context()

    assert context.world_size == 1
    assert context.rank == 0
    assert context.is_main
    assert not context.is_distributed


def test_import_meshgraphnet_without_torch_scatter_installs_the_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing torch-scatter is no longer an error: the pure-PyTorch one is used.

    The real module is hidden with a ``None`` ``sys.modules`` entry, which makes
    ``import torch_scatter`` raise ``ImportError``. PhysicsNeMo is not imported
    here (it reads ``torch_scatter`` once, at its own import time), so the
    installer is exercised on its own; the full network is covered by
    ``test_meshgraphnet_runs_on_the_compat_scatter``.
    """
    monkeypatch.setitem(sys.modules, "torch_scatter", None)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))

    assert compat.install_torch_scatter_compat() is True
    try:
        torch_scatter = importlib.import_module("torch_scatter")

        assert torch_scatter.scatter is compat.scatter
        # Only the compat finder is consulted, so an installed real torch-scatter
        # distribution cannot satisfy the lookup.
        with monkeypatch.context() as patch:
            patch.setattr(
                sys,
                "meta_path",
                [f for f in sys.meta_path if isinstance(f, compat._CompatFinder)],
            )
            for name in ("torch-scatter", "torch_scatter", "Torch.Scatter"):
                assert importlib_metadata.version(name) == compat._DIST_VERSION
            with pytest.raises(importlib_metadata.PackageNotFoundError):
                importlib_metadata.version("not-torch-scatter")
        assert compat.install_torch_scatter_compat() is True  # idempotent
    finally:
        compat.uninstall_torch_scatter_compat()

    assert "torch_scatter" not in sys.modules
    assert not any(isinstance(f, compat._CompatFinder) for f in sys.meta_path)


def test_compat_prefers_a_real_torch_scatter() -> None:
    """An importable torch_scatter is left alone."""
    pytest.importorskip("torch_scatter")
    real = sys.modules["torch_scatter"]

    assert compat.install_torch_scatter_compat() is False
    assert sys.modules["torch_scatter"] is real


def _reference_scatter(
    src: Any, index: Any, dim: int, dim_size: int, reduce: str
) -> Any:
    """Segment loop: ``out[i] = reduce(src[index == i])`` along ``dim``."""
    import torch

    moved = src.movedim(dim, 0)
    out = torch.zeros((dim_size, *moved.shape[1:]), dtype=src.dtype)
    for segment in range(dim_size):
        rows = moved[index == segment]
        if rows.shape[0]:
            out[segment] = rows.sum(0) if reduce == "sum" else rows.mean(0)
    return out.movedim(0, dim)


@pytest.mark.parametrize("reduce", ["sum", "mean"])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_compat_scatter_matches_a_segment_loop(reduce: str, dim: int) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    src = torch.randn(6, 7, 5, generator=generator, dtype=torch.float64)
    n = src.shape[dim]
    # Segment 3 is never selected, so empty segments must come out as zero.
    index = torch.tensor([0, 1, 1, 4, 0, 1, 4][:n] + [2] * max(0, n - 7))[:n]
    dim_size = 6

    got = compat.scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)

    expected = _reference_scatter(src, index, dim % 3, dim_size, reduce)
    torch.testing.assert_close(got, expected)
    assert got.shape[dim] == dim_size


def test_compat_scatter_defaults_and_errors() -> None:
    torch = pytest.importorskip("torch")
    src = torch.arange(6.0).reshape(3, 2)
    index = torch.tensor([2, 0, 2])

    out = compat.scatter(src, index, dim=0)  # dim_size defaults to max + 1

    torch.testing.assert_close(out, torch.tensor([[2.0, 3.0], [0.0, 0.0], [4.0, 6.0]]))
    assert compat.scatter(src[:0], index[:0], dim=0).shape == (0, 2)
    assert compat.scatter(src, index, dim=0, dim_size=4, reduce="add").shape == (4, 2)
    with pytest.raises(ValueError, match="reduce"):
        compat.scatter(src, index, dim=0, reduce="max")
    with pytest.raises(ValueError, match="1-D"):
        compat.scatter(src, index.view(3, 1), dim=0)
    with pytest.raises(ValueError, match="entries"):
        compat.scatter(src, index[:2], dim=0)


@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_compat_scatter_gradient_is_the_segment_weight(reduce: str) -> None:
    """d out / d src is 1 (sum) or 1 / segment size (mean) for each source row."""
    torch = pytest.importorskip("torch")
    src = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    index = torch.tensor([0, 2, 0, 0, 2])

    compat.scatter(src, index, dim=0, dim_size=4, reduce=reduce).sum().backward()

    sizes = torch.tensor([3.0, 1.0, 2.0, 1.0], dtype=torch.float64)[index]
    weight = torch.ones(5, dtype=torch.float64) if reduce == "sum" else 1.0 / sizes
    assert src.grad is not None
    torch.testing.assert_close(src.grad, weight[:, None].expand(5, 3))


@pytest.mark.requires_gpu
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_compat_scatter_on_cuda_matches_cpu(reduce: str) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    generator = torch.Generator().manual_seed(1)
    src = torch.randn(200, 8, generator=generator, dtype=torch.float64)
    index = torch.randint(0, 40, (200,), generator=generator)

    cpu = compat.scatter(src, index, dim=0, dim_size=50, reduce=reduce)
    gpu = compat.scatter(
        src.cuda().requires_grad_(), index.cuda(), dim=0, dim_size=50, reduce=reduce
    )

    assert gpu.device.type == "cuda"
    torch.testing.assert_close(gpu.cpu(), cpu)


@pytest.mark.skipif(
    importlib.util.find_spec("torch_scatter") is None,
    reason="a real torch_scatter is needed as the reference",
)
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_compat_scatter_matches_the_real_torch_scatter(reduce: str) -> None:
    torch = pytest.importorskip("torch")
    try:
        torch_scatter = importlib.import_module("torch_scatter")
    except (ImportError, OSError):
        pytest.skip("the installed torch_scatter cannot be loaded")
    if getattr(torch_scatter, "__monai_physio_compat__", False):
        pytest.skip("torch_scatter is the compat module itself")
    src = torch.randn(50, 4)
    index = torch.randint(0, 9, (50,))

    expected = torch_scatter.scatter(src, index, dim=0, dim_size=12, reduce=reduce)

    torch.testing.assert_close(
        compat.scatter(src, index, dim=0, dim_size=12, reduce=reduce), expected
    )


_MESHGRAPHNET_SCRIPT = """
import sys
import torch
sys.modules["torch_scatter"] = None  # hide any real torch-scatter
from monai_physio.process_physicsnemo import ProcessPhysicsNeMo

MeshGraphNet = ProcessPhysicsNeMo.import_meshgraphnet()
import torch_scatter
from monai_physio import _torch_scatter_compat as compat
assert torch_scatter.scatter is compat.scatter

from torch_geometric.data import Data
device = sys.argv[1]
torch.manual_seed(0)
n = 12
src = torch.arange(n).repeat_interleave(2)
dst = (src + torch.tensor([1, 2]).repeat(n)) % n
graph = Data(edge_index=torch.stack([src, dst]), num_nodes=n).to(device)
model = MeshGraphNet(
    input_dim_nodes=5, input_dim_edges=4, output_dim=3, processor_size=2,
    hidden_dim_processor=8, hidden_dim_node_encoder=8, hidden_dim_node_decoder=8,
    hidden_dim_edge_encoder=8, aggregation="mean",
).to(device)
nfeat = torch.randn(n, 5, device=device, requires_grad=True)
efeat = torch.randn(n * 2, 4, device=device)
out = model(nfeat, efeat, graph)
assert out.shape == (n, 3) and torch.isfinite(out).all()
out.square().sum().backward()
assert nfeat.grad is not None and nfeat.grad.abs().sum() > 0
assert all(p.grad is not None for p in model.parameters())
print("OK", out.device.type)
"""


@pytest.mark.requires_physicsnemo
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.requires_gpu)]
)
def test_meshgraphnet_runs_on_the_compat_scatter(device: str) -> None:
    """MeshGraphNet forward and backward work with no compiled torch_scatter.

    A subprocess is used because PhysicsNeMo reads ``torch_scatter`` once at its
    own import, and this process may already have imported it.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("physicsnemo")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    result = subprocess.run(
        [sys.executable, "-c", _MESHGRAPHNET_SCRIPT, device],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith(f"OK {device}")


def test_parse_manifest_round_trips_the_new_schema(tmp_path: Path) -> None:
    n_points = _sphere().n_points
    manifest_path = _write_subject(
        tmp_path, [_targets(n_points, 3, 0.0), _targets(n_points, 3, 1.0)]
    )

    manifest = pnt.ProcessPhysicsNeMo.parse_manifest(manifest_path)

    assert manifest.subject_id == "subject_01"
    assert manifest.target_array == _TARGET_ARRAY
    assert manifest.fitted_reference_mesh.name == "reference.vtp"
    assert [phase.stage for phase in manifest.phases] == list(_STAGES)
    assert [phase.mesh.name for phase in manifest.phases] == [
        "phase_0.vtp",
        "phase_1.vtp",
    ]


def test_write_manifest_stores_displacements_parse_manifest_reads(
    tmp_path: Path,
) -> None:
    reference = _sphere()
    reference_file = tmp_path / "reference.vtp"
    reference.save(str(reference_file))
    phase_files = []
    for index, offset in enumerate((0.0, 2.0)):
        phase = reference.copy()
        phase.points = np.asarray(phase.points) + offset
        phase_files.append(tmp_path / f"phase_{index}.vtp")
        phase.save(str(phase_files[-1]))

    manifest_path = pnt.ProcessPhysicsNeMo.write_manifest(
        "subject_01",
        reference_file,
        tmp_path / "coefficients.json",
        phase_files,
        [0.0, 0.5],
        tmp_path / "manifests",
    )
    manifest = pnt.ProcessPhysicsNeMo.parse_manifest(manifest_path)

    assert manifest.subject_id == "subject_01"
    assert [phase.stage for phase in manifest.phases] == [0.0, 0.5]
    targets = pnt.ProcessPhysicsNeMo.load_target_array(
        manifest.phases[1].mesh, manifest.target_array
    )
    assert np.allclose(targets, 2.0)


def test_parse_manifest_requires_the_target_array(tmp_path: Path) -> None:
    n_points = _sphere().n_points
    manifest_path = _write_subject(tmp_path, [_targets(n_points, 3, 0.0)] * 2)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    del data["target_array"]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="target_array"):
        pnt.ProcessPhysicsNeMo.parse_manifest(manifest_path)


@pytest.mark.parametrize("n_target", [1, 3, 6])
def test_load_target_array_returns_two_dimensional_targets(
    tmp_path: Path, n_target: int
) -> None:
    mesh = _sphere()
    values = _targets(mesh.n_points, n_target, 0.0)
    # A width-1 target is stored as a flat scalar array, as VTK writes it.
    mesh.point_data[_TARGET_ARRAY] = values[:, 0] if n_target == 1 else values
    mesh_file = tmp_path / "target.vtp"
    mesh.save(str(mesh_file))

    loaded = pnt.ProcessPhysicsNeMo.load_target_array(mesh_file, _TARGET_ARRAY)

    assert loaded.shape == (mesh.n_points, n_target)
    assert np.allclose(loaded, values)


def test_load_target_array_reports_missing_arrays(tmp_path: Path) -> None:
    mesh_file = tmp_path / "no_target.vtp"
    _sphere().save(str(mesh_file))

    with pytest.raises(KeyError, match=_TARGET_ARRAY):
        pnt.ProcessPhysicsNeMo.load_target_array(mesh_file, _TARGET_ARRAY)


def test_dataset_returns_the_stored_targets_scaled(tmp_path: Path) -> None:
    """The dataset must return stored targets, never derive them from geometry."""
    n_points = _sphere().n_points
    stored = [_targets(n_points, 3, 0.0), _targets(n_points, 3, 1.0)]
    manifest_path = _write_subject(tmp_path, stored)
    manifest = pnt.ProcessPhysicsNeMo.parse_manifest(manifest_path)

    target_scale = 2.0
    coords_norm = np.zeros((n_points, 3), dtype=np.float32)
    samples = [
        pnt._Sample(
            subject_id=manifest.subject_id,
            pca_norm=np.array([0.5, -0.25], dtype=np.float32),
            target_mesh=phase.mesh,
            stage=phase.stage,
        )
        for phase in manifest.phases
    ]
    dataset = pnt.PhaseSampleDataset(
        samples, coords_norm, manifest.target_array, target_scale
    )

    assert len(dataset) == len(stored)
    assert dataset.n_points == n_points
    assert dataset.n_target == 3
    assert dataset.n_features == 3 + 2 + 1

    for index, expected in enumerate(stored):
        node_feats, target = dataset[index]
        assert node_feats.shape == (n_points, dataset.n_features)
        assert np.allclose(node_feats[:, -1], _STAGES[index])
        assert np.allclose(target, expected / target_scale)


def test_mesh_to_edge_index_preserves_volumetric_point_ids(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")

    volume = pv.UnstructuredGrid(pv.Box().triangulate().delaunay_3d())

    edge_index = pnt.ProcessPhysicsNeMo.mesh_to_edge_index(volume)

    assert isinstance(edge_index, torch.Tensor)
    assert edge_index.shape[0] == 2
    assert int(edge_index.max()) < volume.n_points
    # Undirected: every edge appears in both directions.
    edges = {(int(a), int(b)) for a, b in edge_index.t().tolist()}
    assert all((b, a) in edges for a, b in edges)
