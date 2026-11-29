"""Locating the user-installed NVIDIA cuDSS library for WarpCuDssFactor."""

import ctypes.util
import site
from pathlib import Path
from typing import Optional

import pytest
import torch

from monai_physio.warp_cudss_factor import WarpCuDssFactor


@pytest.fixture
def no_cudss(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide every place find_library looks for cuDSS."""
    monkeypatch.delenv("CUDSS_LIBRARY", raising=False)
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(tmp_path))
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)


@pytest.mark.parametrize("cuda", ["12.8", "13.0"])
@pytest.mark.usefixtures("no_cudss")
def test_missing_cudss_names_the_wheel_for_the_installed_torch(
    monkeypatch: pytest.MonkeyPatch, cuda: str
) -> None:
    """cuDSS is not a dependency, so the error must say which wheel to install."""
    monkeypatch.setattr(torch.version, "cuda", cuda)
    major = cuda.split(".")[0]

    with pytest.raises(RuntimeError, match=f"pip install nvidia-cudss-cu{major}"):
        WarpCuDssFactor.find_library()


@pytest.mark.parametrize("cuda", ["11.8", None])
@pytest.mark.usefixtures("no_cudss")
def test_missing_cudss_names_no_wheel_for_an_unsupported_torch(
    monkeypatch: pytest.MonkeyPatch, cuda: Optional[str]
) -> None:
    """No cuDSS wheel exists outside CUDA 12 and 13, so none may be suggested."""
    monkeypatch.setattr(torch.version, "cuda", cuda)

    with pytest.raises(RuntimeError, match="CUDA 12 or 13 torch") as error:
        WarpCuDssFactor.find_library()
    assert "pip install" not in str(error.value)
