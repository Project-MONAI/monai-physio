"""Locating the user-installed NVIDIA cuDSS library for WarpCuDssFactor."""

import ctypes.util
import site
from pathlib import Path

import pytest
import torch

from monai_physio.warp_cudss_factor import WarpCuDssFactor


def test_missing_cudss_names_the_wheel_for_the_installed_torch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """cuDSS is not a dependency, so the error must say which wheel to install."""
    monkeypatch.delenv("CUDSS_LIBRARY", raising=False)
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(tmp_path))
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    major = (torch.version.cuda or "13").split(".")[0]

    with pytest.raises(RuntimeError, match=f"pip install nvidia-cudss-cu{major}"):
        WarpCuDssFactor.find_library()
