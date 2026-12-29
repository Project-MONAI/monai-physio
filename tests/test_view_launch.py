"""Tests of starting the viewer as a process of its own."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from monai_physio.cli.view import build_parser
from monai_physio.view import launch, launch_command, prepare


def test_the_command_line_is_one_the_viewer_parses(tmp_path: Path) -> None:
    usd = tmp_path / "scene.usd"
    command = launch_command(
        usd,
        python="viewer_python",
        rtx=True,
        camera="front",
        time=0.25,
        play=True,
        loop=False,
        cut="y",
        color_by="displacement",
        colormap="viridis",
        color_range=(0.0, 2.5),
        flow="particles",
        control=True,
    )
    assert command[:3] == ["viewer_python", "-m", "monai_physio.cli.view"]
    args = build_parser().parse_args(command[3:])
    assert (args.usd, args.rtx, args.camera, args.time) == (usd, True, "front", 0.25)
    assert (args.play, args.no_loop, args.cut) == (True, True, "y")
    assert (args.color_by, args.colormap, args.range) == (
        "displacement",
        "viridis",
        [0.0, 2.5],
    )
    assert args.flow == "particles" and args.control


def test_small_negative_numbers_are_written_without_an_exponent(
    tmp_path: Path,
) -> None:
    """argparse takes ``-1e-05`` for an option."""
    command = launch_command(
        tmp_path / "scene.usd", time=-1e-5, color_range=(-1e-5, 2.5e-7)
    )
    assert command[-5:] == ["--time", "-0.00001", "--range", "-0.00001", "0.00000025"]
    args = build_parser().parse_args(command[3:])
    assert (args.time, args.range) == (-1e-5, [-1e-5, 2.5e-7])


def test_the_default_command_line_has_the_file_alone(tmp_path: Path) -> None:
    usd = tmp_path / "scene.usd"
    assert launch_command(usd) == [
        sys.executable,
        "-m",
        "monai_physio.cli.view",
        str(usd),
    ]


def test_launch_starts_the_command_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usd = tmp_path / "scene.usd"
    usd.touch()
    started: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **how: started.append((command, how))
    )
    launch(usd, cut="x")
    ((command, how),) = started
    assert command == launch_command(usd, cut="x")
    assert how["stdin"] == subprocess.DEVNULL
    launch(usd, control=True)
    assert started[1][0][-1] == "--control"
    assert started[1][1]["stdin"] == subprocess.PIPE


def test_prepare_starts_the_command_without_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The RTX renderer is prepared only when it is asked for."""
    started: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **how: started.append((command, how))
    )
    prepare()
    prepare(python="viewer_python", rtx=True)
    (command, how), (rtx_command, _) = started
    assert command == [sys.executable, "-m", "monai_physio.cli.view", "--prepare"]
    assert how["stdin"] == subprocess.DEVNULL
    assert rtx_command[0] == "viewer_python"
    args = build_parser().parse_args(rtx_command[3:])
    assert args.usd is None and args.prepare and args.rtx


def test_launch_refuses_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        launch(tmp_path / "missing.usd")
    with pytest.raises(ValueError, match="control"):
        launch()


def test_a_controlled_viewer_needs_no_file() -> None:
    command = launch_command(control=True)
    assert command[3:] == ["--control"]
    args = build_parser().parse_args(command[3:])
    assert args.usd is None and args.control
