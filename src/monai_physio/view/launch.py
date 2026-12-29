"""Start ``monai-physio-view`` as a process of its own from another program.

A host such as 3D Slicer or Simpleware keeps running while the viewer is
open, and a viewer failure cannot affect it. This module needs none of the
viewer's packages, so a host can import it without the ``view`` extra; the
Python that runs the viewer needs that extra.
"""

from __future__ import annotations

import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Optional, Union


def launch_command(
    usd: Union[str, Path, None] = None,
    *,
    python: Union[str, Path, None] = None,
    rtx: bool = False,
    camera: Optional[str] = None,
    time: Optional[float] = None,
    play: bool = False,
    loop: bool = True,
    cut: Optional[str] = None,
    color_by: Optional[str] = None,
    colormap: Optional[str] = None,
    color_range: Optional[tuple[float, float]] = None,
    flow: Optional[str] = None,
    control: bool = False,
) -> list[str]:
    """Return the command line that opens a USD file in the viewer.

    Args:
        usd: USD file to show; may be omitted with ``control``, to show only
            what is sent to the viewer.
        python: Python with ``monai-physio[view]`` installed; the running one
            when omitted.
        rtx: Use the ray-traced RTX renderer (``view-rtx`` extra) instead of
            the OpenGL one.
        camera: Name of a camera in the file to look through.
        time: Start time [s].
        play: Start playing instead of paused.
        loop: Wrap around at the end when playing.
        cut: Start with a cutting plane facing ``"x"``, ``"y"`` or ``"z"``.
        color_by: Value of the file to color the surfaces by.
        colormap: Matplotlib colormap name for ``color_by``.
        color_range: Lower and upper color limits for ``color_by``.
        flow: Show the velocity field as ``"streamlines"``, ``"arrows"`` or
            ``"particles"`` (the default), or not at all with ``"none"``.
        control: Obey the commands written to the viewer's standard input;
            see :mod:`monai_physio.view.process_control`.
    """
    command = [str(python or sys.executable), "-m", "monai_physio.cli.view"]
    if usd is not None:
        command.append(str(usd))
    flags = {
        "--rtx": rtx,
        "--play": play,
        "--no-loop": not loop,
        "--control": control,
    }
    command += [flag for flag, chosen in flags.items() if chosen]
    values = {
        "--camera": camera,
        "--time": time,
        "--cut": cut,
        "--color-by": color_by,
        "--colormap": colormap,
        "--flow": flow,
    }
    for option, value in values.items():
        if value is not None:
            command += [option, _text(value)]
    if color_range is not None:
        command += ["--range", _text(color_range[0]), _text(color_range[1])]
    return command


def _text(value: Union[str, float]) -> str:
    """A value as a command-line argument.

    A number is written without an exponent: argparse takes ``-1e-05`` for
    an option, not for a negative number.
    """
    if isinstance(value, str):
        return value
    return format(Decimal(repr(float(value))), "f")


def launch(
    usd: Union[str, Path, None] = None,
    *,
    python: Union[str, Path, None] = None,
    rtx: bool = False,
    camera: Optional[str] = None,
    time: Optional[float] = None,
    play: bool = False,
    loop: bool = True,
    cut: Optional[str] = None,
    color_by: Optional[str] = None,
    colormap: Optional[str] = None,
    color_range: Optional[tuple[float, float]] = None,
    flow: Optional[str] = None,
    control: bool = False,
) -> subprocess.Popen[bytes]:
    """Open a USD file in a viewer process and return at once.

    The viewer keeps running when the caller exits. On Windows, closing the
    terminal of the caller may close it too. Its messages go to the
    caller's output; it exits with code 1 and an ``Error:`` line when it
    cannot show the file. The arguments are those of :func:`launch_command`.
    With ``control``, the returned process has a ``stdin`` to give to
    :func:`~monai_physio.view.process_control.send_command`.

    Raises:
        FileNotFoundError: If ``usd`` is not a file.
        ValueError: If neither ``usd`` nor ``control`` is given.
    """
    if usd is None and not control:
        raise ValueError("A USD file is required unless control is given")
    if usd is not None and not Path(usd).is_file():
        raise FileNotFoundError(usd)
    command = launch_command(
        usd,
        python=python,
        rtx=rtx,
        camera=camera,
        time=time,
        play=play,
        loop=loop,
        cut=cut,
        color_by=color_by,
        colormap=colormap,
        color_range=color_range,
        flow=flow,
        control=control,
    )
    # A session of its own, so closing the caller's terminal leaves the viewer.
    # Windows ignores this: the viewer shares the terminal, to show its errors.
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE if control else subprocess.DEVNULL,
        start_new_session=True,
    )


def prepare(
    *, python: Union[str, Path, None] = None, rtx: bool = False
) -> subprocess.Popen[bytes]:
    """Prepare the viewer in a process of its own, and return at once.

    The first use of the viewer compiles its GPU code, which takes several
    seconds. This does so beforehand and shows no window, for example after an
    installation. The process ends with code 0 when it is done, or with code 1
    and an ``Error:`` line; its ``wait`` returns that code. It keeps running
    when the caller exits.

    Args:
        python: Python with ``monai-physio[view]`` installed; the running one
            when omitted.
        rtx: Prepare the RTX renderer (``view-rtx`` extra) instead of the
            OpenGL one, which takes minutes and about 0.5 GB on disk.
    """
    return subprocess.Popen(
        [*launch_command(python=python, rtx=rtx), "--prepare"],
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
