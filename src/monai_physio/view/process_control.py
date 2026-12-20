"""Commands for a running viewer, sent through a pipe.

A program that started the viewer with ``--control`` writes commands to the
viewer's standard input. Each command is one line of JSON (UTF-8) with a
``"command"`` name and its values, for example ``{"command": "time",
"seconds": 0.4}``. A command that carries arrays lists them under
``"arrays"`` as ``{"name", "dtype", "shape"}`` and is followed by their
bytes, little-endian and in C order, in the listed order. The data goes from
memory to memory; no file is written.

:func:`send_command` writes a command and needs only NumPy, so the sending
program needs none of the viewer's packages. :class:`ProcessControl` reads
them in the viewer. The commands are those of ``ViewerNewton.command``.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Mapping
from typing import IO, Any, Optional

import numpy as np
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase

Command = tuple[dict[str, Any], dict[str, NDArray[Any]]]


def send_command(
    stream: IO[bytes],
    command: str,
    arrays: Optional[Mapping[str, NDArray[Any]]] = None,
    **values: Any,
) -> None:
    """Write one command to a viewer's standard input.

    Args:
        stream: The pipe, such as the ``stdin`` of the viewer's ``Popen``.
        command: Name of the command.
        arrays: Arrays the command carries, by name.
        **values: The other values of the command; they must be JSON values.
    """
    payload = {
        name: np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        for name, array in (arrays or {}).items()
    }
    message = {
        "command": command,
        **values,
        "arrays": [
            {"name": name, "dtype": array.dtype.name, "shape": list(array.shape)}
            for name, array in payload.items()
        ],
    }
    stream.write(json.dumps(message).encode("utf-8") + b"\n")
    stream.writelines(array.tobytes() for array in payload.values())
    stream.flush()


class ProcessControl(MONAIPhysioBase):
    """Read the commands of a pipe on a thread; the viewer takes them each frame."""

    def __init__(self, stream: IO[bytes]) -> None:
        """Start reading.

        Args:
            stream: The pipe, such as ``sys.stdin.buffer``. Reading ends when
                the other side closes it.
        """
        super().__init__(class_name=self.__class__.__name__)
        self._stream = stream
        self._commands: queue.Queue[Command] = queue.Queue()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        """Queue each command of the pipe until it ends."""
        for line in iter(self._stream.readline, b""):
            if not line.strip():
                continue
            try:
                message = json.loads(line)
                arrays = {}
                for item in message.pop("arrays", []):
                    dtype = np.dtype(item["dtype"]).newbyteorder("<")
                    count = int(np.prod(item["shape"], dtype=np.int64))
                    data = self._stream.read(count * dtype.itemsize)
                    arrays[item["name"]] = np.frombuffer(data, dtype).reshape(
                        item["shape"]
                    )
                message["command"]
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self.log_warning("Ignored a command that cannot be read: %s", error)
                continue
            self._commands.put((message, arrays))

    def wait(self, timeout_s: Optional[float] = None) -> bool:
        """Wait until the other side closes the pipe.

        Returns:
            Whether it did within ``timeout_s`` seconds (forever when omitted);
            the commands read are then all ready for :meth:`poll`.
        """
        self._thread.join(timeout_s)
        return not self._thread.is_alive()

    def poll(self) -> list[Command]:
        """Return the commands read since the last call, oldest first.

        Each is the command's values and its arrays by name.
        """
        commands = []
        while True:
            try:
                commands.append(self._commands.get_nowait())
            except queue.Empty:
                return commands
