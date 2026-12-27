"""An image drawn without lighting among the objects of Newton's ViewerGL.

Newton's own shader lights and tone-maps every textured mesh, which changes the
grays of a medical image. ViewerGL draws whatever object of its scene has a
``render`` method, so :class:`ImageSliceGL` is such an object with a shader of
its own. It is drawn with the opaque objects: it hides what is behind it, and a
translucent surface in front of it is blended over it.
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
from numpy.typing import NDArray

_VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 position;
layout (location = 1) in vec2 texel;
uniform mat4 view;
uniform mat4 projection;
out vec2 uv;
void main() {
    uv = texel;
    gl_Position = projection * view * vec4(position, 1.0);
}
"""

_FRAGMENT_SHADER = """
#version 330 core
in vec2 uv;
uniform sampler2D image;
out vec4 color;
void main() {
    vec2 gray = texture(image, uv).rg;
    if (gray.g < 0.5) discard;
    color = vec4(gray.rrr, 1.0);
}
"""


class ImageSliceGL:
    """A rectangle textured with the grays of an image slice."""

    # What ViewerGL asks of an object: no shadow, no edge overlay, opaque.
    cast_shadow = False
    draw_edge = False
    has_transparency = False
    _surface_grid = False
    _physics_role = None

    def __init__(self, renderer: Any) -> None:
        """Compile the shader; the OpenGL context of ``renderer`` is current."""
        from pyglet.graphics.shader import Shader, ShaderProgram

        self.hidden = False
        self._renderer = renderer
        self._pixels: Any = None
        gl = self._gl = renderer.gl
        self._program = ShaderProgram(
            Shader(_VERTEX_SHADER, "vertex"), Shader(_FRAGMENT_SHADER, "fragment")
        )
        self._places = {
            name: gl.glGetUniformLocation(self._program.id, name.encode())
            for name in ("view", "projection", "image")
        }
        self._array, self._buffer, self._texture = (gl.GLuint() for _ in range(3))
        gl.glGenVertexArrays(1, self._array)
        gl.glGenBuffers(1, self._buffer)
        gl.glGenTextures(1, self._texture)
        gl.glBindVertexArray(self._array)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._buffer)
        for place, (count, offset) in enumerate(((3, 0), (2, 12))):
            gl.glEnableVertexAttribArray(place)
            gl.glVertexAttribPointer(
                place, count, gl.GL_FLOAT, gl.GL_FALSE, 20, ctypes.c_void_p(offset)
            )
        gl.glBindVertexArray(0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._texture)
        for name, value in (
            (gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR),
            (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
            (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE),
            (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE),
        ):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, name, value)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

    def update(self, corners: NDArray[np.float32], pixels: Any) -> None:
        """Send a slice as :meth:`DrawTarget.log_image` describes it.

        The array object of the slice that was sent last is not sent again.
        """
        if pixels is self._pixels:
            return
        self._pixels = pixels
        gl = self._gl
        texels = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
        vertices = np.hstack([corners, texels]).astype(np.float32)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._buffer)
        gl.glBufferData(
            gl.GL_ARRAY_BUFFER,
            vertices.nbytes,
            vertices.ctypes.data,
            gl.GL_DYNAMIC_DRAW,
        )
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        values = np.ascontiguousarray(pixels.numpy())
        rows, columns, _ = values.shape
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._texture)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D,
            0,
            gl.GL_RG8,
            columns,
            rows,
            0,
            gl.GL_RG,
            gl.GL_UNSIGNED_BYTE,
            values.ctypes.data,
        )
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

    def render(self) -> None:
        """Draw the slice from both sides, and leave the state as it was."""
        if self.hidden or self._pixels is None:
            return
        gl = self._gl
        program = gl.GLint()
        gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM, program)
        culled = gl.glIsEnabled(gl.GL_CULL_FACE)
        gl.glUseProgram(self._program.id)
        for name, matrix in (
            ("view", self._renderer._view_matrix),
            ("projection", self._renderer._projection_matrix),
        ):
            values = np.asarray(matrix, dtype=np.float32).ravel()
            gl.glUniformMatrix4fv(
                self._places[name],
                1,
                gl.GL_FALSE,
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        gl.glUniform1i(self._places["image"], 0)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._texture)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glBindVertexArray(self._array)
        gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
        gl.glBindVertexArray(0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        if culled:
            gl.glEnable(gl.GL_CULL_FACE)
        gl.glUseProgram(program.value)

    def destroy(self) -> None:
        """Free the OpenGL objects; ViewerGL calls this when it drops the slice."""
        gl = self._gl
        gl.glDeleteVertexArrays(1, self._array)
        gl.glDeleteBuffers(1, self._buffer)
        gl.glDeleteTextures(1, self._texture)
        self._program.delete()
