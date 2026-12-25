import ctypes

import numpy as np
from numpy.typing import NDArray
from OpenGL import GL as gl

from pyre.gl_engine.helpers import check_for_error
from pyre.gl_engine.shader_vao import ShaderVAO
from pyre.gl_engine.shaders.shader_base import BaseShader, FragmentShader, VertexShader
from pyre.gl_engine.vertex_attribute import VertexAttribute
from pyre.gl_engine.vertexarraylayout import VertexArrayLayout

_vertex_color_vertex_shader_program = """
        #version 330
        in vec2 vertex_position; //Normalized device coordinates
        in vec4 vertex_color;
        out vec4 color;
        void main(){
            gl_Position = vec4(vertex_position, 0.0, 1.0);
            color = vertex_color;
        }
"""
_vertex_color_fragment_shader_program = """
    #version 330
    in vec4 color;
    layout(location = 0) out vec4 outputColor;
    void main() {
        outputColor = color;
    }
"""


class VertexColorShader(BaseShader):
    """Triangles with a colour per vertex, placed directly in normalized device coordinates."""

    _position_location: int | None = None
    _color_location: int | None = None

    def __init__(self) -> None:
        self._vertex_layout = VertexArrayLayout(
            [VertexAttribute(lambda: self._cached_attrib_location("_position_location", "vertex_position"),
                             "vertex_position", 2, gl.GL_FLOAT),
             VertexAttribute(lambda: self._cached_attrib_location("_color_location", "vertex_color"),
                             "vertex_color", 4, gl.GL_FLOAT)])
        self._vertex_shader = VertexShader(_vertex_color_vertex_shader_program)
        self._fragment_shader = FragmentShader(_vertex_color_fragment_shader_program)

    def draw(self, vertices: NDArray[np.floating], triangles: NDArray[np.integer]) -> None:
        """Draw (V, 6) x, y, r, g, b, a *vertices* once."""
        vao = ShaderVAO(layout=self.vertex_layout, verticies=np.asarray(vertices, dtype=np.float32),
                        indicies=np.asarray(triangles, dtype=np.uint16).ravel())
        try:
            gl.glUseProgram(self.program)
            if vao.bind():
                gl.glDrawElements(gl.GL_TRIANGLES, vao.num_elements, gl.GL_UNSIGNED_SHORT, ctypes.c_void_p(0))
                vao.unbind()
        finally:
            gl.glUseProgram(0)
            check_for_error()
            vao.cleanup()
