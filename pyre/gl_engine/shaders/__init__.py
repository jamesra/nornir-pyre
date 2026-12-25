from .color_shader import ColorShader
from .controlpointset_shader import ControlPointSetShader
from .overlay_shader import OverlayShader, OverlayType
from .pointset_shader import PointSetShader
from .texture_shader import TextureShader
from .transform_shader import TransformShader
from .vertex_color_shader import VertexColorShader

__initialized = False

# Original shader instances
texture_shader = TextureShader()  # type: TextureShader | None
color_shader = ColorShader()  # type: ColorShader | None
transform_shader = TransformShader()  # type: TransformShader | None
pointset_shader = PointSetShader()  # type: PointSetShader | None
controlpointset_shader = ControlPointSetShader()  # Type: ControlPointSetShader | None
overlay_shader = OverlayShader()  # Type: OverlayShader | None
vertex_color_shader = VertexColorShader()


def InitializeShaders():
    """Initialize the Qt-based shader implementations. This must be called after the OpenGL Context is created"""
    global __initialized
    global texture_shader
    global color_shader
    global transform_shader
    global pointset_shader
    global controlpointset_shader
    global overlay_shader

    if not __initialized:
        color_shader.initialize_gl_objects()  # type: ignore[union-attr]
        texture_shader.initialize_gl_objects()  # type: ignore[union-attr]
        transform_shader.initialize_gl_objects()  # type: ignore[union-attr]
        pointset_shader.initialize_gl_objects()  # type: ignore[union-attr]
        controlpointset_shader.initialize_gl_objects()  # type: ignore[attr-defined]
        overlay_shader.initialize_gl_objects()  # type: ignore[attr-defined]
        vertex_color_shader.initialize_gl_objects()
        __initialized = True
